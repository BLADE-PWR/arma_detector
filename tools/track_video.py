#!/usr/bin/env python3
"""Detection and tracking on a video, with track statistics instead of mAP."""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


def group(name: str) -> str:
    return "soldier" if name.startswith("soldier") else name


def positions(length: int, tile: int, step: int) -> list:
    p = list(range(0, max(length - tile, 0) + 1, step))
    if p[-1] != max(length - tile, 0):
        p.append(max(length - tile, 0))
    return p


def detect_tiles(model, frame, imgsz, conf, tile, overlap, tile_groups=None,
                 merge="nms"):
    import torch
    from torchvision.ops import batched_nms
    H, W = frame.shape[:2]
    step = int(tile * (1 - overlap))
    xs, ys = positions(W, tile, step), positions(H, tile, step)
    crops = [(x, y) for y in ys for x in xs]
    results = model.predict([frame[y:y + tile, x:x + tile] for x, y in crops],
                            imgsz=imgsz, conf=conf, verbose=False)
    dets = []
    for (x, y), r in zip(crops, results):
        d = r.boxes.data.cpu().clone()
        if not len(d):
            continue
        d[:, [0, 2]] += x
        d[:, [1, 3]] += y
        # a box at an inner tile edge is a cut object; the whole one comes from the next tile or the full frame
        m = 2
        cut = (((d[:, 0] <= x + m) & (x > 0)) | ((d[:, 1] <= y + m) & (y > 0)) |
               ((d[:, 2] >= x + tile - m) & (x + tile < W)) |
               ((d[:, 3] >= y + tile - m) & (y + tile < H)))
        d = d[~cut]
        if tile_groups:
            # large classes only from the full frame: upscaled in a tile they give false boxes
            d = d[[group(model.names[int(c)]) in tile_groups for c in d[:, 5]]]
        dets.append(d)
    dets.append(model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)[0].boxes.data.cpu())
    d = torch.cat(dets) if dets else torch.zeros((0, 6))
    if not len(d):
        return d
    # small consecutive ids: batched_nms offsets boxes by idx * max_coord, a large idx breaks float32
    group_names = [group(model.names[int(c)]) for c in d[:, 5]]
    index = {g: i for i, g in enumerate(dict.fromkeys(group_names))}
    groups = torch.tensor([index[g] for g in group_names])
    if merge == "wbf":
        return wbf(d, groups, 0.5)
    keep = batched_nms(d[:, :4], d[:, 4], groups, 0.5)
    return d[keep]


def wbf(d, groups, iou_thr):
    import torch
    from torchvision.ops import box_iou
    order = torch.argsort(d[:, 4], descending=True)
    d, groups = d[order], groups[order]
    iou = box_iou(d[:, :4], d[:, :4])
    free = torch.ones(len(d), dtype=torch.bool)
    out = []
    for i in range(len(d)):
        if not free[i]:
            continue
        m = free & (iou[i] >= iou_thr) & (groups == groups[i])
        free &= ~m
        w = d[m, 4:5]
        box = (d[m, :4] * w).sum(0) / w.sum()
        out.append(torch.cat([box, d[i, 4:6]]))
    return torch.stack(out)


def adjust_tone(frame, target_brightness: float, target_contrast: float):
    g = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
    brightness = float(g.mean())
    a = float(np.clip(target_contrast / max(float(g.std()), 1.0), 0.5, 2.5))
    lut = np.clip((np.arange(256, dtype=np.float32) - brightness) * a + target_brightness, 0, 255)
    return cv2.LUT(frame, lut.astype(np.uint8)), a, brightness


def track(run_dir: Path, video: Path, imgsz: int, conf: float, stride: int,
          tag: str = "", tracker: str = "bytetrack.yaml", tile: int = 0,
          overlap: float = 0.25, tile_groups=None, merge: str = "nms",
          tone=None, nms_iou: float = 0.7):
    from ultralytics import YOLO
    model = YOLO(str(run_dir / "weights" / "best.pt"))
    if tile:
        import torch
        from ultralytics.engine.results import Results
        from ultralytics.trackers.track import TRACKER_MAP
        from ultralytics.utils import YAML, IterableSimpleNamespace
        cfg = IterableSimpleNamespace(**YAML.load(tracker))
        trk = TRACKER_MAP[cfg.tracker_type](args=cfg)
    out_dir = run_dir / f"track_{video.stem}{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) < 1:
        raise SystemExit(f"Cannot read the video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) / stride
    W, H = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(out_dir / f"{video.stem}_track.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    per_frame = defaultdict(list)
    tracks = defaultdict(dict)
    heights = defaultdict(list)
    rows = []
    tones = []
    t0, i = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride:
            i += 1
            continue
        if tone:
            frame, a, brightness = adjust_tone(frame, *tone)
            tones.append((a, brightness))
        if tile:
            d = detect_tiles(model, frame, imgsz, conf, tile, overlap, tile_groups,
                             merge)
            boxes = Results(frame, "", model.names, boxes=d).boxes.cpu().numpy()
            t = trk.update(boxes, frame)
            r = Results(frame, "", model.names,
                        boxes=torch.as_tensor(t[:, :7], dtype=torch.float32)
                        if len(t) else torch.zeros((0, 7)))
        else:
            r = model.track(frame, imgsz=imgsz, conf=conf, iou=nms_iou, persist=True,
                            tracker=tracker, verbose=False)[0]
        count = Counter()
        b = r.boxes
        ids = b.id.int().tolist() if b.id is not None else [None] * len(b)
        for c, tid, xyxy, cf in zip(b.cls.int().tolist(), ids, b.xyxy.tolist(),
                                    b.conf.tolist()):
            g = group(model.names[c])
            if tid is not None:
                rows.append([i, tid, g, round(cf, 3), *[round(v, 1) for v in xyxy]])
            count[g] += 1
            heights[g].append(xyxy[3] - xyxy[1])
            if tid is not None:
                s = tracks[g].setdefault(tid, [i, i, 0])
                s[1], s[2] = i, s[2] + 1
        for g in set(map(group, model.names.values())):
            per_frame[g].append(count[g])
        writer.write(r.plot(line_width=2, font_size=12))
        i += 1
    cap.release()
    writer.release()
    elapsed = time.time() - t0
    with (out_dir / "tracks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "id", "group", "conf", "x1", "y1", "x2", "y2"])
        w.writerows(rows)
    n_frames = len(next(iter(per_frame.values()), []))

    stats = {"tracker": tracker, "frames": n_frames, "s_per_frame": elapsed / max(n_frames, 1),
             "imgsz": imgsz, "conf": conf, "nms_iou": nms_iou if not tile else None, "stride": stride,
             "tile": tile, "overlap": overlap if tile else None,
             "tile_groups": tile_groups, "merge": merge if tile else None,
             "fps": fps, "classes": {}}
    if tone:
        k = np.array(tones)
        stats["tone"] = {"target_brightness": tone[0], "target_contrast": tone[1],
                         "gain_min_med_max": [float(k[:, 0].min()), float(np.median(k[:, 0])),
                                              float(k[:, 0].max())],
                         "brightness_min_med_max": [float(k[:, 1].min()), float(np.median(k[:, 1])),
                                                    float(k[:, 1].max())],
                         "gain_jump_max": float(np.abs(np.diff(k[:, 0])).max()) if len(k) > 1 else 0.0,
                         "brightness_jump_max": float(np.abs(np.diff(k[:, 1])).max()) if len(k) > 1 else 0.0}
    for g in sorted(per_frame):
        a = np.array(per_frame[g])
        lengths = [s[2] for s in tracks[g].values()]
        stats["classes"][g] = {
            "frames_with_detection_pct": float(100 * (a > 0).mean()) if n_frames else 0,
            "objects_per_frame_median": float(np.median(a)) if n_frames else 0,
            "objects_per_frame_max": int(a.max()) if n_frames else 0,
            "track_ids": len(lengths),
            "track_len_median_frames": float(np.median(lengths)) if lengths else 0,
            "tracks_shorter_than_1s": sum(n < fps for n in lengths),
            "box_height_median_px": float(np.median(heights[g])) if heights[g] else 0,
        }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--project", type=Path, default=Path("runs"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--stride", type=int, default=1,
                    help="process every n-th frame (2 = 30 fps out of 60)")
    ap.add_argument("--tracker", default="bytetrack.yaml",
                    help="tracker config: a built-in name or a path, e.g. tools/trackers/botsort_gmc.yaml")
    ap.add_argument("--tile", type=int, default=0,
                    help="tiled detection: tile side in px of the original (0 = off), e.g. 640")
    ap.add_argument("--tile-classes", nargs="*", default=None,
                    help="class groups taken from the tiles (e.g. soldier); the rest only from the full frame")
    ap.add_argument("--merge", choices=["nms", "wbf"], default="nms",
                    help="how boxes from the tiles and the full frame are merged")
    ap.add_argument("--overlap", type=float, default=0.25,
                    help="tile overlap (fraction of the side)")
    ap.add_argument("--tag", default="",
                    help="suffix of the result folder, e.g. _conf010, so earlier results are kept")
    ap.add_argument("--tone", nargs=2, type=float, default=None, metavar=("BRIGHTNESS", "CONTRAST"),
                    help="match the frame tone to these values before detection, e.g. 122.3 40.9 (train set values)")
    ap.add_argument("--nms-iou", type=float, default=0.7,
                    help="NMS threshold for full-frame detection (0.7 = Ultralytics default); unused with --tile")
    args = ap.parse_args()

    results = {}
    for run in args.runs:
        run_dir = args.project / run
        cfg = json.loads((run_dir / "config.json").read_text())
        imgsz = cfg["params"].get("imgsz", 1280)
        print(f"{run}: imgsz={imgsz} ...", flush=True)
        results[run] = track(run_dir, args.video, imgsz, args.conf, args.stride,
                             args.tag, args.tracker, args.tile, args.overlap,
                             args.tile_classes, args.merge, args.tone, args.nms_iou)
        print(f"  {results[run]['s_per_frame']:.2f} s/frame", flush=True)

    print("\n" + "=" * 96)
    print(f"{'run':<20}{'group':<18}{'det. frames':>12}{'obj./frame':>12}"
          f"{'max':>5}{'IDs':>6}{'track len':>12}{'<1 s':>6}{'h px':>9}")
    for run, s in results.items():
        for g, k in s["classes"].items():
            print(f"{run:<20}{g:<18}{k['frames_with_detection_pct']:>11.0f}%"
                  f"{k['objects_per_frame_median']:>12.0f}{k['objects_per_frame_max']:>5}"
                  f"{k['track_ids']:>6}{k['track_len_median_frames']:>12.0f}"
                  f"{k['tracks_shorter_than_1s']:>6}{k['box_height_median_px']:>9.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
