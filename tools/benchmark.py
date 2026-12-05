#!/usr/bin/env python3
"""Detection and tracker timing for several weight files, and how well their detections agree."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_video import detect_tiles  # noqa: E402


def read_frames(video: Path, n: int, start: int = 0) -> list:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    while len(out) < n:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def measure(fn, frames: list) -> float:
    import torch
    t0 = time.perf_counter()
    for f in frames:
        fn(f)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / len(frames)


def agreement(a: list, b: list) -> dict:
    from ultralytics.utils.metrics import box_iou
    hits = total = 0
    for da, db in zip(a, b):
        total += len(da)
        if not len(da) or not len(db):
            continue
        iou = box_iou(da[:, :4], db[:, :4])
        iou[da[:, 5][:, None] != db[:, 5][None, :]] = 0
        hits += int((iou.max(1).values >= 0.9).sum())
    return {"detections": total, "match_pct": 100 * hits / max(total, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--tracker", default="tools/trackers/botsort_gmc_nt04.yaml")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--out", type=Path, default=None, help="save the results as JSON")
    args = ap.parse_args()

    from ultralytics import YOLO
    from ultralytics.engine.results import Results
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace

    frames = read_frames(args.video, args.frames, start=60)
    print(f"{len(frames)} frames {frames[0].shape[1]}x{frames[0].shape[0]}, imgsz={args.imgsz}, "
          f"tile={args.tile}\n")

    results, reference = {}, None
    for w in args.weights:
        model = YOLO(w, task="detect")
        full = lambda f: model.predict(f, imgsz=args.imgsz, conf=args.conf, verbose=False)  # noqa: E731
        tiles = lambda f: detect_tiles(model, f, args.imgsz, args.conf, args.tile, 0.25,  # noqa: E731
                                       {"soldier"})
        for f in frames[:5]:
            full(f)
            tiles(f)
        t_full = measure(full, frames)
        dets = [tiles(f) for f in frames[:30]]
        t_tiles = measure(tiles, frames)

        cfg = IterableSimpleNamespace(**YAML.load(args.tracker))
        trk = TRACKER_MAP[cfg.tracker_type](args=cfg)
        boxes = [Results(f, "", model.names, boxes=tiles(f)).boxes.cpu().numpy() for f in frames]
        t0 = time.perf_counter()
        for f, b in zip(frames, boxes):
            trk.update(b, f)
        t_trk = 1000 * (time.perf_counter() - t0) / len(frames)

        r = {"full_ms": t_full, "tiles_ms": t_tiles, "tracker_ms": t_trk,
             "fps_full+tracker": 1000 / (t_full + t_trk),
             "fps_tiles+tracker": 1000 / (t_tiles + t_trk)}
        if reference is None:
            reference = dets
        else:
            r["agreement_with_" + Path(args.weights[0]).suffix] = agreement(reference, dets)
        results[w] = r
        print(f"{Path(w).name:<14} full {t_full:6.1f} ms | tiles {t_tiles:6.1f} ms | "
              f"tracker {t_trk:5.1f} ms | FPS: full {r['fps_full+tracker']:5.1f}, "
              f"tiles {r['fps_tiles+tracker']:5.1f}"
              + (f" | agreement {r[list(r)[-1]]['match_pct']:.0f}%" if reference is not dets else ""),
              flush=True)

    if args.out:
        args.out.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
