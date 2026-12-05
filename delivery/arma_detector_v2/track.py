#!/usr/bin/env python3
"""Tracks and counts objects in a video or a live stream: YOLO, BoT-SORT and stitching of track fragments."""

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from stitch_tracks import fragments, stitch
from ultralytics import YOLO

HERE = Path(__file__).parent
IMGSZ = 1536
TONE = (122.3, 40.9)


def group(name: str) -> str:
    return "soldier" if name.startswith("soldier") else name


def adjust_tone(frame: np.ndarray, target_brightness: float = TONE[0],
                target_contrast: float = TONE[1]) -> np.ndarray:
    g = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
    brightness = float(g.mean())
    a = float(np.clip(target_contrast / max(float(g.std()), 1.0), 0.5, 2.5))
    lut = np.clip((np.arange(256, dtype=np.float32) - brightness) * a + target_brightness, 0, 255)
    return cv2.LUT(frame, lut.astype(np.uint8))


class Tracker:
    """One object per stream, frames passed in order."""

    def __init__(self, model=HERE / "model" / "best.pt", tracker=HERE / "botsort_gmc_nt04.yaml",
                 conf: float = 0.1, nms_iou: float = 0.5, tone: bool = False,
                 half: bool = False):
        self.model = YOLO(str(model), task="detect")
        self.tracker, self.conf, self.nms_iou = str(tracker), conf, nms_iou
        self.tone, self.half = tone, half
        self.result = None

    def __call__(self, frame: np.ndarray) -> list:
        inp = adjust_tone(frame) if self.tone else frame
        r = self.model.track(inp, imgsz=IMGSZ, conf=self.conf, iou=self.nms_iou,
                             persist=True, tracker=self.tracker, half=self.half,
                             verbose=False)[0]
        self.result = r
        b = r.boxes
        ids = b.id.int().tolist() if b.id is not None else [None] * len(b)
        out = []
        for c, tid, xyxy, cf in zip(b.cls.int().tolist(), ids, b.xyxy.tolist(),
                                    b.conf.tolist()):
            name = self.model.names[c]
            out.append({"id": tid, "cls": name, "group": group(name),
                        "conf": round(cf, 3), "box": [round(v, 1) for v in xyxy]})
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--model", type=Path, default=HERE / "model" / "best.pt")
    ap.add_argument("--tracker", type=Path, default=HERE / "botsort_gmc_nt04.yaml")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--tone", action="store_true",
                    help="brightness/contrast correction (only for a clean image, see README)")
    ap.add_argument("--half", action="store_true", help="FP16 on an NVIDIA GPU (faster)")
    ap.add_argument("--min-track", type=float, default=2.0,
                    help="min. time a track is visible to count towards 'total' [s]")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    t = Tracker(args.model, args.tracker, args.conf, args.nms_iou, args.tone, args.half)
    out_dir = args.out / args.video.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.video))
    fps, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(out_dir / f"{args.video.stem}_track.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    groups = sorted(set(map(group, t.model.names.values())))
    per_frame = defaultdict(list)
    rows = []
    t0, i = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        objects = t(frame)
        count = Counter(o["group"] for o in objects)
        rows += [[i, o["id"], o["group"], o["conf"], *o["box"]]
                 for o in objects if o["id"] is not None]
        for g in groups:
            per_frame[g].append(count[g])
        img = t.result.plot(img=frame.copy(), line_width=2, font_size=12)
        text = "visible: " + ", ".join(f"{g} {count[g]}" for g in groups if count[g])
        cv2.putText(img, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(img)
        i += 1
    cap.release()
    writer.release()
    elapsed = time.time() - t0

    with (out_dir / "tracks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "id", "group", "conf", "x1", "y1", "x2", "y2"])
        w.writerows(rows)

    # stitching: gap <= 2 s, distance <= 2 box heights, overlap <= 5 frames
    det = [{"frame": k, "id": tid, "group": g, "conf": cf, "box": [x1, y1, x2, y2]}
           for k, tid, g, cf, x1, y1, x2, y2 in rows]
    ids = stitch(fragments(det), int(2.0 * fps), 2.0, 30.0, 5) if det else {}
    frames_per_id = defaultdict(Counter)
    for d in det:
        frames_per_id[d["group"]][ids[d["id"]]] += 1

    stats = {"video": str(args.video), "model": args.model.name, "frames": i, "fps": fps,
             "processing_fps": round(i / max(elapsed, 1e-9), 1),
             "imgsz": IMGSZ, "conf": args.conf, "nms_iou": args.nms_iou, "tone": args.tone,
             "min_track_s": args.min_track, "classes": {}}
    print(f"{i} frames, {stats['processing_fps']} frames/s")
    print(f"{'group':<18}{'visible (median)':>18}{'visible (max)':>15}{'total':>8}")
    for g in groups:
        a = np.array(per_frame[g]) if i else np.zeros(1)
        total = sum(n >= args.min_track * fps for n in frames_per_id[g].values())
        stats["classes"][g] = {"visible_median": float(np.median(a)),
                               "visible_max": int(a.max()),
                               "total": total,
                               "tracker_ids": len({d["id"] for d in det if d["group"] == g})}
        print(f"{g:<18}{np.median(a):>18.0f}{a.max():>15}{total:>8}")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Results: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
