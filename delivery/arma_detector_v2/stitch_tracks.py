#!/usr/bin/env python3
"""Joins track fragments that broke off for a moment into one ID."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_tracks(p: Path) -> list:
    with p.open() as f:
        return [{"frame": int(r["frame"]), "id": int(r["id"]), "group": r["group"],
                 "conf": float(r["conf"]),
                 "box": [float(r[k]) for k in ("x1", "y1", "x2", "y2")]}
                for r in csv.DictReader(f)]


def fragments(rows: list) -> dict:
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["id"]].append(r)
    out = {}
    for tid, rs in by_id.items():
        rs.sort(key=lambda r: r["frame"])
        c = np.array([[(r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2]
                      for r in rs])
        k = np.array([r["frame"] for r in rs])
        last = slice(-min(10, len(rs)), None)
        v = ((c[last][-1] - c[last][0]) / max(k[last][-1] - k[last][0], 1)
             if len(rs) > 1 else np.zeros(2))
        out[tid] = {"group": rs[0]["group"], "start": k[0], "end": k[-1],
                    "p0": c[0], "p1": c[-1], "v": v,
                    "h": float(np.median([r["box"][3] - r["box"][1] for r in rs]))}
    return out


def stitch(fr: dict, max_gap: int, dist_k: float, min_dist: float,
           max_overlap: int = 0) -> dict:
    candidates = []
    for a, A in fr.items():
        for b, B in fr.items():
            gap = B["start"] - A["end"]
            # overlap catches an ID switch: a new ID opened just before the old one expired
            if a == b or A["group"] != B["group"] or not (-max_overlap < gap <= max_gap):
                continue
            if B["start"] <= A["start"]:
                continue
            pred = A["p1"] + A["v"] * max(gap, 0)
            dist = float(np.linalg.norm(B["p0"] - pred))
            if dist <= max(min_dist, dist_k * max(A["h"], B["h"])):
                candidates.append((gap, dist, a, b))
    candidates.sort()
    succ, pred_of = {}, {}
    for _, _, a, b in candidates:
        if a in succ or b in pred_of:
            continue
        succ[a], pred_of[b] = b, a
    ids = {}
    for tid in fr:
        r = tid
        while r in pred_of:
            r = pred_of[r]
        ids[tid] = r
    return ids


def track_stats(rows: list, fps: float) -> dict:
    by_id = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by_id[r["group"]][r["id"]] += 1
    return {g: {"track_ids": len(d),
                "track_len_median_frames": float(np.median(list(d.values()))),
                "tracks_shorter_than_1s": sum(n < fps for n in d.values())}
            for g, d in sorted(by_id.items())}


def render(video: Path, rows: list, out: Path):
    import cv2
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[r["frame"]].append(r)
    cap = cv2.VideoCapture(str(video))
    fps, W, H = cap.get(5), int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    colors = {"soldier": (255, 80, 40), "tank": (60, 220, 160)}
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        for r in by_frame.get(i, []):
            x1, y1, x2, y2 = map(int, r["box"])
            col = colors.get(r["group"], (200, 200, 200))
            cv2.rectangle(fr, (x1, y1), (x2, y2), col, 2)
            cv2.putText(fr, f"id:{r['id']} {r['group']} {r['conf']:.2f}", (x1, max(y1 - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        writer.write(fr)
        i += 1
    cap.release()
    writer.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track_dir", type=Path, help="folder with tracks.csv and stats.json")
    ap.add_argument("--gap", type=float, default=2.0, help="max gap [s]")
    ap.add_argument("--dist", type=float, default=2.0,
                    help="max distance from the predicted position, in box heights")
    ap.add_argument("--min-dist", type=float, default=30.0, help="lower bound of the distance [px]")
    ap.add_argument("--overlap", type=int, default=0,
                    help="allowed overlap of tracks [frames] (ID switch)")
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--render", action="store_true", help="save a video with the stitched IDs")
    args = ap.parse_args()

    stats = json.loads((args.track_dir / "stats.json").read_text())
    fps = stats.get("fps") or 60.0
    rows = read_tracks(args.track_dir / "tracks.csv")
    before = track_stats(rows, fps)

    ids = stitch(fragments(rows), int(args.gap * fps), args.dist, args.min_dist,
                 args.overlap)
    for r in rows:
        r["id"] = ids[r["id"]]
    after = track_stats(rows, fps)

    print(f"{'group':<18}{'IDs before':>12}{'after':>8}{'len before':>12}{'after':>8}"
          f"{'<1 s before':>13}{'after':>8}")
    for g in before:
        a, b = before[g], after[g]
        print(f"{g:<18}{a['track_ids']:>12}{b['track_ids']:>8}"
              f"{a['track_len_median_frames']:>12.0f}{b['track_len_median_frames']:>8.0f}"
              f"{a['tracks_shorter_than_1s']:>13}{b['tracks_shorter_than_1s']:>8}")

    (args.track_dir / "stats_stitched.json").write_text(json.dumps({
        "gap_s": args.gap, "dist_h": args.dist, "min_dist_px": args.min_dist,
        "overlap_frames": args.overlap,
        "before": before, "after": after}, indent=2))
    with (args.track_dir / "tracks_stitched.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "id", "group", "conf", "x1", "y1", "x2", "y2"])
        w.writerows([[r["frame"], r["id"], r["group"], r["conf"], *r["box"]] for r in rows])
    if args.render:
        out = args.track_dir / "track_stitched.mp4"
        render(args.video, rows, out)
        print(f"Video: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
