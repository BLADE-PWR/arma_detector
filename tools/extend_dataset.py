#!/usr/bin/env python3
"""Adds a new batch of frames to train without touching valid and test, with an optional holdout."""

import argparse
import csv
import json
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split_by_scene import IMG_EXT, scene_from_name  # noqa: E402

NAME = re.compile(r"^(\d{8}_\d{6})_(.+?)(?:_b\d+_\d+)?_\d+$")


def scenario(stem: str) -> tuple:
    m = NAME.match(stem)
    return (m.group(1), m.group(2)) if m else ("", stem)


def copy(img: Path, lbl: Path, dst: Path, meta: dict = None):
    shutil.copy2(img, dst / "images" / img.name)
    dst_lbl = dst / "labels" / (img.stem + ".txt")
    if lbl.exists():
        shutil.copy2(lbl, dst_lbl)
    else:
        dst_lbl.touch()
    if meta is not None:
        (dst / "meta" / (img.stem + ".json")).write_text(json.dumps(meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True,
                    help="existing split dataset (train/valid/test)")
    ap.add_argument("--batch", type=Path, required=True,
                    help="new batch in the raw/ layout (images/, labels/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout-out", type=Path, default=None,
                    help="folder for an extra evaluation set from the new batch")
    ap.add_argument("--holdout", type=float, default=0.15,
                    help="share of each scenario's frames that goes to the holdout")
    ap.add_argument("--max-scene", type=int, default=50,
                    help="larger scenes (continuous sequences without batches) "
                         "stay in train: one of them would take the whole scenario")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    for d in (args.out, args.holdout_out):
        if d and d.exists() and any(d.iterdir()):
            print(f"[!] {d} is not empty, datasets are never overwritten.")
            return 1

    classes = yaml.safe_load((args.base / "data.yaml").read_text())["names"]
    classes_b = (yaml.safe_load((args.batch / "data.yaml").read_text()) or {}).get("names")
    if classes_b and dict(classes_b) != dict(classes):
        print(f"[!] Different classes: base {classes}, batch {classes_b}")
        return 1

    scenes = defaultdict(list)
    for img in sorted((args.batch / "images").iterdir()):
        if img.suffix.lower() in IMG_EXT:
            scenes[scene_from_name(img.stem)].append(img)

    base_scenes = {scene_from_name(p.stem)
                   for p in args.base.glob("*/images/*") if p.suffix.lower() in IMG_EXT}
    shared = base_scenes & set(scenes)
    if shared:
        print(f"[!] {len(shared)} scenes of the batch are already in the base, e.g. {sorted(shared)[:3]}")
        return 1

    holdout = set()
    if args.holdout_out:
        by_scenario = defaultdict(list)
        for s, imgs in scenes.items():
            by_scenario[scenario(imgs[0].stem)[1]].append(s)
        rng = random.Random(args.seed)
        for scn in sorted(by_scenario):
            candidates = sorted(s for s in by_scenario[scn]
                                if len(scenes[s]) <= args.max_scene)
            rng.shuffle(candidates)
            target = args.holdout * sum(len(scenes[s]) for s in by_scenario[scn])
            n = 0
            for s in candidates[:max(len(candidates) - 1, 0)]:
                if n >= target:
                    break
                if n + len(scenes[s]) > max(1.5 * target, 5):
                    continue
                holdout.add(s)
                n += len(scenes[s])

    for split in ("train", "valid", "test"):
        src = args.base / split
        if not src.is_dir():
            continue
        shutil.copytree(src, args.out / split)
    for sub in ("images", "labels", "meta"):
        (args.out / "train" / sub).mkdir(parents=True, exist_ok=True)
        if args.holdout_out:
            (args.holdout_out / "valid" / sub).mkdir(parents=True, exist_ok=True)

    placed = []
    for s in sorted(scenes):
        for img in scenes[s]:
            session, scn = scenario(img.stem)
            meta = {"scene_id": s, "scenario": scn, "session": session}
            dst = (args.holdout_out / "valid") if s in holdout else (args.out / "train")
            copy(img, args.batch / "labels" / (img.stem + ".txt"), dst, meta)
            placed.append((img.name, "holdout" if s in holdout else "train", s, scn))

    (args.out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(args.out.resolve()), "train": "train/images",
        "val": "valid/images", "test": "test/images", "names": classes,
    }, sort_keys=False, allow_unicode=True))
    if args.holdout_out:
        (args.holdout_out / "data.yaml").write_text(yaml.safe_dump({
            "path": str(args.holdout_out.resolve()), "train": "valid/images",
            "val": "valid/images", "names": classes,
        }, sort_keys=False, allow_unicode=True))
    with (args.out / "new_batch.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "target", "scene_id", "scenario"])
        w.writerows(placed)

    def count(d: Path):
        return sum(1 for p in (d / "images").iterdir() if p.suffix.lower() in IMG_EXT)

    print("=" * 60)
    print(f"New batch: {sum(map(len, scenes.values()))} frames, {len(scenes)} scenes")
    print(f"  train   {sum(r[1] == 'train' for r in placed):>6} frames")
    print(f"  holdout {sum(r[1] == 'holdout' for r in placed):>6} frames from {len(holdout)} scenes")
    print(f"\n{args.out}:")
    for split in ("train", "valid", "test"):
        if (args.out / split).is_dir():
            print(f"  {split:<8}{count(args.out / split):>6}")
    if args.holdout_out:
        print(f"{args.holdout_out}: valid {count(args.holdout_out / 'valid'):>6}")
        print("\nBoth evaluation sets are now frozen, do not change them.")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
