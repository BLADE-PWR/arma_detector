#!/usr/bin/env python3
"""Train/valid/test split grouped by scene, because frames of one scene are nearly identical."""

import argparse
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASSES = {0: "soldier", 1: "tracked_vehicle", 2: "wheeled_vehicle", 3: "explosion"}


def read_classes(src: Path) -> dict:
    p = src / "data.yaml"
    if p.exists():
        raw = (yaml.safe_load(p.read_text()) or {}).get("names")
        if raw:
            return raw if isinstance(raw, dict) else dict(enumerate(raw))
    return CLASSES


def scene_from_name(stem: str) -> str:
    m = re.match(r"^(.+_b\d+)_\d+_\d+$", stem)
    if m:
        return m.group(1)
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def meta(stem: str, meta_dir: Path) -> dict:
    p = meta_dir / (stem + ".json")
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {}


def collect(src: Path):
    out = []
    for img_dir in src.rglob("images"):
        lbl_dir = img_dir.parent / "labels"
        meta_dir = img_dir.parent / "meta"
        for img in img_dir.iterdir():
            if img.suffix.lower() not in IMG_EXT:
                continue
            m = meta(img.stem, meta_dir)
            sid = m.get("scene_id") or scene_from_name(img.stem)
            out.append((img, lbl_dir / (img.stem + ".txt"),
                        meta_dir / (img.stem + ".json"),
                        str(sid), m.get("region_name", "")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--test-region", type=str, default=None,
                    help="region to hold out as test (better than random)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    items = collect(args.src)
    if not items:
        print("[!] No images found.")
        return

    groups = defaultdict(list)
    for p in items:
        groups[p[3]].append(p)

    print(f"Found {len(items)} images in {len(groups)} scenes.")
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    print(f"Frames per scene: median {sizes[len(sizes)//2]}, "
          f"min {sizes[-1]}, max {sizes[0]}")

    if len(groups) < 20:
        print("\n[!] Fewer than 20 scenes: the split will be unstable")
        print("    and the validation set may not be representative.")

    scenes = sorted(groups)
    test_scenes = []
    if args.test_region:
        test_scenes = [s for s in scenes
                       if any(p[4] == args.test_region for p in groups[s])]
        if not test_scenes:
            print(f"[!] Region '{args.test_region}' is not in the metadata.")
            return
        print(f"\nTest = region '{args.test_region}': {len(test_scenes)} scenes")
        scenes = [s for s in scenes if s not in set(test_scenes)]

    left = scenes[:]
    random.Random(args.seed).shuffle(left)
    n_total = len(items)

    def take(fraction):
        chosen, n = [], 0
        target = fraction * n_total
        for s in list(left):
            if n >= target:
                break
            chosen.append(s)
            n += len(groups[s])
            left.remove(s)
        return chosen

    if not test_scenes:
        test_scenes = take(args.test)
    val_scenes = take(args.val)
    train_scenes = left

    for split in ("train", "valid", "test"):
        shutil.rmtree(args.dst / split, ignore_errors=True)

    counts = {}
    for split, chosen in (("train", train_scenes),
                          ("valid", val_scenes),
                          ("test", test_scenes)):
        for sub in ("images", "labels", "meta"):
            (args.dst / split / sub).mkdir(parents=True, exist_ok=True)
        n = 0
        for s in chosen:
            for img, lbl, mta, _, _ in groups[s]:
                shutil.copy2(img, args.dst / split / "images" / img.name)
                dst_lbl = args.dst / split / "labels" / (img.stem + ".txt")
                if lbl.exists():
                    shutil.copy2(lbl, dst_lbl)
                else:
                    dst_lbl.touch()
                if mta.exists():
                    shutil.copy2(mta, args.dst / split / "meta" / mta.name)
                n += 1
        counts[split] = (n, len(chosen))

    (args.dst / "data.yaml").write_text(yaml.safe_dump({
        "path": str(args.dst.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": read_classes(args.src),
    }, sort_keys=False, allow_unicode=True))

    print("\n" + "=" * 56)
    for split, (n, ns) in counts.items():
        print(f"{split:<8}{n:>6} frames from {ns:>4} scenes")
    print(f"\nSaved to: {args.dst.resolve()}")
    print("The validation set is now frozen, do not change it.")
    print("=" * 56)


if __name__ == "__main__":
    main()
