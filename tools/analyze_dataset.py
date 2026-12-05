#!/usr/bin/env python3
"""Dataset check before training: object sizes, density, class balance, background and train/valid leakage."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TARGET_MEDIAN = (40, 80)
TARGET_P10_MIN = 20
TARGET_DENSITY = (4, 6)
TARGET_BACKGROUND = (0.05, 0.15)
TARGET_CLASS_MIN = 0.15


def read_classes(root: Path) -> dict:
    for y in list(root.glob("*.yaml")) + list(root.glob("*.yml")):
        cfg = yaml.safe_load(y.read_text()) or {}
        raw = cfg.get("names")
        if raw:
            return raw if isinstance(raw, dict) else dict(enumerate(raw))
    return {}


def find_splits(root: Path) -> dict:
    splits = {}
    for name in ("train", "valid", "val", "test"):
        d = root / name / "images"
        if d.is_dir():
            splits[name] = d
    if not splits and (root / "images").is_dir():
        splits["raw"] = root / "images"
    return splits


def ahash(path: Path, size: int = 8) -> int:
    im = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    return int("".join("1" if b else "0" for b in (a > a.mean()).flatten()), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def scene_id(stem: str, meta_dir: Path) -> str:
    mp = meta_dir / (stem + ".json")
    if mp.exists():
        try:
            sid = json.loads(mp.read_text()).get("scene_id")
            if sid:
                return str(sid)
        except Exception:
            pass
    return scene_from_name(stem)


def scene_from_name(stem: str) -> str:
    m = re.match(r"^(.+_b\d+)_\d+_\d+$", stem)
    if m:
        return m.group(1)
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def main(root: Path, imgsz: int):
    print("=" * 72)
    print(f"DATASET CHECK: {root}")
    print("=" * 72)

    classes = read_classes(root)
    print(f"\nClasses: {classes}" if classes else "\n[!] No data.yaml")

    splits = find_splits(root)
    if not splits:
        print("[!] No train/valid/test found.")
        return 1

    sizes = defaultdict(list)
    per_frame = []
    resolutions = Counter()
    scenes = defaultdict(set)
    hashes = {}
    bg_total = img_total = 0
    warnings = []

    for split, img_dir in splits.items():
        lbl_dir = img_dir.parent / "labels"
        meta_dir = img_dir.parent / "meta"
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        if not images:
            continue

        bg = boxes = 0
        h_split = []
        for p in images:
            try:
                with Image.open(p) as im:
                    W, H = im.size
            except Exception:
                continue
            resolutions[(W, H)] += 1
            scenes[split].add(scene_id(p.stem, meta_dir))
            h_split.append((ahash(p), p.name))

            lp = lbl_dir / (p.stem + ".txt")
            lines = lp.read_text().strip().splitlines() if lp.exists() else []
            n = 0
            for line in lines:
                f = line.split()
                if len(f) >= 5:
                    sizes[int(f[0])].append(max(float(f[3]) * W, float(f[4]) * H))
                    n += 1
            if n == 0:
                bg += 1
            per_frame.append(n)
            boxes += n

        hashes[split] = h_split
        bg_total += bg
        img_total += len(images)
        print(f"\n--- {split.upper()}: {len(images)} images, "
              f"{len(scenes[split])} scenes")
        print(f"    boxes: {boxes}   per image: {boxes/len(images):.2f}")
        print(f"    background frames: {bg} ({100*bg/len(images):.1f}%)")

    print("\n" + "-" * 72)
    print("RESOLUTIONS")
    for (w, h), n in resolutions.most_common(5):
        print(f"    {w}x{h}: {n}")

    print("\n" + "-" * 72)
    print(f"OBJECT SIZE (px in the original; at imgsz={imgsz} after scaling)")
    if resolutions:
        longer_side = max(max(r) for r in resolutions)
        scale = imgsz / longer_side
    else:
        scale = 1.0

    n_inst = sum(len(v) for v in sizes.values())
    for cid in sorted(sizes):
        v = np.array(sizes[cid])
        name = classes.get(cid, f"class_{cid}")
        share = len(v) / max(n_inst, 1)
        med, p10, p90 = np.median(v), np.percentile(v, 10), np.percentile(v, 90)

        print(f"\n  [{cid}] {name}   n={len(v)}  ({100*share:.1f}% of instances)")
        print(f"      median {med:7.1f} px  ->  {med*scale:6.1f} px at the input")
        print(f"      p10    {p10:7.1f} px  ->  {p10*scale:6.1f} px")
        print(f"      p90    {p90:7.1f} px  ->  {p90*scale:6.1f} px")
        below = 100 * (v * scale < 20).mean()
        print(f"      below the detection limit (20 px at the input): {below:.1f}%")

        if share < TARGET_CLASS_MIN:
            warnings.append(
                f"class '{name}' is only {100*share:.1f}% of instances "
                f"(target: >={100*TARGET_CLASS_MIN:.0f}%)")
        if below > 10:
            warnings.append(
                f"class '{name}': {below:.0f}% of objects below the limit "
                f"at imgsz={imgsz}; consider a larger imgsz or more zoom in the scenes")

    soldier = [cid for cid in sizes
               if str(classes.get(cid, "")).startswith("soldier")]
    if soldier:
        v = np.concatenate([sizes[c] for c in soldier])
        med, p10 = np.median(v), np.percentile(v, 10)
        if len(soldier) > 1:
            print(f"\n  [*] soldier* together   n={len(v)}  "
                  f"({100*len(v)/max(n_inst, 1):.1f}% of instances)")
            print(f"      median {med:7.1f} px  ->  {med*scale:6.1f} px at the input")
            print(f"      p10    {p10:7.1f} px  ->  {p10*scale:6.1f} px")
        if not (TARGET_MEDIAN[0] <= med <= TARGET_MEDIAN[1]):
            warnings.append(
                f"'soldier' median = {med:.0f} px, outside the target "
                f"{TARGET_MEDIAN[0]}-{TARGET_MEDIAN[1]} px")
        if p10 < TARGET_P10_MIN:
            warnings.append(
                f"'soldier' p10 = {p10:.0f} px < {TARGET_P10_MIN} px; "
                f"the smallest figures will not be detected")

    print("\n" + "-" * 72)
    if per_frame:
        arr = np.array(per_frame)
        print(f"DENSITY: median {np.median(arr):.1f} objects/frame, "
              f"mean {arr.mean():.2f}, max {arr.max()}")
        if not (TARGET_DENSITY[0] <= np.median(arr) <= TARGET_DENSITY[1]):
            warnings.append(
                f"median density {np.median(arr):.1f} outside the target "
                f"{TARGET_DENSITY[0]}-{TARGET_DENSITY[1]}; the model will do poorly "
                f"on group scenes")

    bg_share = bg_total / max(img_total, 1)
    print(f"BACKGROUND FRAMES: {bg_total}/{img_total} ({100*bg_share:.1f}%)")
    if not (TARGET_BACKGROUND[0] <= bg_share <= TARGET_BACKGROUND[1]):
        warnings.append(
            f"background frames are {100*bg_share:.1f}% (target: "
            f"{100*TARGET_BACKGROUND[0]:.0f}-{100*TARGET_BACKGROUND[1]:.0f}%); "
            f"too little background raises false detections")

    print("\n" + "-" * 72)
    print("LEAKAGE BETWEEN SPLITS")
    tr = scenes.get("train", set())
    va = scenes.get("valid") or scenes.get("val") or set()
    shared = tr & va
    if shared:
        print(f"    [!] {len(shared)} scenes are in both train and valid:")
        for s in list(shared)[:5]:
            print(f"        {s}")
        warnings.append(
            f"{len(shared)} scenes on both sides of the split; "
            f"metrics will be inflated, redo it with tools/split_by_scene.py")
    elif tr and va:
        print("    OK, no scene is on both sides")

    h_tr = hashes.get("train", [])
    h_va = hashes.get("valid") or hashes.get("val") or []
    if h_tr and h_va:
        sample = h_va[:200]
        dupl = sum(1 for hv, _ in sample
                   if any(hamming(hv, ht) <= 3 for ht, _ in h_tr))
        pct = 100 * dupl / len(sample)
        print(f"    near-identical images: {dupl}/{len(sample)} ({pct:.1f}%)")
        if pct > 5:
            warnings.append(
                f"{pct:.0f}% of validation images have a near match in train")

    print("\n" + "=" * 72)
    if warnings:
        print(f"WARNINGS ({len(warnings)}):\n")
        for w in warnings:
            print(f"  [!] {w}")
        print("\nDo not train until these are explained.")
    else:
        print("The dataset meets the targets. Ready to train.")
    print("=" * 72)
    return 1 if warnings else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="network input size, to estimate what is detectable")
    a = ap.parse_args()
    sys.exit(main(a.dataset, a.imgsz))
