#!/usr/bin/env python3
"""Evaluates a run per class, per object size and optionally by a metadata field."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SIZE_BINS = [(0, 32, "small"), (32, 96, "medium"), (96, 10**9, "large")]


def subset(src_img: Path, names: set, dst: Path, classes: dict) -> Path:
    shutil.rmtree(dst, ignore_errors=True)
    (dst / "valid/images").mkdir(parents=True)
    (dst / "valid/labels").mkdir(parents=True)
    for n in names:
        img = src_img / n
        if not img.exists():
            continue
        shutil.copy2(img, dst / "valid/images" / n)
        lbl = src_img.parent / "labels" / (img.stem + ".txt")
        dst_lbl = dst / "valid/labels" / (img.stem + ".txt")
        if lbl.exists():
            shutil.copy2(lbl, dst_lbl)
        else:
            dst_lbl.touch()
    (dst / "data.yaml").write_text(yaml.safe_dump({
        "path": str(dst), "train": "valid/images",
        "val": "valid/images", "names": classes}, sort_keys=False))
    return dst / "data.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--project", type=Path, default=Path("runs"))
    ap.add_argument("--data", type=Path, default=Path("dataset/data.yaml"))
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--imgsz", type=int, default=None,
                    help="taken from the run's config.json by default")
    ap.add_argument("--by", default=None,
                    help="metadata field to break the results down by, e.g. depression_deg")
    ap.add_argument("--tag", default="",
                    help="suffix of the result file for another evaluation set, "
                         "e.g. _small -> eval_valid_small.json")
    args = ap.parse_args()

    run_dir = args.project / args.run
    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        print(f"[!] {weights} not found")
        return 1

    imgsz = args.imgsz
    cfg_p = run_dir / "config.json"
    if imgsz is None and cfg_p.exists():
        imgsz = json.loads(cfg_p.read_text())["params"].get("imgsz", 1280)
    imgsz = imgsz or 1280

    cfg = yaml.safe_load(args.data.read_text())
    classes = cfg["names"]
    root = Path(cfg["path"])
    img_dir = root / args.split / "images"
    meta_dir = root / args.split / "meta"

    from ultralytics import YOLO
    model = YOLO(str(weights))

    print("=" * 68)
    print(f"{args.run}  |  split={args.split}  |  imgsz={imgsz}")
    print("=" * 68)

    r = model.val(data=str(args.data),
                  split="val" if args.split == "valid" else args.split,
                  imgsz=imgsz, verbose=False, plots=False)
    print(f"\nOVERALL   mAP50 {r.box.map50:.3f}   mAP50-95 {r.box.map:.3f}"
          f"   P {r.box.mp:.3f}   R {r.box.mr:.3f}")

    print(f"\n{'class':<20}{'mAP50':>9}{'mAP50-95':>11}")
    print("-" * 40)
    per_class = {}
    for i, ci in enumerate(r.box.ap_class_index):
        name = classes.get(int(ci), f"class_{ci}")
        m50 = float(r.box.ap50[i])
        m = float(r.box.ap[i]) if hasattr(r.box, "ap") else float("nan")
        per_class[name] = m50
        print(f"{name:<20}{m50:>9.3f}{m:>11.3f}")

    weak = [k for k, v in per_class.items() if v < 0.3]
    if weak:
        print(f"\n[!] Classes below 0.3: {', '.join(weak)}")
        print("    Check their share and object size with analyze_dataset.py.")

    print("\n" + "-" * 68)
    print("BY OBJECT SIZE (after scaling to imgsz)")

    bins = defaultdict(set)
    for p in img_dir.iterdir():
        if p.suffix.lower() not in IMG_EXT:
            continue
        lbl = img_dir.parent / "labels" / (p.stem + ".txt")
        if not lbl.exists() or not lbl.read_text().strip():
            continue
        with Image.open(p) as im:
            W, H = im.size
        scale = imgsz / max(W, H)
        sizes = [max(float(f[3]) * W, float(f[4]) * H) * scale
                 for f in (s.split() for s in lbl.read_text().strip().splitlines())
                 if len(f) >= 5]
        if sizes:
            med = float(np.median(sizes))
            for lo, hi, name in SIZE_BINS:
                if lo <= med < hi:
                    bins[name].add(p.name)
                    break

    tmp = Path(".eval_tmp")
    by_size, by_group = {}, {}
    print(f"\n{'bin':<14}{'images':>9}{'mAP50':>9}{'R':>8}")
    print("-" * 40)
    for _, _, name in SIZE_BINS:
        names = bins.get(name, set())
        if len(names) < 5:
            print(f"{name:<14}{len(names):>9}{'-':>9}{'-':>8}  (too few)")
            continue
        d = subset(img_dir, names, tmp / name, classes)
        rr = model.val(data=str(d), imgsz=imgsz, verbose=False, plots=False)
        print(f"{name:<14}{len(names):>9}{rr.box.map50:>9.3f}{rr.box.mr:>8.3f}")
        by_size[name] = {"images": len(names), "mAP50": float(rr.box.map50),
                         "recall": float(rr.box.mr)}

    if args.by and meta_dir.is_dir():
        print("\n" + "-" * 68)
        print(f"BY '{args.by}' (from scene metadata)")
        groups = defaultdict(set)
        for mp in meta_dir.glob("*.json"):
            try:
                m = json.loads(mp.read_text())
            except Exception:
                continue
            v = m.get(args.by) or m.get("camera", {}).get(args.by)
            if v is None:
                continue
            key = (f"{int(float(v)//10)*10}-{int(float(v)//10)*10+10}"
                   if isinstance(v, (int, float)) else str(v))
            for ext in IMG_EXT:
                if (img_dir / (mp.stem + ext)).exists():
                    groups[key].add(mp.stem + ext)
                    break

        print(f"\n{'group':<16}{'images':>9}{'mAP50':>9}{'R':>8}")
        print("-" * 42)
        for key in sorted(groups):
            names = groups[key]
            if len(names) < 5:
                continue
            d = subset(img_dir, names, tmp / f"by_{key}", classes)
            rr = model.val(data=str(d), imgsz=imgsz, verbose=False, plots=False)
            print(f"{key:<16}{len(names):>9}{rr.box.map50:>9.3f}{rr.box.mr:>8.3f}")
            by_group[key] = {"images": len(names), "mAP50": float(rr.box.map50),
                             "recall": float(rr.box.mr)}

    shutil.rmtree(tmp, ignore_errors=True)

    (run_dir / f"eval_{args.split}{args.tag}.json").write_text(json.dumps({
        "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
        "precision": float(r.box.mp), "recall": float(r.box.mr),
        "per_class": per_class, "imgsz": imgsz, "split": args.split,
        "data": args.data.parent.name, "by_size": by_size,
        **({f"by_{args.by}": by_group} if args.by else {}),
    }, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
