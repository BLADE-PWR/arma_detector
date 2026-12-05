#!/usr/bin/env python3
"""Imports Roboflow exports into a flat raw/ folder (images/, labels/)."""

import argparse
import csv
import re
import sys
import zipfile
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LINE = re.compile(r"^\d+( -?\d+(\.\d+)?(e-?\d+)?){4}$")


def read_exclusions(p: Path) -> list:
    if not p:
        return []
    with p.open(encoding="utf-8") as f:
        return [(r["prefix"], r["reason"]) for r in csv.DictReader(f)
                if r["prefix"].strip() and not r["prefix"].startswith("#")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zips", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("raw"))
    ap.add_argument("--drop-class", action="append", default=[],
                    help="class name to drop, can be repeated")
    ap.add_argument("--exclude", type=Path, default=None,
                    help="CSV with columns prefix,reason")
    args = ap.parse_args()

    names = None
    for z in args.zips:
        with zipfile.ZipFile(z) as zf:
            n = yaml.safe_load(zf.read("data.yaml"))["names"]
            n = n if isinstance(n, list) else [n[k] for k in sorted(n)]
        if names is not None and n != names:
            print(f"[!] {z.name}: classes differ from the first zip: {n}")
            return 1
        names = n

    for d in args.drop_class:
        if d not in names:
            print(f"[!] Class '{d}' is not in {names}")
            return 1
    kept = [c for c in names if c not in args.drop_class]
    remap = {names.index(c): i for i, c in enumerate(kept)}
    print(f"Input classes:  {names}")
    print(f"Output classes: {kept}")

    exclusions = read_exclusions(args.exclude)

    img_out = args.out / "images"
    lbl_out = args.out / "labels"
    if img_out.exists() and any(img_out.iterdir()):
        print(f"[!] {img_out} is not empty, remove it before importing.")
        return 1
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    manifest = []
    seen = set()
    skipped = []
    dropped_boxes = 0
    became_background = 0

    for z in args.zips:
        with zipfile.ZipFile(z) as zf:
            files = set(zf.namelist())
            for name in sorted(files):
                p = Path(name)
                if p.suffix.lower() not in IMG_EXT or p.parent.name != "images":
                    continue
                split = p.parent.parent.name
                stem = p.stem
                if stem in seen:
                    print(f"[!] Name collision: {stem} ({z.name})")
                    return 1
                seen.add(stem)

                reason = next((r for pre, r in exclusions
                               if stem.startswith(pre)), None)
                lbl_zip = f"{p.parent.parent.as_posix()}/labels/{stem}.txt"
                text = (zf.read(lbl_zip).decode("utf-8", errors="replace")
                        if lbl_zip in files else "")
                lines = [s.strip() for s in text.splitlines() if s.strip()]
                if reason is None and any(not LINE.match(s) for s in lines):
                    reason = "unreadable label"
                if reason:
                    skipped.append((stem, split, z.name, reason))
                    continue

                out = []
                for s in lines:
                    f = s.split()
                    c = int(f[0])
                    if c not in remap:
                        dropped_boxes += 1
                        continue
                    out.append(" ".join([str(remap[c])] + f[1:]))
                if lines and not out:
                    became_background += 1

                (img_out / p.name).write_bytes(zf.read(name))
                (lbl_out / (stem + ".txt")).write_text(
                    "\n".join(out) + ("\n" if out else ""))
                manifest.append((p.name, split, z.name))

    with (args.out / "roboflow_split.csv").open("w", newline="",
                                                encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "roboflow_split", "source"])
        w.writerows(manifest)
    with (args.out / "import_skipped.csv").open("w", newline="",
                                                encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stem", "roboflow_split", "source", "reason"])
        w.writerows(skipped)
    (args.out / "data.yaml").write_text(yaml.safe_dump(
        {"names": dict(enumerate(kept))}, sort_keys=False))

    print("\n" + "=" * 60)
    print(f"Imported: {len(manifest)} images to {args.out.resolve()}")
    print(f"Skipped:  {len(skipped)} (list: import_skipped.csv)")
    for r in sorted({p[3] for p in skipped}):
        print(f"    {sum(p[3] == r for p in skipped):>4}  {r}")
    print(f"Dropped boxes of classes {args.drop_class}: {dropped_boxes}")
    print(f"Frames that became background because of it: {became_background}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
