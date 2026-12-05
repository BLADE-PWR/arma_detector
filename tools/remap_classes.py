#!/usr/bin/env python3
"""Copy of a dataset with merged classes, the same images and the same split."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--merge", action="append", required=True,
                    help="new=old1,old2,...  (can be repeated)")
    args = ap.parse_args()

    cfg = yaml.safe_load((args.src / "data.yaml").read_text())
    names = cfg["names"]
    old = [names[k] for k in sorted(names)] if isinstance(names, dict) else names

    name_map = {n: n for n in old}
    for m in args.merge:
        new_name, olds = m.split("=", 1)
        for s in olds.split(","):
            if s not in name_map:
                print(f"[!] Class '{s}' is not in {old}")
                return 1
            name_map[s] = new_name

    new = list(dict.fromkeys(name_map[s] for s in old))
    id_map = {i: new.index(name_map[s]) for i, s in enumerate(old)}
    print(f"Classes: {old}\n      -> {new}")

    if args.dst.exists():
        print(f"[!] {args.dst} already exists, not overwriting.")
        return 1

    links = True
    for split in ("train", "valid", "test"):
        s_img = args.src / split / "images"
        if not s_img.is_dir():
            continue
        for sub in ("images", "labels"):
            (args.dst / split / sub).mkdir(parents=True)
        for img in s_img.iterdir():
            target = args.dst / split / "images" / img.name
            try:
                if not links:
                    raise OSError
                os.link(img, target)
            except OSError:
                links = False
                shutil.copy2(img, target)
        for lbl in (args.src / split / "labels").glob("*.txt"):
            out = []
            for line in lbl.read_text().splitlines():
                f = line.split()
                if len(f) >= 5:
                    out.append(" ".join([str(id_map[int(f[0])])] + f[1:]))
            (args.dst / split / "labels" / lbl.name).write_text(
                "\n".join(out) + ("\n" if out else ""))
        if (args.src / split / "meta").is_dir():
            shutil.copytree(args.src / split / "meta", args.dst / split / "meta")

    (args.dst / "data.yaml").write_text(yaml.safe_dump({
        "path": str(args.dst.resolve()),
        "train": "train/images", "val": "valid/images", "test": "test/images",
        "names": dict(enumerate(new)),
    }, sort_keys=False))
    (args.dst / "class_map.json").write_text(
        json.dumps(name_map, indent=2, ensure_ascii=False))

    print(f"Saved to {args.dst.resolve()} "
          f"({'hard links' if links else 'copies'} of the images)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
