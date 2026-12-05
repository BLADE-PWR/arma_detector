#!/usr/bin/env python3
"""Training run that writes config.json with what it changes against the base configuration."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

BASE = dict(model="yolo11n.pt", imgsz=1280, batch=8, epochs=200,
            patience=40, seed=42)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name")
    ap.add_argument("--data", type=Path, default=Path("dataset/data.yaml"))
    ap.add_argument("--model", default=BASE["model"])
    ap.add_argument("--imgsz", type=int, default=BASE["imgsz"])
    ap.add_argument("--batch", type=int, default=BASE["batch"])
    ap.add_argument("--epochs", type=int, default=BASE["epochs"])
    ap.add_argument("--patience", type=int, default=BASE["patience"])
    ap.add_argument("--seed", type=int, default=BASE["seed"])
    ap.add_argument("--project", type=Path, default=Path("runs"))
    ap.add_argument("--note", default="", help="what the run changes and why")
    ap.add_argument("--extra", default="{}",
                    help='extra training arguments as JSON, e.g. \'{"scale":0.8}\'')
    ap.add_argument("--aug-preset", default=None,
                    help="Albumentations preset from tools/aug_presets.py, e.g. video")
    ap.add_argument("--resume", action="store_true",
                    help="resume an interrupted run from weights/last.pt")
    args = ap.parse_args()

    run_dir = args.project / args.name
    last = run_dir / "weights" / "last.pt"
    if args.resume:
        if not last.exists():
            print(f"[!] {last} not found, nothing to resume.")
            return 1
        from ultralytics import YOLO
        YOLO(str(last)).train(resume=True)
        print(f"\nNext: python tools/evaluate.py --run {args.name}")
        return 0
    if last.exists():
        print(f"[!] {run_dir} already has weights. Use --resume or another name.")
        print("    Old runs are never overwritten.")
        return 1

    if not args.data.exists():
        print(f"[!] {args.data} not found. Run tools/split_by_scene.py first.")
        return 1

    extra = json.loads(args.extra)

    current = dict(model=args.model, imgsz=args.imgsz, batch=args.batch,
                   epochs=args.epochs, patience=args.patience, seed=args.seed)
    changes = {k: v for k, v in current.items() if BASE.get(k) != v}
    if args.data.parent.name != "dataset":
        changes["data"] = args.data.parent.name
    changes.update(extra)
    if args.aug_preset:
        changes["aug_preset"] = args.aug_preset

    print("=" * 60)
    print(f"RUN: {args.name}")
    print(f"Changes against the base: {changes or 'none (baseline)'}")
    if len(changes) > 1:
        print("\n[!] More than one thing changes at once.")
        print("    If the run is worse, it will not be clear what to revert.")
    print("=" * 60 + "\n")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({
        "name": args.name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "data": str(args.data),
        "params": {**current, **extra, "aug_preset": args.aug_preset},
        "changes_vs_baseline": changes,
        "note": args.note,
    }, indent=2, ensure_ascii=False))

    if args.aug_preset:
        # augmentations are not in config.json; --resume restores them from the checkpoint
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from aug_presets import build
        extra["augmentations"] = build(args.aug_preset)

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(data=str(args.data), project=str(args.project), name=args.name,
                exist_ok=True, imgsz=args.imgsz, batch=args.batch,
                epochs=args.epochs, patience=args.patience, seed=args.seed,
                plots=True, **extra)

    print(f"\nConfig saved to {run_dir / 'config.json'}")
    print(f"Next: python tools/evaluate.py --run {args.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
