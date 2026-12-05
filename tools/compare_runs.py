#!/usr/bin/env python3
"""Comparison table of all runs from runs/*/eval_valid.json."""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path("runs"))
    ap.add_argument("--split", default="valid")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    rows = []
    for d in sorted(args.project.iterdir()):
        if not d.is_dir():
            continue
        ev = d / f"eval_{args.split}.json"
        if not ev.exists():
            continue
        e = json.loads(ev.read_text())
        cfg_p = d / "config.json"
        cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        ch = cfg.get("changes_vs_baseline", {})
        rows.append({
            "name": d.name,
            "change": ", ".join(f"{k}={v}" for k, v in ch.items()) or "baseline",
            "mAP50": e["mAP50"], "mAP50_95": e["mAP50_95"],
            "P": e["precision"], "R": e["recall"],
            "note": cfg.get("note", ""),
        })

    if not rows:
        print(f"No results in {args.project}. Run tools/evaluate.py first.")
        return

    best = max(rows, key=lambda r: r["mAP50"])

    if args.markdown:
        print("\n| run | change | mAP50 | mAP50-95 | P | R |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            b = "**" if r is best else ""
            print(f"| {b}{r['name']}{b} | {r['change']} | "
                  f"{b}{r['mAP50']:.3f}{b} | {r['mAP50_95']:.3f} | "
                  f"{r['P']:.3f} | {r['R']:.3f} |")
    else:
        print(f"\n{'run':<22}{'change':<30}{'mAP50':>8}"
              f"{'mAP50-95':>10}{'P':>8}{'R':>8}")
        print("-" * 86)
        for r in rows:
            b = " *" if r is best else "  "
            print(f"{r['name']:<22}{r['change'][:29]:<30}{r['mAP50']:>8.3f}"
                  f"{r['mAP50_95']:>10.3f}{r['P']:>8.3f}{r['R']:>8.3f}{b}")
        print("-" * 86)
        print(f"\nBest: {best['name']} (mAP50 {best['mAP50']:.3f})")

        baseline = next((r for r in rows if r["change"] == "baseline"), None)
        if baseline and best is not baseline:
            d = best["mAP50"] - baseline["mAP50"]
            print(f"Gain over baseline: {d:+.3f}")
        worse = [r for r in rows
                 if baseline and r["mAP50"] < baseline["mAP50"]]
        if worse:
            print(f"\nRuns worse than baseline ({len(worse)}):")
            for r in worse:
                print(f"  {r['name']:<22}{r['mAP50']:.3f}  ({r['change'][:40]})")


if __name__ == "__main__":
    main()
