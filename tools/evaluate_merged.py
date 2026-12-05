#!/usr/bin/env python3
"""Evaluates models with different class sets in one shared class space (class_map.json)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SIZE_BINS = [(0, 32, "small"), (32, 96, "medium"), (96, 10**9, "large")]


def xywhn_to_xyxy(a, W, H):
    x, y, w, h = a.T
    return np.stack([(x - w / 2) * W, (y - h / 2) * H,
                     (x + w / 2) * W, (y + h / 2) * H], 1)


def match(pred_cls, true_cls, iou, thresholds):
    correct = np.zeros((len(pred_cls), len(thresholds)), dtype=bool)
    if not len(pred_cls) or not len(true_cls):
        return correct
    iou = iou * (true_cls[:, None] == pred_cls[None, :])
    matched = np.zeros((iou.shape[0], len(thresholds)), dtype=bool)
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        free = np.where(matched, 0, iou[:, j, None])
        k = free.argmax(0)
        correct[j] = free[k, range(len(thresholds))] >= thresholds
        matched[k, range(len(thresholds))] |= correct[j]
    return correct


def evaluate(model, id_map, img_dir, imgsz, nc):
    from torchvision.ops import batched_nms
    from ultralytics.utils.metrics import box_iou
    thresholds = np.linspace(0.5, 0.95, 10)
    stats = []
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    for p in images:
        r = model.predict(str(p), imgsz=imgsz, conf=0.001, iou=0.7,
                          max_det=300, verbose=False)[0]
        H, W = r.orig_shape
        b = r.boxes
        pb = b.xyxy.cpu()
        pc = torch.tensor([id_map[int(c)] for c in b.cls.cpu()],
                          dtype=torch.long)
        ps = b.conf.cpu()
        if len(pb):
            keep = batched_nms(pb, ps, pc, 0.7)
            pb, pc, ps = pb[keep], pc[keep], ps[keep]

        lbl = img_dir.parent / "labels" / (p.stem + ".txt")
        g = np.array([[float(x) for x in s.split()[:5]]
                      for s in (lbl.read_text().splitlines() if lbl.exists() else [])
                      if len(s.split()) >= 5]).reshape(-1, 5)
        tc = g[:, 0].astype(int)
        tb = xywhn_to_xyxy(g[:, 1:], W, H)
        scale = imgsz / max(W, H)
        size = np.maximum(g[:, 3] * W, g[:, 4] * H) * scale

        iou = (box_iou(torch.tensor(tb, dtype=torch.float32), pb).numpy()
               if len(tb) and len(pb) else np.zeros((len(tb), len(pb))))
        correct = match(pc.numpy(), tc, iou, thresholds)
        stats.append((correct, ps.numpy(), pc.numpy(), tc, size,
                      iou, tb))
    return stats


def metrics(stats, names):
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([s[0] for s in stats])
    conf = np.concatenate([s[1] for s in stats])
    pcls = np.concatenate([s[2] for s in stats])
    tcls = np.concatenate([s[3] for s in stats])
    if not len(tcls):
        return None
    out = ap_per_class(tp, conf, pcls, tcls, names=names)
    p, r, ap, classes = out[2], out[3], out[5], out[6]
    return {
        "mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()),
        "P": float(p.mean()), "R": float(r.mean()),
        "per_class": {names[int(c)]: {"AP50": float(ap[i, 0]),
                                      "AP50_95": float(ap[i].mean()),
                                      "P": float(p[i]), "R": float(r[i])}
                      for i, c in enumerate(classes)},
    }


def recall_by_size(stats, cid):
    out = {}
    for lo, hi, name in SIZE_BINS:
        hits = total = 0
        for _correct, conf, pc, tc, size, iou, _ in stats:
            for g in np.flatnonzero((tc == cid) & (size >= lo) & (size < hi)):
                total += 1
                ok = (pc == cid) & (conf >= 0.25)
                if ok.any() and (iou[g, ok] >= 0.5).any():
                    hits += 1
        out[name] = (hits / total if total else None, total)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", type=Path, required=True,
                    help="data.yaml of the dataset in the target class space")
    ap.add_argument("--project", type=Path, default=Path("runs"))
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--imgsz", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.data.read_text())
    names = cfg["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    name_to_id = {v: k for k, v in names.items()}
    root = Path(cfg.get("path", args.data.parent))
    img_dir = root / args.split / "images"
    cmap_p = args.data.parent / "class_map.json"
    class_map = json.loads(cmap_p.read_text()) if cmap_p.exists() else {}

    from ultralytics import YOLO

    results = {}
    for run in args.runs:
        run_dir = args.project / run
        model = YOLO(str(run_dir / "weights" / "best.pt"))
        imgsz = args.imgsz
        if imgsz is None and (run_dir / "config.json").exists():
            imgsz = json.loads((run_dir / "config.json").read_text())[
                "params"].get("imgsz")
        imgsz = imgsz or 1280

        try:
            id_map = {i: name_to_id[class_map.get(n, n)]
                      for i, n in model.names.items()}
        except KeyError as e:
            print(f"[!] {run}: model class {e} does not map to {list(names.values())}")
            return 1

        print(f"\n{run}: imgsz={imgsz}, mapping "
              f"{ {model.names[i]: names[j] for i, j in id_map.items()} }")
        stats = evaluate(model, id_map, img_dir, imgsz, len(names))
        m = metrics(stats, names)
        m["by_size"] = {names[c]: recall_by_size(stats, c) for c in names}
        m["imgsz"] = imgsz
        results[run] = m

    print("\n" + "=" * 78)
    print(f"SHARED CLASS SPACE: {list(names.values())}   split={args.split}")
    print("=" * 78)
    print(f"{'run':<26}{'mAP50':>8}{'mAP50-95':>10}{'P':>7}{'R':>7}")
    for run, m in results.items():
        print(f"{run:<26}{m['mAP50']:>8.3f}{m['mAP50_95']:>10.3f}"
              f"{m['P']:>7.3f}{m['R']:>7.3f}")

    print(f"\n{'AP50 per class':<26}" + "".join(f"{r[:14]:>16}" for r in results))
    for c in names.values():
        print(f"{c:<26}" + "".join(
            f"{results[r]['per_class'].get(c, {}).get('AP50', float('nan')):>16.3f}"
            for r in results))

    print("\nRECALL by size (px at the input, conf>=0.25, IoU>=0.5)")
    for c in names.values():
        for _, _, b in SIZE_BINS:
            n = next(iter(results.values()))["by_size"][c][b][1]
            if not n:
                continue
            print(f"  {c:<18}{b:<9}n={n:<5}" + "".join(
                f"{results[r]['by_size'][c][b][0]:>16.3f}" for r in results))

    out = args.project / f"merged_{args.data.parent.name}_{args.split}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
