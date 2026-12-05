#!/usr/bin/env python3
"""Detection on an image or a video with the ONNX model, without PyTorch or Ultralytics."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = ["soldier_standing", "soldier_kneeling", "soldier_prone", "tank",
           "military_vehicle", "explosion", "tank_fire"]
IMGSZ = 1536
TONE = (122.3, 40.9)
COLORS = {"soldier": (255, 80, 40), "tank": (60, 220, 160),
          "military_vehicle": (0, 200, 255), "explosion": (0, 0, 255),
          "tank_fire": (255, 0, 255)}


def group(name: str) -> str:
    return "soldier" if name.startswith("soldier") else name


def load_model(path: Path) -> ort.InferenceSession:
    available = ort.get_available_providers()
    prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    return ort.InferenceSession(str(path), providers=prov)


def letterbox(img: np.ndarray, size: int, stride: int = 32):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = ((size - nw) % stride) / 2, ((size - nh) % stride) / 2
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    out = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT,
                             value=(114, 114, 114))
    return out, r, left, top


def adjust_tone(frame: np.ndarray, target_brightness: float = TONE[0],
                target_contrast: float = TONE[1]) -> np.ndarray:
    g = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
    brightness = float(g.mean())
    a = float(np.clip(target_contrast / max(float(g.std()), 1.0), 0.5, 2.5))
    lut = np.clip((np.arange(256, dtype=np.float32) - brightness) * a + target_brightness, 0, 255)
    return cv2.LUT(frame, lut.astype(np.uint8))


def nms(b: np.ndarray, s: np.ndarray, thr: float) -> list:
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    order, keep = s.argsort()[::-1], []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        xx1 = np.maximum(b[i, 0], b[rest, 0])
        yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2])
        yy2 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area[rest] - inter + 1e-9)
        order = rest[iou <= thr]
    return keep


def detect(session: ort.InferenceSession, img: np.ndarray, conf: float = 0.25,
           iou: float = 0.5, max_det: int = 300, tone: bool = False) -> list:
    x, r, left, top = letterbox(adjust_tone(img) if tone else img, IMGSZ)
    x = np.ascontiguousarray(x[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
    p = session.run(None, {session.get_inputs()[0].name: x})[0][0].T
    scores = p[:, 4:]
    cls, sc = scores.argmax(1), scores.max(1)
    m = sc >= conf
    p, cls, sc = p[m], cls[m], sc[m]
    if not len(p):
        return []
    b = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                  p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    # NMS per class: boxes offset by the class number
    keep = nms(b + cls[:, None] * 4 * IMGSZ, sc, iou)[:max_det]
    h, w = img.shape[:2]
    out = []
    for i in keep:
        x1, y1, x2, y2 = b[i]
        x1, x2 = np.clip([(x1 - left) / r, (x2 - left) / r], 0, w)
        y1, y2 = np.clip([(y1 - top) / r, (y2 - top) / r], 0, h)
        name = CLASSES[int(cls[i])]
        out.append({"cls": name, "group": group(name), "conf": round(float(sc[i]), 3),
                    "box": [round(float(v), 1) for v in (x1, y1, x2, y2)]})
    return out


def draw(img: np.ndarray, det: list) -> np.ndarray:
    img = img.copy()
    for d in det:
        x1, y1, x2, y2 = map(int, d["box"])
        col = COLORS.get(d["group"], (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"{d['cls']} {d['conf']:.2f}", (x1, max(y1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path, help="image (.jpg/.png) or video (.mp4/...)")
    ap.add_argument("--model", type=Path, default=Path(__file__).parent / "model" / "best.onnx")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--tone", action="store_true", help="brightness/contrast correction")
    ap.add_argument("--json", type=Path, default=None, help="save the boxes to a JSON file")
    args = ap.parse_args()

    session = load_model(args.model)
    print(f"Model: {args.model.name}, provider: {session.get_providers()[0]}")

    if args.source.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        img = cv2.imread(str(args.source))
        det = detect(session, img, args.conf, args.iou, tone=args.tone)
        for d in det:
            print(f"  {d['cls']:<18}{d['conf']:.2f}  {d['box']}")
        out = args.source.with_name(f"{args.source.stem}_det.jpg")
        cv2.imwrite(str(out), draw(img, det))
        if args.json:
            args.json.write_text(json.dumps(det, indent=2))
        print(f"{len(det)} detections -> {out}")
        return 0

    cap = cv2.VideoCapture(str(args.source))
    fps, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    out = args.source.with_name(f"{args.source.stem}_det.mp4")
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    all_dets, n, t0 = [], 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        det = detect(session, frame, args.conf, args.iou, tone=args.tone)
        all_dets.append({"frame": n, "detections": det})
        writer.write(draw(frame, det))
        n += 1
    cap.release()
    writer.release()
    if args.json:
        args.json.write_text(json.dumps(all_dets))
    print(f"{n} frames, {n / (time.time() - t0):.1f} frames/s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
