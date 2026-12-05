# arma_detector v2

Detector of soldiers and vehicles seen from a drone in Arma 3 (YOLO11n), with object tracking (BoT-SORT).

Compared with v1, the model is trained on a larger dataset and at 1536 instead of 1280, so it handles smaller
soldiers better. Classes, output format and file names are the same as in v1.

## Files

- `model/best.pt`: the model for Ultralytics (PyTorch)
- `model/best.onnx`: the same model in ONNX, for use without PyTorch
- `track.py`: detection and tracking, from a video file or frame by frame
- `detect_onnx.py`: detection only, with ONNX Runtime
- `botsort_gmc_nt04.yaml`: tracker settings
- `stitch_tracks.py`: joins tracks that broke off for a moment (used by `track.py`)
- `classes.yaml`: class list

The model files are attached to the `v2` release; put them in `model/`.

Classes: 0 `soldier_standing`, 1 `soldier_kneeling`, 2 `soldier_prone`, 3 `tank`, 4 `military_vehicle`,
5 `explosion`, 6 `tank_fire`. For counting, 0-2 are one group, `soldier`, which is what the `group` field returns.

## Usage

Install: `pip install -r requirements-track.txt`.

Live frames, e.g. from UDP:

```python
from track import Tracker

t = Tracker()                   # on a GPU: Tracker(half=True)
for frame in stream:            # numpy BGR, as from cv2
    for o in t(frame):
        print(o["id"], o["group"], o["conf"], o["box"])   # box: x1, y1, x2, y2 in px
```

The tracker remembers earlier frames, so each stream needs its own `Tracker`.

From a file: `python track.py video.mp4`. `results/video/` gets the video with boxes, `tracks.csv` and `stats.json`.

Without PyTorch (detection only): `pip install -r requirements-onnx.txt`, then
`python detect_onnx.py frame.jpg` or `python detect_onnx.py video.mp4 --json det.json`.
`detect(session, image_bgr)` returns a list of dicts with `cls`, `group`, `conf`, `box`.

## Settings

The script defaults are the settings that did best in tests:

- input size 1536 (the training size),
- confidence threshold 0.1 for tracking and 0.25 for detection only,
- NMS IoU 0.5.

The low tracking threshold is on purpose. A new track starts only from confidence 0.4; weaker detections only keep
existing tracks alive.

`stats.json` has two numbers per group. `visible` is the objects in a given frame. `total` is the unique IDs after
stitching, counting only tracks visible for at least 2 s. A single frame can show one or two objects too many, so on
the map it is better to average over the last half second.

## Brightness correction

`Tracker(tone=True)` or `--tone` matches the frame's brightness and contrast to the training data. It is off by
default, because its effect depends on the image:

- on a clean game recording (`og-video`) it helps: almost no false soldiers, and the tank is found more often and
  with the right class;
- on the image after UDP (`model-input`) it hurts, because it amplifies artefacts. Up close it finds 63% of soldiers
  instead of 82%.

With a clean image it is worth turning on, after a check on a short recording.

## Image quality

The image matters more than the model. On `og-video` up close the model finds every soldier and almost never mistakes
the background for one. On `model-input` from the same flight it finds about 80% and adds false boxes, mostly on
railing posts.

On Colab (T4) the whole `track.py` loop for 720p, including writing the video, took 55-64 ms per frame, i.e. about
16-18 frames/s.

## Limits

Soldiers smaller than about 10 px (drone high up or a large zoom) are not seen. They are found reliably from about
15 px. From far away the model sometimes takes a bright patch or a rock for a soldier, and a tank for
`military_vehicle`.
