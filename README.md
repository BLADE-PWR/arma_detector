# arma-detector

Object detection in drone footage from Arma 3 (YOLO11n) and tracking of the detected objects (BoT-SORT).
Modules 4 and 5 of the project "Battlefield decision support system": training the detector on a dataset generated
in the game, and the model package for the server.

Classes: `soldier_standing`, `soldier_kneeling`, `soldier_prone`, `tank`, `military_vehicle`, `explosion`,
`tank_fire`. For counting, the three soldier poses are one group, `soldier`.

## Layout

```
tools/                       data preparation, training, evaluation, tracking on video
tools/trackers/              tracker settings
notebooks/                   training on Colab (T4) with a run queue
delivery/arma_detector_v2/   package handed to the server: ONNX detection and tracking
runs/                        config and evaluation results of each run
```

Datasets and recordings are not in the repository. The weights of the final model (`s6_v2_imgsz1536`: `best.pt`,
`best.onnx`) are attached to the `v2` release.

## Install

```bash
pip install -r requirements.txt
```

## Data preparation and training

```bash
python tools/import_roboflow.py roboflow_part01.zip roboflow_part02.zip \
    --out raw/ --drop-class building --exclude tools/raw_exclusions.csv
python tools/analyze_dataset.py raw/
python tools/split_by_scene.py raw/ dataset/
python tools/train.py --name s1_baseline
python tools/evaluate.py --run s1_baseline
python tools/compare_runs.py
```

The train, valid and test split is made by scene, not randomly by frame. Neighbouring frames of one scene are nearly
identical, so a random split inflates the result. Once created, the validation set does not change; new data goes
only to train (`tools/extend_dataset.py`). Each run changes one thing against the previous one and records it in
`runs/<run>/config.json`. All training runs use `seed=42`.

## Results

`valid`: 322 frames from 72 scenes, the same set for all runs.
`valid_small`: 275 frames from the second session, mostly small objects (median soldier 36 px).
`test`: 323 frames from scenes not used in training, evaluated for the baseline and the final model only.

| run | change | mAP50 valid | mAP50-95 valid | mAP50 valid_small |
|---|---|---|---|---|
| s1_baseline | baseline, imgsz 1280 | 0.829 | 0.522 | 0.422 |
| s1b_soldier_merged | three poses as one class | 0.803 | 0.541 | |
| s3_imgsz_1536 | imgsz 1536 | 0.815 | 0.515 | 0.513 |
| s4_noise | video-like augmentations | 0.829 | 0.514 | 0.489 |
| s5_data_v2 | dataset v2 | 0.833 | 0.563 | 0.882 |
| s6_v2_imgsz1536 | dataset v2 and imgsz 1536 | 0.863 | 0.599 | 0.891 |

`python tools/compare_runs.py` prints the `valid` table. The breakdown per class and per object size is in
`runs/<run>/eval_valid.json`.

On `test` s1_baseline reaches mAP50 0.814 and mAP50-95 0.493, and s6_v2_imgsz1536 0.858 and 0.578
(`python tools/evaluate.py --run <run> --split test`, saved in `runs/<run>/eval_test.json`).

## Tracking on video

```bash
python tools/track_video.py video.mp4 --runs s6_v2_imgsz1536 --conf 0.1 \
    --tracker tools/trackers/botsort_gmc_nt04.yaml --nms-iou 0.5
```

`--tone 122.3 40.9` matches the frame's brightness and contrast to the training set. It helps on a clean game
recording, but on the image after UDP transmission it amplifies artefacts, so it is off by default.

How to use the model on the server: `delivery/arma_detector_v2/README.md`.
