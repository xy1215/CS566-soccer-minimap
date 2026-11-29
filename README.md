# CS566-soccer-minimap

Temporally stable camera calibration for broadcast soccer minimaps.
CS 566 (Introduction to Computer Vision), Fall 2026 — Sumedh Kulkarni, Yang Li, Charlie Shireman.

**Project webpage:** https://xy1215.github.io/CS566-soccer-minimap/

To put players from a TV broadcast onto a top-down map, you need the homography between the image and the
pitch in every frame. Most systems estimate it from scratch in each frame. We carry it forward from the
previous frame with optical flow and only correct it with the per-frame estimate when that estimate looks
reliable, and we test whether this gives more accurate and more stable player positions.

![Worst per-frame failure on a held-out clip](demo/SNGS-095_worst_frame.jpg)

*SNGS-095 (held-out), t = 28.1 s. Red: per-frame calibration, which fails completely in this frame. Cyan: ours.
Bottom: minimaps for each; filled dots are projected players, hollow circles are the annotated positions.*

Demo videos: [SNGS-032](demo/SNGS-032_minimap.mp4) (development clip), [SNGS-095](demo/SNGS-095_minimap.mp4) (held-out clip).

## Method

* **Per-frame calibrator:** [PnLCalib](https://github.com/mguti97/PnLCalib) (single-view SoccerNet weights, with PnL
  refinement). We take the ground plane of its camera as the image-to-pitch homography. A per-frame estimate is
  *confident* when its keypoint reprojection error is at most 5 px and it found at least 8 keypoints.
* **Prediction:** each frame we track up to 1,500 corners outside the player boxes with pyramidal Lucas-Kanade,
  keep points that pass a forward-backward check, and fit a frame-to-frame homography with RANSAC. The previous
  calibration is carried forward through it.
* **Correction:** if the confident per-frame estimate is within 15 px of the prediction (median over an image grid),
  we blend it in with weight 0.2.
* **Reset:** if confident per-frame estimates disagree with the prediction for 5 frames in a row *and agree with each
  other* (after carrying the previous one forward with flow), we switch to the per-frame estimate. Requiring them to
  agree with each other stops a short burst of wrong but confident per-frame estimates from pulling the track away.

We compare five versions built from the same cached calibrator output and the same optical flow:

| version | what it is |
|---|---|
| per-frame | calibrator output every frame (a failed frame keeps the last estimate) |
| moving average | causal average of the last 5 per-frame homographies |
| S-G smooth (offline) | Savitzky-Golay filter, window 31, order 2; uses future frames, so it is a reference, not a real-time option |
| flow only | start from the first confident estimate, then optical flow only |
| ours | flow prediction + correction + reset |

## Evaluation protocol

Metrics, computed against the SoccerNet-GSR labels over the whole 30 s clip:

* **player error**: distance in meters between each ground-truth box (bottom-middle) projected with the homography
  and its annotated pitch position, averaged over the people in a frame. We report the mean and the median over
  frames, and the share of frames under 2 m;
* **line error**: pixel distance from the annotated field-line points to the projected pitch model (straight lines only);
* **jitter**: frame-to-frame change of each player's position error.

Three sets of clips, used in this order:

1. **development** (5 validation clips): we designed the correction and reset rules on these;
2. **held-out** (5 more validation clips): run once with every parameter frozen;
3. **test** (the 49 labelled clips of the GSR test split): run once with the same frozen parameters.

**Exclusion rule:** a clip is left out of the averages if fewer than 90% of its frames have labelled players. We wrote
this rule after finding the problem in SNGS-035 (held-out), and before running the test split. It removes SNGS-035
(50%), SNGS-125 (64%) and SNGS-194 (89%). Their numbers are still in the per-clip `summary.csv` files.

## Results

### Test split (47 clips)

| version | player error, median (m) | frames under 2 m | line error (px) | player error, mean (m) | jitter (m/frame) |
|---|---|---|---|---|---|
| per-frame | 0.64 | 88% | 15.3 | 63.10 | 81.988 |
| moving average | 0.76 | 86% | 18.1 | 163.95 | 129.358 |
| S-G smooth (offline) | 0.68 | 85% | 18.0 | 392.35 | 363.070 |
| flow only | 21.58 | 46% | 89.7 | 139.44 | 155.040 |
| **ours** | **0.59** | **92%** | **12.5** | **1.18** | **0.122** |

![Test results](results_compare/bars_test.png)

The mean and jitter of every version except ours are dominated by a few frames where the homography blows up
(players projected kilometers away), so the median, the share of frames under 2 m and the line error are the
fairer comparison. Clip by clip, ours beats per-frame on jitter in 47 of 47 clips, on line error in 40, on the share
of frames under 2 m in 35 and on median player error in 34. The one clip where ours is clearly worse is SNGS-144
(median more than 0.2 m worse, line error 139 px versus 71 px). In four clips (SNGS-127, -133, -144, -190) both
per-frame and ours have line errors above 20 px; we have not checked whether the calibrator or the labels are at
fault there, and we kept them in. The calibrator produced an estimate for 93.7% of test frames and a confident one
for 75.6%, lower than on the validation clips (99%+ and 91-94%), which is also why flow only drifts further here.

### Validation clips

| version | development: median (m) | development: mean (m) | development: line (px) | held-out: median (m) | held-out: mean (m) | held-out: line (px) |
|---|---|---|---|---|---|---|
| per-frame | 0.67 | 2.64 | 9.3 | 0.50 | 12.93 | 5.8 |
| moving average | 0.82 | 1.84 | 11.6 | 0.62 | 4.65 | 8.3 |
| S-G smooth (offline) | 0.67 | 1.48 | 11.5 | 0.48 | 1.80 | 7.8 |
| flow only | 2.32 | 4.86 | 46.4 | 3.09 | 4.73 | 40.8 |
| **ours** | **0.59** | **0.88** | **5.6** | **0.45** | **0.51** | **3.5** |

Held-out is SNGS-046, -079, -085, -095 (SNGS-035 excluded); development is SNGS-032, -033, -052, -078, -091.
Full tables, including jitter and the share of frames under 2 m, are in `results_compare/tables.md`.

### Few versus many visible field lines

We expected the biggest gains in frames with only a few visible lines. The data does not show that: the per-frame
calibrator's worst failures are in frames with more lines. Ours is better in both groups.

| test split | player error, <= 3 lines (m) | player error, > 3 lines (m) | line error, <= 3 lines (px) | line error, > 3 lines (px) |
|---|---|---|---|---|
| per-frame | 7.99 | 81.88 | 26.7 | 11.7 |
| ours | 2.37 | 0.81 | 23.2 | 9.2 |

(8,288 frames with at most 3 visible straight lines, 26,154 with more; frame-weighted means. The development and
held-out splits show the same pattern; see `results_compare/tables.md`.)

### End-to-end tracking (YOLO + ByteTrack)

We detected people with YOLO11m (COCO weights, not fine-tuned) and linked them with ByteTrack (both from
Ultralytics), placed the bottom-middle of each tracked box on the pitch with each calibration, dropped boxes more
than 5 m outside the touchlines, and scored HOTA and IDF1 with TrackEval. Tracks and ground truth are matched by
pitch distance with similarity max(0, 1 - d / 5 m). **This is our own pitch-space variant, not the official
SoccerNet GS-HOTA**, so the numbers are not comparable with published GS-HOTA scores. "Label fit" places the tracks
with a homography fitted to each frame's ground-truth players: a reference for what this detector and tracker reach
with a near-perfect calibration.

| placement | development HOTA | development IDF1 | held-out HOTA | held-out IDF1 |
|---|---|---|---|---|
| per-frame | 51.2 | 56.9 | 60.4 | 65.3 |
| moving average | 49.3 | 56.0 | 59.0 | 65.4 |
| S-G smooth (offline) | 49.6 | 54.9 | 58.8 | 64.1 |
| flow only | 34.7 | 39.2 | 41.1 | 48.5 |
| **ours** | **54.9** | **59.0** | **64.1** | **67.1** |
| label fit (reference) | 64.7 | 61.6 | 69.5 | 67.5 |

We did not run tracking on the test split.

### Running the calibrator less often

If only every N-th frame gets a calibrator estimate (every version gets the same frames; per-frame keeps the last
estimate in between), ours with N = 5 is still better than per-frame with an estimate in every frame on the
validation clips:

| calibrator on every | per-frame, median / mean (m) | ours, median / mean (m) | ours, line (px) | ours, frames under 2 m |
|---|---|---|---|---|
| 1st frame (development) | 0.67 / 2.64 | 0.59 / 0.88 | 5.6 | 93% |
| 1st frame (held-out) | 0.50 / 12.93 | 0.45 / 0.51 | 3.5 | 100% |
| 5th frame (development) | 0.84 / 3.51 | 0.75 / 1.34 | 12.5 | 80% |
| 5th frame (held-out) | 0.63 / 3.66 | 0.53 / 0.74 | 6.9 | 96% |
| 10th frame (development) | 1.09 / 4.61 | 1.06 / 1.88 | 19.7 | 70% |
| 10th frame (held-out) | 0.79 / 2.20 | 0.72 / 1.17 | 12.0 | 87% |
| 25th frame (development) | 2.02 / 8.89 | 1.64 / 3.74 | 35.9 | 58% |
| 25th frame (held-out) | 1.46 / 2.26 | 2.75 / 4.99 | 40.6 | 53% |

At N = 25 ours falls behind on the held-out clips. A reset needs 5 disagreeing estimates in a row, which at N = 25 is
5 seconds, so a drifted track stays wrong for a long time; the reset rule would need to change for sparse calibration.
(`compare.py --calib-every N`; not run on the test split.)

### Speed

`benchmark.py` on SNGS-095, 1080p, 196 frames, desktop with an RTX 4070 SUPER and an i7-14700KF, nothing else running:

| stage | ms per frame |
|---|---|
| read image | 12.4 |
| optical flow (corners, LK, RANSAC) | 41.9 |
| calibrator networks (GPU) | 113.7 |
| calibrator geometric fit (CPU) | 57.7 |
| our correction step | 0.2 |

Per-frame calibration alone runs at 5.4 fps; ours with the calibrator on every frame at 4.4 fps. From the stage times,
running the calibrator every 5th frame would cost about 89 ms per frame (about 11 fps); we estimated this from the
table and did not time it directly. Apple M4: see [Timing on a Mac](#timing-on-a-mac).

### Data issues

* **SNGS-035 (held-out):** from about frame 377 on, the clip has no player pitch positions, and the annotated
  field-line points no longer sit on the visible lines (the per-frame calibrator matches the visible lines there, the
  annotations do not). Excluded by the rule above.
* **SNGS-125, SNGS-194 (test):** fewer than 90% of frames with labelled players. Excluded by the rule above; we did
  not inspect them further.
* **SNGS-091 (development):** ground-truth player positions are shifted by about 5.5 m for frames 20–170 (found in
  our mid-term drift test). It stays in; the shift inflates every version's player error there, and line error is
  not affected.

### Limitations

* Player boxes come from the ground truth, both for masking the optical flow and for the five-way comparison; only
  the tracking experiment uses a detector.
* The parameters were picked by hand, and the reset rule was changed after looking at a development clip
  (SNGS-032). The held-out and test clips are the fair comparison.
* The tracking metric is our own pitch-space version of HOTA, not GS-HOTA.
* The pitch model assumes 105 x 68 m.
* The minimap demo colours teams from the ground-truth team labels, not from colour clustering as planned in the
  proposal.

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt

# PnLCalib code and single-view weights (GPL-3.0, not included in this repo)
git clone https://github.com/mguti97/PnLCalib.git third_party/PnLCalib
mkdir -p third_party/weights
curl -L -o third_party/weights/SV_kp https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp
curl -L -o third_party/weights/SV_lines https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines
```

Then (inside the venv):

```bash
python prepare_split.py --split test        # downloads each labelled clip, runs the calibrator, caches optical flow
python compare.py --clips $(ls data/SoccerNetGS/test) --data data/SoccerNetGS/test --out results_compare/test
python make_tables.py --sets dev heldout test --exclude SNGS-035 SNGS-125 SNGS-194
python make_minimap.py --clip SNGS-095 --homographies results_compare/heldout --out demo/SNGS-095_minimap.mp4
python detect_track.py --clips SNGS-046 SNGS-079 SNGS-085 SNGS-095
python eval_tracking.py --set heldout --clips SNGS-046 SNGS-079 SNGS-085 SNGS-095
```

`prepare_split.py --split valid --clips ...` does the same for validation clips.

| file | purpose |
|---|---|
| `prepare_split.py` | download clips from Hugging Face one at a time, run the calibrator and the flow cache |
| `run_calibrator.py` | run PnLCalib on a clip and cache per-frame homographies |
| `compare.py` | build the five versions and score them (`--calib-every N` for sparse calibration) |
| `make_tables.py` | average over clips, write tables and bar charts |
| `make_minimap.py` | side-by-side minimap demo video |
| `detect_track.py`, `eval_tracking.py` | YOLO + ByteTrack and pitch-space HOTA / IDF1 |
| `benchmark.py` | per-stage timing (CUDA, Apple MPS or CPU) |
| `flow_drift.py`, `summarize.py` | mid-term drift test (flow only, initialized from ground truth); results in `results/` |

### Timing on a Mac

```bash
git clone https://github.com/xy1215/CS566-soccer-minimap.git && cd CS566-soccer-minimap
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
git clone https://github.com/mguti97/PnLCalib.git third_party/PnLCalib && mkdir -p third_party/weights
curl -L -o third_party/weights/SV_kp https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp
curl -L -o third_party/weights/SV_lines https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines
python prepare_split.py --split valid --clips SNGS-095 --download-only
PYTORCH_ENABLE_MPS_FALLBACK=1 python benchmark.py --seq-dir data/SoccerNetGS/valid/SNGS-095 --frames 200 --out results_compare/benchmark_m4.json
```

The networks run on the Mac GPU (MPS); `PYTORCH_ENABLE_MPS_FALLBACK=1` sends any operation MPS does not support to
the CPU instead of failing.

## Credits

* M. Gutiérrez-Pérez and A. Agudo, PnLCalib ([code](https://github.com/mguti97/PnLCalib), GPL-3.0; weights CC BY 4.0).
* V. Somers et al., SoccerNet Game State Reconstruction, CVPR Workshops 2024 ([data](https://github.com/SoccerNet/sn-gamestate)).
* Ultralytics YOLO11 and its ByteTrack implementation (AGPL-3.0); J. Luiten et al., TrackEval (HOTA, IDF1).
