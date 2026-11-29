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

## Results

Metrics, computed against the SoccerNet-GSR labels over the whole 30 s clip:

* **player error**: distance in meters between each ground-truth box (bottom-middle) projected with the homography
  and its annotated pitch position, averaged over people, then over frames;
* **line error**: pixel distance from the annotated field-line points to the projected pitch model (straight lines only);
* **jitter**: frame-to-frame change of each player's position error.

We designed the correction and reset rules on five development clips. We then froze every parameter and ran
five clips we had not looked at before (held-out). All clips are from the GSR validation split.

**Held-out (4 clips: SNGS-046, -079, -085, -095)**

| version | player error, mean (m) | player error, median (m) | line error (px) | jitter (m/frame) |
|---|---|---|---|---|
| per-frame | 12.93 | 0.50 | 5.8 | 23.766 |
| moving average | 4.65 | 0.62 | 8.3 | 5.014 |
| S-G smooth (offline) | 1.80 | 0.48 | 7.8 | 0.996 |
| flow only | 4.73 | 3.09 | 40.8 | 0.133 |
| **ours** | **0.51** | **0.45** | **3.5** | **0.117** |

**Development (5 clips: SNGS-032, -033, -052, -078, -091)**

| version | player error, mean (m) | player error, median (m) | line error (px) | jitter (m/frame) |
|---|---|---|---|---|
| per-frame | 2.64 | 0.67 | 9.3 | 3.605 |
| moving average | 1.84 | 0.82 | 11.6 | 0.609 |
| S-G smooth (offline) | 1.48 | 0.67 | 11.5 | 0.247 |
| flow only | 4.86 | 2.32 | 46.4 | 0.135 |
| **ours** | **0.88** | **0.59** | **5.6** | **0.127** |

![Held-out results](results_compare/bars_heldout.png)

The per-frame calibrator is usually good (its median error is close to ours) but occasionally fails badly for a
few frames, which is what drives its mean error and jitter up; on SNGS-095 alone its mean player error is 44.75 m.
Ours avoids those failures and is also steadier than offline smoothing, which can see the future. Flow alone drifts
within seconds, which is why the correction step is needed. Per-clip numbers are in
`results_compare/{dev,heldout}/summary.csv` and error-over-time plots in `results_compare/*/*_over_time.png`.

### Data issues and exclusions

* **SNGS-035 (held-out) is left out of the held-out averages.** From about frame 377 on, the clip has no
  player pitch positions, and the annotated field-line points no longer sit on the visible lines (the per-frame
  calibrator matches the visible lines there, the annotations do not). Its numbers are still in `summary.csv`.
* **SNGS-091 (development)** has ground-truth player positions shifted by about 5.5 m for frames 20–170 (found in
  our mid-term drift test). It stays in the table; the shift inflates every version's player error there, and line
  error is not affected.

### Limitations

* Player boxes come from the ground truth, both for masking the optical flow and for scoring; there is no detector
  or tracker in the loop.
* Only 9 clips from the validation split are scored; we did not run the test split.
* The parameters were picked by hand, and the reset rule was changed after looking at a development clip
  (SNGS-032); the held-out clips are the fair comparison.
* The pitch model assumes 105 x 68 m.
* PnLCalib ran at 3.6–5.5 frames per second end to end on our machine (RTX 4070 SUPER, i7-14700KF), and the
  optical-flow step at about 25 fps at 1080p on the CPU; we did not time the full method on its own.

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

Download the SoccerNet-GSR validation split (`SoccerNet/SN-GSR-2024` on Hugging Face, or the `SoccerNet`
package with task `gamestate-2024`) into `data/SoccerNetGS/valid/`, then:

```bash
python run_calibrator.py --seq-dir data/SoccerNetGS/valid/SNGS-095 --out calib/SNGS-095.npz   # per clip
python compare.py --clips SNGS-046 SNGS-079 SNGS-085 SNGS-095 SNGS-035 --out results_compare/heldout
python make_tables.py --sets dev heldout --exclude SNGS-035
python make_minimap.py --clip SNGS-095 --homographies results_compare/heldout --out demo/SNGS-095_minimap.mp4
```

| file | purpose |
|---|---|
| `run_calibrator.py` | run PnLCalib on a clip and cache per-frame homographies |
| `compare.py` | build the five versions and score them |
| `make_tables.py` | average over clips, write tables and bar charts |
| `make_minimap.py` | side-by-side minimap demo video |
| `flow_drift.py`, `summarize.py` | mid-term drift test (flow only, initialized from ground truth); results in `results/` |

## Credits

* M. Gutiérrez-Pérez and A. Agudo, PnLCalib ([code](https://github.com/mguti97/PnLCalib), GPL-3.0; weights CC BY 4.0).
* V. Somers et al., SoccerNet Game State Reconstruction, CVPR Workshops 2024 ([data](https://github.com/SoccerNet/sn-gamestate)).
