### dev (5 clips: SNGS-032, SNGS-033, SNGS-052, SNGS-078, SNGS-091)

| version | player error, mean (m) | player error, median (m) | line error (px) | jitter (m/frame) | frames under 2 m |
|---|---|---|---|---|---|
| per-frame | 2.64 | 0.67 | 9.3 | 3.605 | 89% |
| moving average | 1.84 | 0.82 | 11.6 | 0.609 | 87% |
| S-G smooth (offline) | 1.48 | 0.67 | 11.5 | 0.247 | 87% |
| flow only | 4.86 | 2.32 | 46.4 | 0.135 | 47% |
| ours | 0.88 | 0.59 | 5.6 | 0.127 | 93% |

Per-frame calibrator: succeeded on 99.9% of frames, confident on 94.1% (mean over clips).

#### dev: by number of visible field lines

| version | player error, <= 3 lines (m) | player error, > 3 lines (m) | line error, <= 3 lines (px) | line error, > 3 lines (px) |
|---|---|---|---|---|
| per-frame | 0.76 | 2.78 | 5.4 | 9.6 |
| moving average | 0.90 | 1.90 | 13.4 | 11.5 |
| S-G smooth (offline) | 0.80 | 1.53 | 6.4 | 11.9 |
| flow only | 2.45 | 5.03 | 30.9 | 47.5 |
| ours | 0.56 | 0.91 | 4.3 | 5.7 |

Frames: 251 with <= 3 visible lines, 3499 with more.

### heldout (4 clips: SNGS-046, SNGS-079, SNGS-085, SNGS-095)

| version | player error, mean (m) | player error, median (m) | line error (px) | jitter (m/frame) | frames under 2 m |
|---|---|---|---|---|---|
| per-frame | 12.93 | 0.50 | 5.8 | 23.766 | 97% |
| moving average | 4.65 | 0.62 | 8.3 | 5.014 | 96% |
| S-G smooth (offline) | 1.80 | 0.48 | 7.8 | 0.996 | 92% |
| flow only | 4.73 | 3.09 | 40.8 | 0.133 | 50% |
| ours | 0.51 | 0.45 | 3.5 | 0.117 | 100% |

Per-frame calibrator: succeeded on 99.2% of frames, confident on 91.3% (mean over clips).

#### heldout: by number of visible field lines

| version | player error, <= 3 lines (m) | player error, > 3 lines (m) | line error, <= 3 lines (px) | line error, > 3 lines (px) |
|---|---|---|---|---|
| per-frame | 2.53 | 16.99 | 6.7 | 5.4 |
| moving average | 2.75 | 5.39 | 10.4 | 7.5 |
| S-G smooth (offline) | 3.08 | 1.31 | 7.3 | 8.1 |
| flow only | 3.53 | 5.20 | 40.2 | 41.1 |
| ours | 0.44 | 0.53 | 4.4 | 3.2 |

Frames: 842 with <= 3 visible lines, 2158 with more.

### test (47 clips: SNGS-116, SNGS-117, SNGS-118, SNGS-119, SNGS-120, SNGS-121, SNGS-122, SNGS-123, SNGS-124, SNGS-126, SNGS-127, SNGS-128, SNGS-129, SNGS-130, SNGS-131, SNGS-132, SNGS-133, SNGS-134, SNGS-135, SNGS-136, SNGS-137, SNGS-138, SNGS-139, SNGS-140, SNGS-141, SNGS-142, SNGS-143, SNGS-144, SNGS-145, SNGS-146, SNGS-147, SNGS-148, SNGS-149, SNGS-150, SNGS-187, SNGS-188, SNGS-189, SNGS-190, SNGS-191, SNGS-192, SNGS-193, SNGS-195, SNGS-196, SNGS-197, SNGS-198, SNGS-199, SNGS-200)

| version | player error, mean (m) | player error, median (m) | line error (px) | jitter (m/frame) | frames under 2 m |
|---|---|---|---|---|---|
| per-frame | 63.10 | 0.64 | 15.3 | 81.988 | 88% |
| moving average | 163.95 | 0.76 | 18.1 | 129.358 | 86% |
| S-G smooth (offline) | 392.35 | 0.68 | 18.0 | 363.070 | 85% |
| flow only | 139.44 | 21.58 | 89.7 | 155.040 | 46% |
| ours | 1.18 | 0.59 | 12.5 | 0.122 | 92% |

Per-frame calibrator: succeeded on 93.7% of frames, confident on 75.6% (mean over clips).

#### test: by number of visible field lines

| version | player error, <= 3 lines (m) | player error, > 3 lines (m) | line error, <= 3 lines (px) | line error, > 3 lines (px) |
|---|---|---|---|---|
| per-frame | 7.99 | 81.88 | 26.7 | 11.7 |
| moving average | 8.52 | 216.21 | 31.8 | 13.7 |
| S-G smooth (offline) | 17.59 | 519.46 | 31.3 | 13.9 |
| flow only | 9.53 | 184.38 | 75.0 | 95.4 |
| ours | 2.37 | 0.81 | 23.2 | 9.2 |

Frames: 8288 with <= 3 visible lines, 26154 with more.
