"""Optical-flow calibration drift test on one SoccerNet-GSR clip.

The image->pitch homography is fitted on the first frame from the ground-truth
player feet, then carried forward using only frame-to-frame homographies
(pyramidal Lucas-Kanade + RANSAC) with no per-frame correction. This is the
"optical-flow prediction with no correction" variant from the proposal.

Every frame is scored against the GSR labels: the bottom-middle of each
ground-truth player box is projected onto the pitch and compared with its
annotated bbox_pitch position (meters). As a reference, a homography is also
fitted to each frame's own labels ("per-frame label fit"); it uses the same
points it is scored on, so it is a noise floor, not a baseline.

Usage:
    python flow_drift.py --seq-dir data/SoccerNetGS/valid/SNGS-033 --out results/SNGS-033
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PERSON_CATEGORIES = {1, 2, 3}  # player, goalkeeper, referee; the ball is left out
HALF_LENGTH, HALF_WIDTH = 52.5, 34.0  # pitch coordinates are centred; assumes 105 x 68 m
ON_PITCH_MARGIN = 5.0  # drop labels further than this outside the touchlines

LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def load_labels(seq_dir):
    """Return frame paths, per-frame person arrays and per-frame annotated pitch lines.

    Person rows are (track_id, x, y, w, h, pitch_x, pitch_y).
    """
    data = json.loads((seq_dir / "Labels-GameState.json").read_text())
    images = sorted(data["images"], key=lambda im: im["file_name"])
    index = {im["image_id"]: i for i, im in enumerate(images)}
    width, height = images[0]["width"], images[0]["height"]
    people = [[] for _ in images]
    lines = [{} for _ in images]
    for a in data["annotations"]:
        t = index[a["image_id"]]
        if a["supercategory"] == "pitch":
            lines[t] = {name: np.array([[p["x"] * width, p["y"] * height] for p in pts])
                        for name, pts in a["lines"].items()}
        elif a["category_id"] in PERSON_CATEGORIES and a.get("bbox_pitch"):
            b, bp = a["bbox_image"], a["bbox_pitch"]
            px, py = bp["x_bottom_middle"], bp["y_bottom_middle"]
            if abs(px) <= HALF_LENGTH + ON_PITCH_MARGIN and abs(py) <= HALF_WIDTH + ON_PITCH_MARGIN:
                people[t].append((a["track_id"], b["x"], b["y"], b["w"], b["h"], px, py))
    people = [np.array(p, dtype=np.float64).reshape(-1, 7) for p in people]
    paths = [seq_dir / data["info"].get("im_dir", "img1") / im["file_name"] for im in images]
    return paths, people, lines


def feet(people):
    return np.stack([people[:, 1] + people[:, 3] / 2, people[:, 2] + people[:, 4]], axis=1)


def apply_h(H, pts):
    """Apply a homography to Nx2 points; also return the homogeneous w."""
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return ph[:, :2] / ph[:, 2:3], ph[:, 2]


def fit_image_to_pitch(people):
    if len(people) < 4:
        return None
    H, _ = cv2.findHomography(feet(people), people[:, 5:7], cv2.RANSAC, 1.0)
    return H


def pick_init_frame(people, min_people=8, max_error=0.3):
    """First frame whose own label fit is well conditioned (enough people, small residual)."""
    for t, p in enumerate(people):
        if len(p) >= min_people:
            H = fit_image_to_pitch(p)
            if H is not None and np.linalg.norm(residuals(H, p), axis=1).mean() < max_error:
                return t
    raise SystemExit("no frame is good enough to initialise from")


def player_mask(shape, people, pad=10):
    """255 where features may be taken, 0 on (padded) player boxes."""
    mask = np.full(shape, 255, np.uint8)
    for _, x, y, w, h, _, _ in people:
        cv2.rectangle(mask, (int(x - pad), int(y - pad)), (int(x + w + pad), int(y + h + pad)), 0, -1)
    return mask


def frame_motion(prev, cur, mask):
    """Homography mapping prev-frame pixels to cur-frame pixels, plus tracked/inlier counts."""
    p0 = cv2.goodFeaturesToTrack(prev, maxCorners=1500, qualityLevel=0.01, minDistance=8, mask=mask)
    if p0 is None or len(p0) < 8:
        return None, 0, 0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **LK_PARAMS)
    p0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **LK_PARAMS)
    # forward-backward check: keep points that track back to where they started
    good = (st.ravel() == 1) & (st_back.ravel() == 1) & (np.linalg.norm(p0 - p0_back, axis=2).ravel() < 1.0)
    n_tracked = int(good.sum())
    if n_tracked < 8:
        return None, n_tracked, 0
    F, inliers = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 1.5)
    if F is None:
        return None, n_tracked, 0
    return F, n_tracked, int(inliers.sum())


def residuals(H, people):
    """Per-person (predicted - annotated) pitch position, in meters."""
    if H is None or len(people) == 0:
        return np.zeros((0, 2))
    pred, _ = apply_h(H, feet(people))
    return pred - people[:, 5:7]


def jitter(res, prev_res, people, prev_people):
    """Mean change of a person's position error between consecutive frames."""
    prev = {tid: r for tid, r in zip(prev_people[:, 0], prev_res)}
    deltas = [np.linalg.norm(r - prev[tid]) for tid, r in zip(people[:, 0], res) if tid in prev]
    return float(np.mean(deltas)) if deltas else np.nan


def densify(poly, step=1.0):
    out = [poly[0]]
    for a, b in zip(poly[:-1], poly[1:]):
        n = max(int(np.linalg.norm(b - a) / step), 1)
        out.extend(a + (b - a) * k / n for k in range(1, n + 1))
    return np.array(out)


def pitch_model():
    """Standard pitch markings as polylines in pitch meters."""
    L, W = HALF_LENGTH, HALF_WIDTH

    def rect(x0, x1, y0, y1):
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)

    polys = [rect(-L, L, -W, W), np.array([[0.0, -W], [0.0, W]])]
    for s in (-1, 1):
        polys.append(rect(s * L, s * (L - 16.5), -20.16, 20.16))  # penalty area
        polys.append(rect(s * L, s * (L - 5.5), -9.16, 9.16))  # goal area
    a = np.linspace(0, 2 * np.pi, 73)
    polys.append(np.stack([9.15 * np.cos(a), 9.15 * np.sin(a)], axis=1))
    return [densify(p) for p in polys]


PITCH_MODEL = pitch_model()


def line_model():
    """Straight GSR line names -> two points on that line, in pitch meters.

    "top" is y = -34 and "left" is x = -52.5 in the GSR pitch frame. Circles and
    goal frames are skipped (goal frames are not on the ground plane).
    """
    L, W = HALF_LENGTH, HALF_WIDTH
    model = {
        "Side line top": ((-L, -W), (L, -W)), "Side line bottom": ((-L, W), (L, W)),
        "Side line left": ((-L, -W), (-L, W)), "Side line right": ((L, -W), (L, W)),
        "Middle line": ((0, -W), (0, W)),
    }
    for s, side in ((-1, "left"), (1, "right")):
        for prefix, depth, half in (("Big rect.", 16.5, 20.16), ("Small rect.", 5.5, 9.16)):
            x = s * (L - depth)
            model[f"{prefix} {side} main"] = ((x, -half), (x, half))
            model[f"{prefix} {side} top"] = ((s * L, -half), (x, -half))
            model[f"{prefix} {side} bottom"] = ((s * L, half), (x, half))
    return model


LINE_MODEL = line_model()


def line_reprojection_error(H_img2pitch, lines):
    """Mean pixel distance from annotated line points to the projected model lines."""
    if H_img2pitch is None:
        return np.nan
    Hinv = np.linalg.inv(H_img2pitch)
    dists = []
    for name, pts in lines.items():
        if name not in LINE_MODEL:
            continue
        a, b = (Hinv @ np.array([x, y, 1.0]) for x, y in LINE_MODEL[name])
        l = np.cross(a, b)  # image line through the two projected points
        dists.extend(np.abs(np.hstack([pts, np.ones((len(pts), 1))]) @ l) / np.hypot(l[0], l[1]))
    return float(np.mean(dists)) if dists else np.nan


def draw_pitch(img, H_img2pitch, color, thickness=2):
    Hinv = np.linalg.inv(H_img2pitch)
    # fix the sign so points in front of the camera have w > 0
    center, _ = apply_h(H_img2pitch, np.array([[img.shape[1] / 2, img.shape[0] / 2]]))
    if apply_h(Hinv, center)[1][0] < 0:
        Hinv = -Hinv
    bound = 4 * max(img.shape)
    for poly in PITCH_MODEL:
        pts, w = apply_h(Hinv, poly)
        ok = (w > 0) & (np.abs(pts) < bound).all(axis=1)
        for a, b, oa, ob in zip(pts[:-1], pts[1:], ok[:-1], ok[1:]):
            if oa and ob:
                cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), color, thickness, cv2.LINE_AA)


def overlay(frame_bgr, H_flow, H_label, lines):
    img = frame_bgr.copy()
    for pts in lines.values():
        for x, y in pts:
            cv2.circle(img, (int(x), int(y)), 4, (0, 255, 0), -1)
    if H_label is not None:
        draw_pitch(img, H_label, (0, 165, 255), 2)
    draw_pitch(img, H_flow, (0, 0, 255), 3)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seq-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overlay-frames", type=int, nargs="+", default=[1, 100, 300, 750],
                        help="1-based frame numbers to draw")
    parser.add_argument("--init-frame", type=int, default=None,
                        help="1-based frame to initialise on (default: first well-conditioned frame)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    paths, people, lines = load_labels(args.seq_dir)
    start = args.init_frame - 1 if args.init_frame else pick_init_frame(people)
    H_flow = fit_image_to_pitch(people[start])
    if H_flow is None:
        raise SystemExit(f"frame {start + 1} has fewer than 4 labelled people; cannot initialise")
    print(f"initialising on frame {start + 1} ({len(people[start])} people)")

    rows, overlays, H_flow_all, H_label_all = [], {}, [], []
    prev_gray, prev_res_flow, prev_res_label = None, None, None
    for t in range(start, len(paths)):
        frame = cv2.imread(str(paths[t]))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        n_tracked = n_inliers = 0
        motion_ok = True
        if t > start:
            F, n_tracked, n_inliers = frame_motion(prev_gray, gray, player_mask(gray.shape, people[t - 1]))
            if F is None:
                motion_ok = False  # keep the previous calibration
            else:
                # pitch = H_prev * x_prev and x_prev = F^-1 * x_cur
                H_flow = H_flow @ np.linalg.inv(F)
                H_flow /= H_flow[2, 2]
        H_label = fit_image_to_pitch(people[t])

        res_flow = residuals(H_flow, people[t])
        res_label = residuals(H_label, people[t])
        err_flow = np.linalg.norm(res_flow, axis=1)
        err_label = np.linalg.norm(res_label, axis=1)
        rows.append(dict(
            frame=t + 1, n_people=len(people[t]), n_tracked=n_tracked, n_inliers=n_inliers,
            motion_ok=int(motion_ok),
            err_flow_mean=float(err_flow.mean()) if len(err_flow) else np.nan,
            err_flow_median=float(np.median(err_flow)) if len(err_flow) else np.nan,
            err_label_mean=float(err_label.mean()) if len(err_label) else np.nan,
            line_px_flow=line_reprojection_error(H_flow, lines[t]),
            line_px_label=line_reprojection_error(H_label, lines[t]),
            jitter_flow=jitter(res_flow, prev_res_flow, people[t], people[t - 1]) if t > start else np.nan,
            jitter_label=(jitter(res_label, prev_res_label, people[t], people[t - 1])
                          if t > start and len(res_label) and len(prev_res_label) else np.nan),
        ))
        H_flow_all.append(H_flow.copy())
        H_label_all.append(H_label if H_label is not None else np.full((3, 3), np.nan))
        if t + 1 in args.overlay_frames:
            overlays[t + 1] = overlay(frame, H_flow, H_label, lines[t])
        prev_gray, prev_res_flow, prev_res_label = gray, res_flow, res_label
        if (t + 1) % 100 == 0:
            print(f"frame {t + 1}/{len(paths)}: flow error {rows[-1]['err_flow_mean']:.2f} m")

    with open(args.out / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez(args.out / "homographies.npz", H_flow=np.array(H_flow_all), H_label=np.array(H_label_all))

    frames = np.array([r["frame"] for r in rows])
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True, height_ratios=[2, 2, 1])
    ax1.plot(frames, col("err_flow_mean"), label=f"tracking only (init on frame {start + 1})", color="tab:red")
    ax1.plot(frames, col("err_label_mean"), label="label fit (reference)", color="tab:blue", alpha=0.7)
    ax1.set_ylabel("player position error (m)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(frames, col("line_px_flow"), color="tab:red")
    ax2.plot(frames, col("line_px_label"), color="tab:blue", alpha=0.7)
    ax2.set_ylabel("field-line reproj. error (px)")
    ax2.grid(alpha=0.3)
    ax3.plot(frames, col("n_inliers"), color="tab:gray")
    ax3.set_ylabel("RANSAC inliers")
    ax3.set_xlabel("frame (25 fps)")
    ax3.grid(alpha=0.3)
    fig.suptitle(f"{args.seq_dir.name}: drift of optical-flow calibration")
    fig.tight_layout()
    fig.savefig(args.out / "error_over_time.png", dpi=150)

    row_of = {r["frame"]: r for r in rows}
    if overlays:
        keys = sorted(overlays)
        fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.2))
        for ax, k in zip(np.atleast_1d(axes), keys):
            ax.imshow(overlays[k])
            ax.set_title(f"frame {k}: player error {row_of[k]['err_flow_mean']:.2f} m")
            ax.axis("off")
        fig.suptitle("red: tracking only   orange: label fit   green: annotated line points")
        fig.tight_layout()
        fig.savefig(args.out / "overlays.png", dpi=150)

    err = col("err_flow_mean")
    after = frames - frames[0]  # frames since initialisation

    def first_over(limit):
        over = np.nonzero(err > limit)[0]
        return int(after[over[0]]) if len(over) else None

    summary = dict(
        seq=args.seq_dir.name, init_frame=start + 1, n_frames=len(rows),
        motion_failures=int(len(rows) - col("motion_ok").sum()),
        err_mean=float(np.nanmean(err)), err_end=float(err[-1]),
        err_label_mean=float(np.nanmean(col("err_label_mean"))),
        **{f"err_at_{k}": (float(err[k]) if k < len(err) else None) for k in (25, 125, 250, 500)},
        **{f"frames_to_{int(m)}m": first_over(m) for m in (1.0, 2.0, 5.0)},
        jitter_flow=float(np.nanmean(col("jitter_flow"))),
        jitter_label=float(np.nanmean(col("jitter_label"))),
        line_px_flow=float(np.nanmean(col("line_px_flow"))),
        line_px_label=float(np.nanmean(col("line_px_label"))),
        min_inliers=int(col("n_inliers")[1:].min()) if len(rows) > 1 else None,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{args.seq_dir.name}: {len(rows)} frames, motion failures: {summary['motion_failures']}")
    for k in args.overlay_frames:
        if k in row_of:
            print(f"  frame {k:4d}: flow {row_of[k]['err_flow_mean']:.2f} m, "
                  f"label fit {row_of[k]['err_label_mean']:.2f} m")
    for limit in (1.0, 2.0, 5.0):
        over = np.nonzero(err > limit)[0]
        print(f"  first frame with mean error > {limit:.0f} m: {frames[over[0]] if len(over) else 'never'}")
    print(f"  mean jitter: flow {np.nanmean(col('jitter_flow')):.3f} m/frame, "
          f"label fit {np.nanmean(col('jitter_label')):.3f} m/frame")


if __name__ == "__main__":
    main()
