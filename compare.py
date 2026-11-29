"""Five-way calibration comparison on SoccerNet-GSR clips (the experiment from the proposal).

Versions, all built from the same cached per-frame calibrator output (run_calibrator.py)
and the same cached frame-to-frame optical-flow homographies:

  per_frame   calibrator output each frame; failed frames hold the last good estimate
  moving_avg  causal moving average of the last --ma-window per-frame homographies
  savgol      offline Savitzky-Golay smoothing (sees future frames; reference only)
  flow_only   start from the first confident per-frame estimate, then optical flow only
  ours        optical-flow prediction, corrected by confident per-frame estimates that
              agree with it, reset to the per-frame estimate when they keep disagreeing
              or when the flow fails

Usage (inside .venv):
    python compare.py --clips SNGS-032 SNGS-033 SNGS-052 SNGS-078 SNGS-091
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from scipy.signal import savgol_filter

import flow_drift as fd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

VERSIONS = ["per_frame", "moving_avg", "savgol", "flow_only", "ours"]
REF_POINT = np.array([960.0, 970.0, 1.0])  # bottom centre of a 1920x1080 frame, always on the grass


def normalize(H):
    """Scale H so that w = +1 at REF_POINT; keeps signs consistent for element-wise averaging."""
    return H / (H[2] @ REF_POINT)


def flow_motions(seq_dir, paths, people, cache):
    """Frame-to-frame homographies F[t] (frame t-1 -> t), cached because they are slow to compute."""
    if cache.exists():
        d = np.load(cache)
        return d["F"], d["n_inliers"]
    n = len(paths)
    F = np.full((n, 3, 3), np.nan)
    n_inliers = np.zeros(n, int)
    prev = cv2.imread(str(paths[0]), cv2.IMREAD_GRAYSCALE)
    for t in range(1, n):
        cur = cv2.imread(str(paths[t]), cv2.IMREAD_GRAYSCALE)
        Ft, _, n_inliers[t] = fd.frame_motion(prev, cur, fd.player_mask(cur.shape, people[t - 1]))
        if Ft is not None:
            F[t] = Ft
        prev = cur
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, F=F, n_inliers=n_inliers)
    return F, n_inliers


def image_grid(width, height):
    xs = np.linspace(0.05, 0.95, 8) * width
    ys = np.linspace(0.35, 0.95, 5) * height
    return np.array([[x, y] for y in ys for x in xs])


def disagreement_px(H_a, H_b, grid):
    """Median pixel distance between where H_a and H_b put the same pitch points."""
    H_a, H_b = normalize(H_a), normalize(H_b)
    pitch, w_a = fd.apply_h(H_a, grid)
    _, w_b = fd.apply_h(H_b, grid)
    back, _ = fd.apply_h(np.linalg.inv(H_b), pitch)
    ok = (w_a > 0) & (w_b > 0) & np.isfinite(back).all(axis=1)  # grid points below both horizons
    if ok.sum() < 4:
        return np.inf
    return float(np.median(np.linalg.norm(back[ok] - grid[ok], axis=1)))


def build_versions(H_pf, confident, F, n_inliers, grid, args):
    n = len(H_pf)
    valid = ~np.isnan(H_pf).any(axis=(1, 2))
    t0 = int(np.argmax(confident)) if confident.any() else None
    out = {v: np.full((n, 3, 3), np.nan) for v in VERSIONS}
    events = {"corrections": 0, "resets": 0, "flow_failures": 0}
    if t0 is None:
        return out, t0, events

    # per-frame, holding the last good estimate (causal)
    last = None
    for t in range(n):
        if valid[t]:
            last = normalize(H_pf[t])
        if last is not None:
            out["per_frame"][t] = last
    pf = out["per_frame"]

    # causal moving average over per-frame estimates
    for t in range(n):
        window = pf[max(0, t - args.ma_window + 1):t + 1]
        window = window[~np.isnan(window).any(axis=(1, 2))]
        if len(window):
            out["moving_avg"][t] = normalize(window.mean(axis=0))

    # offline Savitzky-Golay, element-wise on the (held) per-frame homographies
    start = int(np.argmax(~np.isnan(pf).any(axis=(1, 2))))
    seg = pf[start:].reshape(-1, 9)
    if len(seg) > args.sg_window:
        smoothed = savgol_filter(seg, args.sg_window, args.sg_order, axis=0).reshape(-1, 3, 3)
        out["savgol"][start:] = [normalize(Hs) for Hs in smoothed]

    # flow only, from the first confident per-frame estimate
    H = normalize(H_pf[t0])
    out["flow_only"][t0] = H
    for t in range(t0 + 1, n):
        if not np.isnan(F[t]).any():
            H = normalize(H @ np.linalg.inv(F[t]))
        out["flow_only"][t] = H

    # ours: predict with flow, correct or reset with the per-frame estimate.
    # A reset needs --reset-after disagreeing per-frame estimates that agree with *each other*
    # (after carrying the previous one forward with flow), so a short burst of wrong but
    # "confident" calibrations cannot pull the track away.
    H = normalize(H_pf[t0])
    out["ours"][t0] = H
    candidate, run = None, 0
    for t in range(t0 + 1, n):
        flow_ok = not np.isnan(F[t]).any() and n_inliers[t] >= args.min_inliers
        if not flow_ok:
            events["flow_failures"] += 1
            if valid[t]:
                H, candidate, run = normalize(H_pf[t]), None, 0
                events["resets"] += 1
            out["ours"][t] = H
            continue
        H = normalize(H @ np.linalg.inv(F[t]))
        if candidate is not None:
            candidate = normalize(candidate @ np.linalg.inv(F[t]))
        if confident[t]:
            if disagreement_px(H, H_pf[t], grid) < args.gate_px:
                H = normalize((1 - args.alpha) * H + args.alpha * normalize(H_pf[t]))
                candidate, run = None, 0
                events["corrections"] += 1
            else:
                consistent = candidate is not None and disagreement_px(candidate, H_pf[t], grid) < args.gate_px
                run = run + 1 if consistent else 1
                candidate = normalize(H_pf[t])
                if run >= args.reset_after:
                    H, candidate, run = candidate, None, 0
                    events["resets"] += 1
        out["ours"][t] = H
    return out, t0, events


def evaluate(H_seq, people, lines, frames):
    """Per-frame player error (m), line error (px) and jitter (m/frame) over the given frames."""
    rows = []
    prev_res = prev_people = None
    for t in frames:
        H = H_seq[t]
        if np.isnan(H).any():
            rows.append((t, np.nan, np.nan, np.nan))
            prev_res = None
            continue
        res = fd.residuals(H, people[t])
        err = float(np.linalg.norm(res, axis=1).mean()) if len(res) else np.nan
        jit = fd.jitter(res, prev_res, people[t], prev_people) if prev_res is not None else np.nan
        rows.append((t, err, fd.line_reprojection_error(H, lines[t]), jit))
        prev_res, prev_people = res, people[t]
    return np.array(rows, dtype=float)


def n_visible_lines(lines_t):
    return sum(1 for name in lines_t if name in fd.LINE_MODEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/SoccerNetGS/valid"))
    parser.add_argument("--calib", type=Path, default=Path("calib"))
    parser.add_argument("--flow-cache", type=Path, default=Path("flow_cache"))
    parser.add_argument("--out", type=Path, default=Path("results_compare"))
    parser.add_argument("--max-rep-err", type=float, default=5.0, help="px; confident per-frame estimate")
    parser.add_argument("--min-kp", type=int, default=8, help="keypoints for a confident estimate")
    parser.add_argument("--gate-px", type=float, default=15.0, help="max disagreement for a correction")
    parser.add_argument("--alpha", type=float, default=0.2, help="weight of the per-frame estimate")
    parser.add_argument("--reset-after", type=int, default=5, help="disagreeing confident frames before reset")
    parser.add_argument("--min-inliers", type=int, default=100, help="RANSAC inliers for usable flow")
    parser.add_argument("--ma-window", type=int, default=5)
    parser.add_argument("--sg-window", type=int, default=31)
    parser.add_argument("--sg-order", type=int, default=2)
    parser.add_argument("--calib-every", type=int, default=1,
                        help="only use the calibrator on every N-th frame, for every version (speed budget)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary = []
    for clip in args.clips:
        seq_dir = args.data / clip
        paths, people, lines = fd.load_labels(seq_dir)
        calib = np.load(args.calib / f"{clip}.npz")
        H_pf = calib["H"]
        if args.calib_every > 1:
            H_pf = H_pf.copy()
            H_pf[np.arange(len(H_pf)) % args.calib_every != 0] = np.nan
        confident = (~np.isnan(H_pf).any(axis=(1, 2)) & (calib["rep_err"] <= args.max_rep_err)
                     & (calib["n_kp"] >= args.min_kp))
        F, n_inliers = flow_motions(seq_dir, paths, people, args.flow_cache / f"{clip}.npz")
        h, w = cv2.imread(str(paths[0]), cv2.IMREAD_GRAYSCALE).shape
        versions, t0, events = build_versions(H_pf, confident, F, n_inliers, image_grid(w, h), args)
        if t0 is None:
            print(f"{clip}: no confident per-frame estimate, skipped")
            continue
        frames = list(range(t0, len(paths)))
        np.savez(args.out / f"{clip}_homographies.npz", t0=t0, **versions)

        per_frame_rows = {}
        n_lines = np.array([n_visible_lines(lines[t]) for t in frames])
        pf_valid = ~np.isnan(H_pf).any(axis=(1, 2))
        for v in VERSIONS:
            m = per_frame_rows[v] = evaluate(versions[v], people, lines, frames)
            scored = ~np.isnan(m[:, 1])
            row = dict(
                clip=clip, version=v, t0=t0 + 1,
                player_err=float(np.nanmean(m[:, 1])), player_err_median=float(np.nanmedian(m[:, 1])),
                line_px=float(np.nanmean(m[:, 2])),
                jitter=float(np.nanmean(m[:, 3])), coverage=float(np.mean(scored)),
                # share of scored frames whose mean player error is under 2 m
                frac_under_2m=float(np.mean(m[scored, 1] < 2.0)) if scored.any() else None,
                calib_success=float(pf_valid.mean()), calib_confident=float(confident.mean()),
            )
            # few visible straight field lines (<= 3) versus more, from the line annotations
            for label, sel in (("few_lines", n_lines <= 3), ("many_lines", n_lines > 3)):
                row[f"frames_{label}"] = int(sel.sum())
                row[f"player_err_{label}"] = float(np.nanmean(m[sel, 1])) if sel.any() else None
                row[f"line_px_{label}"] = float(np.nanmean(m[sel, 2])) if sel.any() else None
            summary.append(row)
        print(f"{clip}: start frame {t0 + 1}, calibrator success {pf_valid.mean():.0%}, "
              f"confident {confident.mean():.0%}, {events}")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
        for v in VERSIONS:
            m = per_frame_rows[v]
            ax1.plot((m[:, 0] - t0) / 25, m[:, 1], label=v, lw=1.2)
            ax2.plot((m[:, 0] - t0) / 25, m[:, 2], lw=1.2)
        ax1.set_ylabel("player error (m)")
        ax1.legend(ncol=5, fontsize=8)
        ax1.grid(alpha=0.3)
        ax2.set_ylabel("line error (px)")
        ax2.set_xlabel("seconds since start")
        ax2.grid(alpha=0.3)
        fig.suptitle(clip)
        fig.tight_layout()
        fig.savefig(args.out / f"{clip}_over_time.png", dpi=130)
        plt.close(fig)

    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))

    print(f"\n{'clip':10s} {'version':11s} {'player m':>9s} {'line px':>8s} {'jitter':>7s} {'cover':>6s}")
    for s in summary:
        print(f"{s['clip']:10s} {s['version']:11s} {s['player_err']:9.2f} {s['line_px']:8.1f} "
              f"{s['jitter']:7.3f} {s['coverage']:6.0%}")


if __name__ == "__main__":
    main()
