"""Collect flow_drift.py results from several clips into one table and one plot.

Usage:
    python summarize.py --results results
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FPS = 25  # GSR clips are 25 fps

COLUMNS = [
    ("seq", "clip", "{}"),
    ("init_frame", "init frame", "{}"),
    ("err_at_25", "err @1s (m)", "{:.2f}"),
    ("err_at_125", "err @5s (m)", "{:.2f}"),
    ("err_at_250", "err @10s (m)", "{:.2f}"),
    ("err_at_500", "err @20s (m)", "{:.2f}"),
    ("err_end", "err @end (m)", "{:.2f}"),
    ("err_mean", "mean err (m)", "{:.2f}"),
    ("err_label_mean", "label fit (m)", "{:.2f}"),
    ("frames_to_2m", ">2 m after (s)", "{:.1f}"),
    ("frames_to_5m", ">5 m after (s)", "{:.1f}"),
    ("jitter_flow", "jitter (m/frame)", "{:.3f}"),
    ("line_px_flow", "line err flow (px)", "{:.1f}"),
    ("line_px_label", "line err label fit (px)", "{:.1f}"),
    ("min_inliers", "min inliers", "{}"),
]


def fmt(key, spec, value):
    if value is None:
        return "never" if key.startswith("frames_to") else "-"
    if key.startswith("frames_to"):
        value = value / FPS
    return spec.format(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--exclude", nargs="*", default=[], help="clip names to leave out")
    args = parser.parse_args()

    clip_dirs = sorted(p.parent for p in args.results.glob("*/summary.json") if p.parent.name not in args.exclude)
    summaries = [json.loads((d / "summary.json").read_text()) for d in clip_dirs]

    lines = ["| " + " | ".join(h for _, h, _ in COLUMNS) + " |",
             "|" + "---|" * len(COLUMNS)]
    for s in summaries:
        lines.append("| " + " | ".join(fmt(k, spec, s.get(k)) for k, _, spec in COLUMNS) + " |")
    table = "\n".join(lines)
    (args.results / "summary.md").write_text(table + "\n")
    print(table)

    fig, ax = plt.subplots(figsize=(10, 5))
    for d in clip_dirs:
        with open(d / "metrics.csv") as f:
            rows = list(csv.DictReader(f))
        frames = np.array([int(r["frame"]) for r in rows])
        err = np.array([float(r["err_flow_mean"]) for r in rows])
        ax.plot((frames - frames[0]) / FPS, err, label=d.name)
    ax.set_xlabel("seconds since initialisation")
    ax.set_ylabel("mean player error (m)")
    ax.set_title(f"Tracking-only calibration drift on {len(clip_dirs)} SoccerNet-GSR validation clips")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.results / "drift_all_clips.png", dpi=150)


if __name__ == "__main__":
    main()
