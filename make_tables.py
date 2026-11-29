"""Average compare.py results over clips: a markdown table per clip set and a bar chart for slides.

Usage:
    python make_tables.py --sets dev heldout
"""
import argparse
import csv
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare import VERSIONS

LABELS = {"per_frame": "per-frame", "moving_avg": "moving\naverage", "savgol": "S-G smooth\n(offline)",
          "flow_only": "flow\nonly", "ours": "ours"}
COLORS = dict(zip(VERSIONS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
METRICS = [("player_err", "player error, mean (m)", "{:.2f}"),
           ("player_err_median", "player error, median (m)", "{:.2f}"),
           ("line_px", "line error (px)", "{:.1f}"),
           ("jitter", "jitter (m/frame)", "{:.3f}"),
           ("frac_under_2m", "frames under 2 m", "{:.0%}")]


def load(path, exclude):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["clip"] not in exclude]
    clips = sorted({r["clip"] for r in rows})
    means = {v: {k: float(np.mean([float(r[k]) for r in rows if r["version"] == v])) for k, _, _ in METRICS}
             for v in VERSIONS}
    return clips, means, rows


def by_visible_lines(rows):
    """Frame-weighted player and line error for frames with few (<= 3) or more visible lines."""
    md = ["| version | player error, <= 3 lines (m) | player error, > 3 lines (m) "
          "| line error, <= 3 lines (px) | line error, > 3 lines (px) |", "|---|---|---|---|---|"]
    counts = {}
    for v in VERSIONS:
        cells = []
        for metric, spec in (("player_err", "{:.2f}"), ("line_px", "{:.1f}")):
            for label in ("few_lines", "many_lines"):
                vals = [(float(r[f"{metric}_{label}"]), int(r[f"frames_{label}"])) for r in rows
                        if r["version"] == v and r[f"{metric}_{label}"] not in ("", "None")]
                n = sum(w for _, w in vals)
                counts[label] = n
                cells.append(spec.format(sum(x * w for x, w in vals) / n) if n else "-")
        md.append(f"| {LABELS[v].replace(chr(10), ' ')} | " + " | ".join(cells) + " |")
    md.append(f"\nFrames: {counts['few_lines']} with <= 3 visible lines, {counts['many_lines']} with more.")
    return md


def calibrator_rates(rows):
    pf = [r for r in rows if r["version"] == "per_frame"]
    return (f"Per-frame calibrator: succeeded on {np.mean([float(r['calib_success']) for r in pf]):.1%} of frames, "
            f"confident on {np.mean([float(r['calib_confident']) for r in pf]):.1%} (mean over clips).")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=Path("results_compare"))
    parser.add_argument("--sets", nargs="+", default=["dev", "heldout"])
    parser.add_argument("--exclude", nargs="*", default=[], help="clips to leave out of the averages")
    args = parser.parse_args()

    md = []
    for name in args.sets:
        clips, means, rows = load(args.results / name / "summary.csv", args.exclude)
        md.append(f"### {name} ({len(clips)} clips: {', '.join(clips)})\n")
        md.append("| version | " + " | ".join(h for _, h, _ in METRICS) + " |")
        md.append("|---|" + "---|" * len(METRICS))
        for v in VERSIONS:
            md.append(f"| {LABELS[v].replace(chr(10), ' ')} | "
                      + " | ".join(spec.format(means[v][k]) for k, _, spec in METRICS) + " |")
        md.append("")
        md.append(calibrator_rates(rows) + "\n")
        md.append(f"#### {name}: by number of visible field lines\n")
        md.extend(by_visible_lines(rows))
        md.append("")

        # robust metrics only: a few frames where a homography blows up dominate the mean and jitter
        shown = [m for m in METRICS if m[0] in ("player_err_median", "line_px", "frac_under_2m")]
        fig, axes = plt.subplots(1, len(shown), figsize=(4.2 * len(shown), 3.6))
        for ax, (key, title, spec) in zip(axes, shown):
            values = [means[v][key] for v in VERSIONS]
            bars = ax.bar(range(len(VERSIONS)), values, color=[COLORS[v] for v in VERSIONS],
                          width=0.62, edgecolor="white", linewidth=2)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), spec.format(value),
                        ha="center", va="bottom", fontsize=9, color="#222222")
            ax.set_xticks(range(len(VERSIONS)), [LABELS[v] for v in VERSIONS], fontsize=8)
            ax.set_title(title, fontsize=11, color="#222222")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", colors="#777777", labelsize=8)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_ylim(0, max(values) * 1.15)
            if key == "frac_under_2m":
                ax.set_title(title + " (higher is better)", fontsize=11, color="#222222")
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        fig.suptitle(f"Average over {len(clips)} {name} clips", fontsize=12, color="#222222")
        fig.tight_layout()
        fig.savefig(args.results / f"bars_{name}.png", dpi=160, facecolor="white")
        plt.close(fig)

    table = "\n".join(md)
    (args.results / "tables.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
