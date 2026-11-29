"""Average compare.py results over clips: a markdown table per clip set and a bar chart for slides.

Usage:
    python make_tables.py --sets dev heldout
"""
import argparse
import csv
from pathlib import Path

import matplotlib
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
           ("jitter", "jitter (m/frame)", "{:.3f}")]


def load(path, exclude):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["clip"] not in exclude]
    clips = sorted({r["clip"] for r in rows})
    means = {v: {k: float(np.mean([float(r[k]) for r in rows if r["version"] == v])) for k, _, _ in METRICS}
             for v in VERSIONS}
    return clips, means


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=Path("results_compare"))
    parser.add_argument("--sets", nargs="+", default=["dev", "heldout"])
    parser.add_argument("--exclude", nargs="*", default=[], help="clips to leave out of the averages")
    args = parser.parse_args()

    md = []
    for name in args.sets:
        clips, means = load(args.results / name / "summary.csv", args.exclude)
        md.append(f"### {name} ({len(clips)} clips: {', '.join(clips)})\n")
        md.append("| version | " + " | ".join(h for _, h, _ in METRICS) + " |")
        md.append("|---|" + "---|" * len(METRICS))
        for v in VERSIONS:
            md.append(f"| {LABELS[v].replace(chr(10), ' ')} | "
                      + " | ".join(spec.format(means[v][k]) for k, _, spec in METRICS) + " |")
        md.append("")

        shown = [m for m in METRICS if m[0] != "player_err_median"]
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
        fig.suptitle(f"Mean over {len(clips)} {name} clips (lower is better)", fontsize=12, color="#222222")
        fig.tight_layout()
        fig.savefig(args.results / f"bars_{name}.png", dpi=160, facecolor="white")
        plt.close(fig)

    table = "\n".join(md)
    (args.results / "tables.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
