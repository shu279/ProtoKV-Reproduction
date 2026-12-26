"""Plot the previously measured RVS accuracies. No inference or network access."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK = "#152F44"
MUTED = "#496072"
SERIES = [
    ("swa", "Sliding window", "#14726A", "o"),
    ("protokv", "ProtoKV", "#B43B25", "s"),
]


def main():
    with (ROOT / "results/accuracy.csv").open(encoding="utf-8") as stream:
        data = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), sharey=True)
    fig.subplots_adjust(left=0.076, right=0.977, top=0.71, bottom=0.182, wspace=0.15)
    fig.text(
        0.027,
        0.904,
        "Accuracy as the question is delayed",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.028,
        0.838,
        "Qwen2.5-VL-7B    /    24,000 visual tokens    /    Independent reproduction",
        fontsize=10,
        color=MUTED,
    )
    for ax, (task, videos) in zip(axes, [("RVS-Ego", 6), ("RVS-Movie", 8)]):
        rows = [
            r for r in data if r["benchmark"] == task and r["model"] == "Qwen2.5-VL-7B"
        ]
        delays = [int(r["delay_minutes"]) for r in rows]
        ax.set_title(task, loc="left", pad=11, fontsize=13, color=INK, weight="bold")
        ax.set_title(
            f"{rows[0]['questions']} questions across {videos} videos",
            loc="right",
            pad=12,
            fontsize=9,
            color=MUTED,
        )
        ax.set_yticks(range(0, 71, 10))
        ax.set_ylim(0, 70)
        ax.set_xticks(delays)
        ax.set_xlim(-0.035 * delays[-1], 1.2 * delays[-1])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6EB", linewidth=0.85)
        ax.tick_params(colors=MUTED, length=0, labelsize=9, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Question delay (minutes)", color=MUTED, fontsize=10, labelpad=9)
        for key, label, color, marker in SERIES:
            values = [float(r[f"accuracy_{key}_pct"]) for r in rows]
            ax.plot(
                delays,
                values,
                label=label,
                color=color,
                lw=2.5,
                marker=marker,
                ms=7,
                markeredgecolor="white",
                markeredgewidth=1.2,
            )
            ax.annotate(
                f"{values[-1]:.1f}%",
                (delays[-1], values[-1]),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=color,
                weight="bold",
                size=10,
            )
    axes[0].set_ylabel("Accuracy (%)", color=MUTED, labelpad=9, fontsize=10)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        frameon=False,
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.95),
        labelcolor=INK,
    )
    fig.savefig(ROOT / "results/delay.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
