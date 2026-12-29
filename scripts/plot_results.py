"""Rebuild the README chart from the published RVS results, without inference."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen2.5-VL-7B"
BUDGET = 24_000
INK = "#17263B"
MUTED = "#51627A"
SERIES = [
    ("swa", "Sliding window attention (SWA)", "#233E67"),
    ("protokv", "ProtoKV", "#009985"),
]


def main():
    with (ROOT / "results/accuracy.csv").open(encoding="utf-8") as stream:
        data = [
            row
            for row in csv.DictReader(stream)
            if row["model"] == MODEL and int(row["budget_tokens"]) == BUDGET
        ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.35), sharey=True)
    fig.subplots_adjust(left=0.064, right=0.98, top=0.646, bottom=0.122, wspace=0.14)
    fig.text(
        0.028, 0.90, "Accuracy by question delay", fontsize=18, weight="bold", color=INK
    )
    fig.text(
        0.029,
        0.826,
        f"{MODEL}  ·  Visual memory budget of {BUDGET:,} tokens",
        fontsize=11.5,
        color=MUTED,
    )
    fig.legend(
        handles=[Patch(color=color, label=label) for _, label, color in SERIES],
        loc="center right",
        bbox_to_anchor=(0.982, 0.89),
        ncol=2,
        frameon=False,
        labelcolor=INK,
        fontsize=12,
        handlelength=1,
        handletextpad=0.5,
        columnspacing=1.5,
    )
    fig.add_artist(plt.Line2D([0.028, 0.972], [0.774, 0.774], color="#D4DCE5", lw=1))

    for ax, (task, videos) in zip(axes, [("RVS-Ego", 6), ("RVS-Movie", 8)]):
        rows = sorted(
            (row for row in data if row["benchmark"] == task),
            key=lambda row: int(row["delay_minutes"]),
        )
        delays = [int(row["delay_minutes"]) for row in rows]
        (questions,) = {row["questions"] for row in rows}
        ax.set_title(task, loc="left", pad=12, fontsize=15, weight="bold", color=INK)
        ax.set_title(
            f"{questions} questions across {videos} videos",
            loc="right",
            pad=13,
            fontsize=11.5,
            color=MUTED,
        )

        ax.set_ylim(0, 70)
        ax.set_yticks(range(0, 61, 20), [f"{tick}%" for tick in range(0, 61, 20)])
        ax.set_xticks(range(len(rows)), [f"{delay} min" for delay in delays])
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE5EC", lw=0.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, labelsize=11, pad=8)

        # Keep the method order fixed at every delay, even when the scores cross.
        for offset, (key, _, color) in zip((-0.20, 0.20), SERIES):
            values = [float(row[f"accuracy_{key}_pct"]) for row in rows]
            bars = ax.bar(
                [i + offset for i in range(len(rows))], values, width=0.32, color=color
            )
            ax.bar_label(
                bars, fmt="%.1f", padding=4, fontsize=11, color=INK, weight="bold"
            )

    fig.savefig(ROOT / "results/delay.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
