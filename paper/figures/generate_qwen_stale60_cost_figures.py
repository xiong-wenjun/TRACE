#!/usr/bin/env python3
"""Generate STALE Type II 60-episode Qwen3.5-122B-A10B accuracy/cost figures.

Values match Table 6 and Table 7 of the paper (all 60 planned episodes retained
in the denominator, including the single CUPMem episode that exceeded the
serving context window and is scored as failure on all three probes).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter


METHODS = [
    {
        "name": "Static",
        "group": "Basic policy",
        "overall": 33.33,
        "sr": 28.33,
        "pr": 26.67,
        "ipa": 45.00,
        "strict": 13.33,
        "tokens": 218_227,
        "n": 60,
    },
    {
        "name": "MemStrata",
        "group": "Governance baseline",
        "overall": 31.11,
        "sr": 21.67,
        "pr": 36.67,
        "ipa": 35.00,
        "strict": 13.33,
        "tokens": 216_169,
        "n": 60,
    },
    {
        "name": "MemTX",
        "group": "Governance baseline",
        "overall": 30.00,
        "sr": 21.67,
        "pr": 35.00,
        "ipa": 33.33,
        "strict": 13.33,
        "tokens": 216_006,
        "n": 60,
    },
    {
        "name": "CUPMem",
        "group": "Write-time consolidation",
        "overall": 80.56,
        "sr": 81.67,
        "pr": 85.00,
        "ipa": 75.00,
        "strict": 63.33,
        "tokens": 1_994_815,
        "n": 60,
    },
    {
        "name": "TRACE",
        "group": "TRACE (Ours)",
        "overall": 58.89,
        "sr": 61.67,
        "pr": 55.00,
        "ipa": 60.00,
        "strict": 40.00,
        "tokens": 499_659,
        "n": 60,
    },
]

COLORS = {
    "Basic policy": "#969696",
    "Governance baseline": "#4C78A8",
    "TRACE (Ours)": "#F28E2B",
    "Write-time consolidation": "#2CA02C",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 14,
            "axes.labelsize": 11.5,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def bubble_size(overall: float) -> float:
    return 180.0 + 13.5 * overall


def token_tick(value: float, _: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    return f"{value / 1_000:g}K"


def pareto_frontier(rows: list[dict[str, float]]) -> list[dict[str, float]]:
    frontier = []
    best_y = -float("inf")
    for row in sorted(rows, key=lambda item: (item["tokens"], -item["strict"])):
        if row["strict"] > best_y:
            frontier.append(row)
            best_y = row["strict"]
    return frontier


def draw_pareto(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.3))
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([200_000, 500_000, 1_000_000, 2_000_000]))
    ax.xaxis.set_major_formatter(FuncFormatter(token_tick))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color="#D9D9D9", linewidth=0.8, alpha=0.75)
    ax.grid(True, which="minor", axis="x", color="#ECECEC", linewidth=0.5, alpha=0.65)
    ax.set_axisbelow(True)

    frontier = pareto_frontier(METHODS)
    ax.plot(
        [row["tokens"] for row in frontier],
        [row["strict"] for row in frontier],
        linestyle=(0, (4, 3)),
        color="#444444",
        linewidth=1.4,
        zorder=1,
        label="Pareto frontier",
    )

    for row in METHODS:
        ax.scatter(
            row["tokens"],
            row["strict"],
            s=bubble_size(row["overall"]),
            color=COLORS[row["group"]],
            edgecolor="white",
            linewidth=1.3,
            alpha=0.92,
            zorder=3,
        )

    offsets = {
        "Static": (68, 28),
        "MemStrata": (75, -18),
        "MemTX": (-45, 28),
        "TRACE": (12, 14),
        "CUPMem": (-72, 14),
    }
    for row in METHODS:
        label = row["name"]
        weight = "bold" if row["name"] in {"TRACE", "CUPMem"} else "normal"
        ax.annotate(
            label,
            (row["tokens"], row["strict"]),
            xytext=offsets[row["name"]],
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=9.3,
            fontweight=weight,
            color="#202020",
            arrowprops={"arrowstyle": "-", "color": "#A0A0A0", "lw": 0.65},
            zorder=4,
        )

    ax.set_xlim(175_000, 2_600_000)
    ax.set_ylim(-6, 75)
    ax.set_xlabel("LLM tokens per episode (log scale)")
    ax.set_ylabel("Strict success, all three probes (%)")

    group_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=COLORS[group],
            markeredgecolor="white",
            markersize=8,
            label=group,
        )
        for group in [
            "Basic policy",
            "Governance baseline",
            "TRACE (Ours)",
            "Write-time consolidation",
        ]
    ]
    frontier_handle = Line2D(
        [0], [0], color="#444444", linestyle=(0, (4, 3)), linewidth=1.4, label="Pareto frontier"
    )
    first_legend = ax.legend(
        handles=group_handles + [frontier_handle],
        loc="upper left",
        frameon=True,
        framealpha=0.96,
        edgecolor="#D0D0D0",
    )
    ax.add_artist(first_legend)

    size_handles = [
        ax.scatter([], [], s=bubble_size(value), color="#B8B8B8", edgecolor="white", label=f"{value}%")
        for value in [20, 50, 80]
    ]
    ax.legend(
        handles=size_handles,
        title="Overall (bubble size)",
        loc="lower right",
        frameon=True,
        framealpha=0.96,
        edgecolor="#D0D0D0",
        labelspacing=1.2,
    )

    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.99))
    fig.savefig(output_dir / "qwen_stale60_tokens_strict_pareto.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "qwen_stale60_tokens_strict_pareto.png", dpi=320, bbox_inches="tight")
    plt.close(fig)


def write_data(output_dir: Path) -> None:
    min_tokens = min(row["tokens"] for row in METHODS)
    fieldnames = [
        "method",
        "group",
        "episodes",
        "overall_pct",
        "sr_pct",
        "pr_pct",
        "ipa_pct",
        "strict_pct",
        "tokens_per_episode",
        "token_efficiency",
    ]
    data_path = output_dir / "qwen_stale60_cost_figure_data.csv"
    with data_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in METHODS:
            writer.writerow(
                {
                    "method": row["name"],
                    "group": row["group"],
                    "episodes": row["n"],
                    "overall_pct": row["overall"],
                    "sr_pct": row["sr"],
                    "pr_pct": row["pr"],
                    "ipa_pct": row["ipa"],
                    "strict_pct": row["strict"],
                    "tokens_per_episode": row["tokens"],
                    "token_efficiency": round(min_tokens / row["tokens"], 4),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    write_data(args.output_dir)
    draw_pareto(args.output_dir)


if __name__ == "__main__":
    main()
