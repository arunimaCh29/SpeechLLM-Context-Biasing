#!/usr/bin/env python3
"""Plot bias-list-size comparison across the three eval sets.

One panel per metric (agg_wer, exact_match_rate, agg_ne_cer,
retrieval_accuracy), bias list size on a log x-axis, one line per eval set.
Dashed horizontal lines mark each set's no-bias baseline; the contrastive
run (3k list) is a single star marker. The vox3 en-only series shares its
retrieval numbers with the multilingual one, so it is omitted from that panel.
"""

import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT = Path(__file__).with_name("bias_comparison.png")

SIZES = [5, 10, 30, 50, 80, 100, 150, 200, 300, 400, 500, 600]

METRICS = {
    "agg_wer": ("Aggregate WER", "lower is better"),
    "exact_match_rate": ("NE exact match rate", "higher is better"),
    "agg_ne_cer": ("Aggregate NE CER", "lower is better"),
    "retrieval_accuracy": ("Retrieval accuracy (%)", "higher is better"),
}

SERIES = [
    {
        "label": "contrastive method",
        "color": "#2a78d6",
        "sizes": SIZES,
        "base": {"agg_wer": 0.1063, "exact_match_rate": 0.4214, "agg_ne_cer": 0.1186, "retrieval_accuracy": 94.15},
        "agg_wer": [0.0834, 0.0768, 0.0741, 0.0733, 0.0733, 0.0737,
                    0.0737, 0.0739, 0.0743, 0.0743, 0.0781, 0.0800],
        "exact_match_rate": [0.6375, 0.6242, 0.6103, 0.6053, 0.5962, 0.5940,
                             0.5907, 0.5867, 0.5770, 0.5702, 0.5677, 0.5637],
        "agg_ne_cer": [0.0591, 0.0617, 0.0662, 0.0674, 0.0693, 0.0695,
                       0.0714, 0.0729, 0.0749, 0.0762, 0.0774, 0.0778],
        "retrieval_accuracy": [91.40, 89.78, 86.65, 85.15, 83.24, 82.24,
                               80.00, 78.66, 76.48, 74.32, 71.43, 70.32],
    },
    {
        "label": "msner",
        "color": "#1baf7a",
        "sizes": SIZES,
        "base": {"agg_wer": 0.1265, "exact_match_rate": 0.7431, "agg_ne_cer": 0.0854},
        "agg_wer": [0.1141, 0.1187, 0.1195, 0.1200, 0.1205, 0.1161,
                    0.1162, 0.1177, 0.1214, 0.1181, 0.1170, 0.1176],
        "exact_match_rate": [0.7657, 0.7673, 0.7671, 0.7637, 0.7619, 0.7605,
                             0.7586, 0.7595, 0.7548, 0.7556, 0.7556, 0.7493],
        "agg_ne_cer": [0.0773, 0.0777, 0.0806, 0.0793, 0.0794, 0.0793,
                       0.0799, 0.0792, 0.0812, 0.0813, 0.0809, 0.0819],
        "retrieval_accuracy": [38.21, 35.01, 31.41, 30.20, 28.68, 27.61,
                               26.09, 24.56, 23.27, 22.62, 21.37, 20.31],
    },
    {
        "label": "omnivoice",
        "color": "#eda100",
        "sizes": SIZES,
        "base": {"agg_wer": 0.1372, "exact_match_rate": 0.4544, "agg_ne_cer": 0.1185},
        "agg_wer": [0.1130, 0.1056, 0.0997, 0.1020, 0.1016, 0.1008,
                    0.0995, 0.1012, 0.1007, 0.1011, 0.1070, 0.1084],
        "exact_match_rate": [0.6403, 0.6325, 0.6184, 0.6163, 0.6092, 0.6068,
                             0.5996, 0.5949, 0.5853, 0.5782, 0.5750, 0.5718],
        "agg_ne_cer": [0.0661, 0.0686, 0.0725, 0.0739, 0.0754, 0.0755,
                       0.0775, 0.0796, 0.0810, 0.0822, 0.0844, 0.0847],
        "retrieval_accuracy": [88.11, 86.23, 82.57, 80.96, 79.04, 78.01,
                               75.68, 74.17, 71.65, 69.59, 66.45, 65.43],
    },
    {
        "label": "vox3 test (en only)",
        "color": "#008300",
        "sizes": [5, 10, 30, 50],
        "base": {},
        "agg_wer": [0.0902, 0.0893, 0.0906, 0.0909],
        "exact_match_rate": [0.6365, 0.6318, 0.6213, 0.6154],
        "agg_ne_cer": [0.0582, 0.0598, 0.0632, 0.0656],
    },
]

# Contrastive run on vox3 test with a 3k list: single point, not a curve.
CONTRASTIVE = {
    "size": 3,
    "agg_wer": 0.0886,
    "exact_match_rate": 0.6410,
    "agg_ne_cer": 0.0568,
}

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
XTICKS = [3, 5, 10, 30, 50, 100, 200, 400, 600]


def style_axis(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xscale("log")
    ax.set_xticks(XTICKS, [f"{n}k" for n in XTICKS], minor=False)
    ax.set_xticks([], minor=True)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), facecolor=SURFACE)
    for ax, (metric, (title, direction)) in zip(axes.flat, METRICS.items()):
        style_axis(ax)
        ax.set_title(f"{title}  ({direction})", color=INK, fontsize=11, loc="left")
        for series in SERIES:
            if metric not in series:
                continue
            ax.plot(series["sizes"], series[metric], color=series["color"],
                    linewidth=2, marker="o", markersize=4.5, label=series["label"])
            base = series["base"].get(metric)
            if base is not None:
                ax.axhline(base, color=series["color"], linewidth=1.4,
                           linestyle=(0, (4, 3)), alpha=0.6)
        if metric in CONTRASTIVE:
            ax.plot(CONTRASTIVE["size"], CONTRASTIVE[metric], color=SERIES[0]["color"],
                    marker="*", markersize=11, linestyle="none",
                    label="vox3 contrastive (3k)")
        ax.set_xlabel("bias list size", color=INK_2, fontsize=9)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=1.4, linestyle=(0, (4, 3))))
    labels.append("no-bias baseline")
    fig.legend(handles, labels, loc="upper center", ncols=6, frameon=False,
               bbox_to_anchor=(0.5, 0.965), fontsize=9, labelcolor=INK_2)
    fig.suptitle("Biasing-list size vs. eval metrics", color=INK, fontsize=14,
                 x=0.06, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUTPUT, dpi=160)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
