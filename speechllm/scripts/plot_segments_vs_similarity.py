#!/usr/bin/env python3
"""
Plot the relationship between number of segments and similarity score
for correctly retrieved named entities.

Data sources:
  - evaluation_results/retrieval_accuracy_results_melseg.json
      correct_with_scores: [[sample_id, similarity_score], ...]
  - data_persona/retrieval/eval_vox3_melseg.jsonl
      sample_id -> audio_path
  - evaluation_results/segment_stats.jsonl
      audio_path -> num_segments
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from collections import defaultdict

BASE_DIR = "/home/vscode/speech-data-gen"
RETRIEVAL_RESULTS = os.path.join(BASE_DIR, "data/split/overlap_segmentation_baseline/retrieval_accuracy_results_overlap.json")
EVAL_LOG = os.path.join(BASE_DIR, "data/split/overlap_segmentation_baseline/retrieval/eval_vox3_overlap.jsonl")
SEGMENT_STATS = os.path.join(BASE_DIR, "data/split/overlap_segmentation_baseline/segment_stats_overlap.jsonl")
OUTPUT_PATH = os.path.join(BASE_DIR, "data/split/overlap_segmentation_baseline/segments_vs_similarity_overlap.png")


def load_correct_scores(path: str) -> list[tuple[str, float]]:
    with open(path) as f:
        data = json.load(f)
    return [(entry[0], entry[1]) for entry in data["correct_with_scores"]]


def load_sample_to_audio(path: str) -> dict[str, str]:
    mapping = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                mapping[entry["sample_id"]] = entry["audio_path"]
    return mapping


def load_audio_to_segments(path: str) -> dict[str, int]:
    mapping = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                audio_path = entry["audio_path"]
                # Normalise: strip leading directory components to match eval log
                mapping[audio_path] = entry["num_segments"]
                # Also index by basename in case paths differ
                mapping[os.path.basename(audio_path)] = entry["num_segments"]
    return mapping


def main():
    print("Loading data...")
    correct_scores = load_correct_scores(RETRIEVAL_RESULTS)
    sample_to_audio = load_sample_to_audio(EVAL_LOG)
    audio_to_segments = load_audio_to_segments(SEGMENT_STATS)

    # Join: sample_id -> audio_path -> num_segments
    records = []
    skipped = 0
    for sample_id, sim_score in correct_scores:
        audio_path = sample_to_audio.get(sample_id)
        if audio_path is None:
            skipped += 1
            continue
        num_segments = audio_to_segments.get(audio_path) or audio_to_segments.get(os.path.basename(audio_path))
        if num_segments is None:
            skipped += 1
            continue
        records.append((num_segments, sim_score))

    print(f"Joined {len(records)} records ({skipped} skipped due to missing keys)")

    num_segs = np.array([r[0] for r in records])
    sim_scores = np.array([r[1] for r in records])

    # Group by segment count for box plots
    by_seg: dict[int, list[float]] = defaultdict(list)
    for n, s in records:
        by_seg[n].append(s)

    seg_counts = sorted(by_seg.keys())
    group_sizes = [len(by_seg[k]) for k in seg_counts]
    print(f"Segment counts present: {seg_counts}")
    print(f"Samples per group:      {group_sizes}")

    # ------------------------------------------------------------------ #
    #  Figure: 3 panels
    #    1. Scatter (jittered) + mean trend line
    #    2. Box plots per segment count
    #    3. Mean & median similarity score per segment count
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(
        "Segments vs Similarity Score — Correctly Retrieved Named Entities (melseg)",
        fontsize=14, fontweight="bold"
    )

    # --- Panel 1: Scatter with jitter ---
    ax1 = axes[0]
    jitter = np.random.default_rng(42).uniform(-0.25, 0.25, size=len(num_segs))
    ax1.scatter(
        num_segs + jitter, sim_scores,
        alpha=0.3, s=12, color="steelblue", linewidths=0
    )
    # Overlay mean per segment count
    means = [np.mean(by_seg[k]) for k in seg_counts]
    ax1.plot(seg_counts, means, "r-o", linewidth=2, markersize=5, label="Mean score", zorder=5)
    ax1.set_xlabel("Number of Segments", fontsize=11)
    ax1.set_ylabel("Similarity Score", fontsize=11)
    ax1.set_title("Scatter (jittered) + Mean Trend", fontsize=12)
    ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # --- Panel 2: Box plots ---
    ax2 = axes[1]
    box_data = [by_seg[k] for k in seg_counts]
    bp = ax2.boxplot(
        box_data,
        positions=seg_counts,
        widths=0.6,
        patch_artist=True,
        medianprops=dict(color="red", linewidth=2),
        flierprops=dict(marker="o", markersize=3, alpha=0.4),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("steelblue")
        patch.set_alpha(0.6)
    # Annotate sample count above each box
    for k, size in zip(seg_counts, group_sizes):
        ax2.text(k, ax2.get_ylim()[1] if ax2.get_ylim()[1] < 1 else 1.02,
                 f"n={size}", ha="center", va="bottom", fontsize=7, color="dimgray")
    ax2.set_xlabel("Number of Segments", fontsize=11)
    ax2.set_ylabel("Similarity Score", fontsize=11)
    ax2.set_title("Distribution per Segment Count", fontsize=12)
    ax2.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax2.grid(True, alpha=0.3)

    # --- Panel 3: Mean & Median bar chart ---
    ax3 = axes[2]
    medians = [np.median(by_seg[k]) for k in seg_counts]
    x = np.arange(len(seg_counts))
    width = 0.35
    ax3.bar(x - width / 2, means, width, label="Mean", color="steelblue", alpha=0.8)
    ax3.bar(x + width / 2, medians, width, label="Median", color="darkorange", alpha=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(seg_counts)
    ax3.set_xlabel("Number of Segments", fontsize=11)
    ax3.set_ylabel("Similarity Score", fontsize=11)
    ax3.set_title("Mean & Median Similarity Score", fontsize=12)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis="y")
    # Sample-count labels
    for i, (k, size) in enumerate(zip(seg_counts, group_sizes)):
        ax3.text(i, max(means[i], medians[i]) + 0.01, f"n={size}",
                 ha="center", va="bottom", fontsize=7, color="dimgray")

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved to: {OUTPUT_PATH}")

    # Summary table
    print("\n{:<12} {:>8} {:>10} {:>10} {:>10} {:>10}".format(
        "Segments", "n", "Mean", "Median", "Min", "Max"
    ))
    print("-" * 62)
    for k in seg_counts:
        vals = by_seg[k]
        print("{:<12} {:>8} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}".format(
            k, len(vals), np.mean(vals), np.median(vals), np.min(vals), np.max(vals)
        ))


if __name__ == "__main__":
    main()
