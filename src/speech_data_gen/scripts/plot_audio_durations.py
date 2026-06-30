#!/usr/bin/env python3
"""Plot distribution of audio durations from JSONL files in a folder."""

import argparse
import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def get_duration(audio_path: str) -> float | None:
    """Return duration in seconds, or None if file missing/unreadable."""
    if not audio_path:
        return None
    p = Path(audio_path)
    if not p.exists():
        return None
    try:
        info = sf.info(str(p))
        return info.duration
    except Exception:
        return None


def collect_stats(folder: Path) -> dict:
    jsonl_files = sorted(folder.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl files found in {folder}")

    stats = {
        "full_text": {"durations": [], "empty": 0, "missing_file": 0},
        "named_entity": {"durations": [], "empty": 0, "missing_file": 0},
        "total_entries": 0,
    }

    for jf in jsonl_files:
        with open(jf) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                stats["total_entries"] += 1

                for key, stat_key in [
                    ("full_text_audio_path", "full_text"),
                    ("named_entity_audio_path", "named_entity"),
                ]:
                    raw = entry.get(key, "")
                    if not raw:
                        stats[stat_key]["empty"] += 1
                        continue
                    dur = get_duration(raw)
                    if dur is None:
                        stats[stat_key]["missing_file"] += 1
                    else:
                        stats[stat_key]["durations"].append(dur)

    return stats


def plot(stats: dict, output_path: Path | None) -> None:
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        f"Audio Duration Distribution  (total entries: {stats['total_entries']})",
        fontsize=14,
        fontweight="bold",
    )

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    field_info = [
        ("full_text", "full_text_audio_path", "steelblue"),
        ("named_entity", "named_entity_audio_path", "coral"),
    ]

    for col, (stat_key, label, color) in enumerate(field_info):
        durations = stats[stat_key]["durations"]
        empty = stats[stat_key]["empty"]
        missing = stats[stat_key]["missing_file"]
        n = len(durations)

        # Bar chart with count labels
        ax_hist = fig.add_subplot(gs[0, col])
        if durations:
            counts, bin_edges = np.histogram(durations, bins=20)
            x_pos = np.arange(len(counts))
            bars = ax_hist.bar(
                x_pos, counts, width=0.75, color=color, edgecolor="white", alpha=0.85
            )
            for bar, count in zip(bars, counts):
                if count > 0:
                    ax_hist.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + ax_hist.get_ylim()[1] * 0.02,
                        str(count),
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        rotation=90,
                    )
            # x-axis tick labels show interval ranges
            interval_labels = [
                f"{bin_edges[i]:.1f}–{bin_edges[i + 1]:.1f}s"
                for i in range(len(counts))
            ]
            ax_hist.set_xticks(x_pos)
            ax_hist.set_xticklabels(
                interval_labels, rotation=45, ha="right", fontsize=6.5
            )
            # pad top so rotated labels don't get clipped
            ax_hist.set_ylim(0, ax_hist.get_ylim()[1] * 1.3)
        ax_hist.set_title(label, fontsize=10)
        ax_hist.set_xlabel("Duration interval")
        ax_hist.set_ylabel("Count")

        # Summary table
        ax_tab = fig.add_subplot(gs[1, col])
        ax_tab.axis("off")
        rows = [
            ["Entries with audio", str(n)],
            ["Empty path", str(empty)],
            ["File not found", str(missing)],
        ]
        if durations:
            rows += [
                ["Min", f"{min(durations):.2f}s"],
                ["Max", f"{max(durations):.2f}s"],
                ["Mean", f"{np.mean(durations):.2f}s"],
                ["Median", f"{np.median(durations):.2f}s"],
                ["Std", f"{np.std(durations):.2f}s"],
                ["p95", f"{np.percentile(durations, 95):.2f}s"],
            ]
        table = ax_tab.table(
            cellText=rows,
            colLabels=["Metric", "Value"],
            cellLoc="center",
            loc="center",
            bbox=[0.1, 0.0, 0.8, 1.0],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (r, c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#dddddd")
            cell.set_edgecolor("#cccccc")

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {output_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Plot audio duration distributions from JSONL files."
    )
    parser.add_argument("folder", type=Path, help="Folder containing .jsonl files")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Save plot to file (e.g. plot.png) instead of showing",
    )
    args = parser.parse_args()

    print(f"Scanning {args.folder} ...")
    stats = collect_stats(args.folder)

    print(f"\nTotal entries: {stats['total_entries']}")
    for key, label in [
        ("full_text", "full_text_audio_path"),
        ("named_entity", "named_entity_audio_path"),
    ]:
        s = stats[key]
        print(f"\n{label}:")
        print(f"  With audio:     {len(s['durations'])}")
        print(f"  Empty path:     {s['empty']}")
        print(f"  File not found: {s['missing_file']}")
        if s["durations"]:
            d = s["durations"]
            print(
                f"  Duration — min={min(d):.2f}s  max={max(d):.2f}s  "
                f"mean={np.mean(d):.2f}s  median={np.median(d):.2f}s  "
                f"p95={np.percentile(d, 95):.2f}s"
            )

    plot(stats, args.output)


if __name__ == "__main__":
    main()
