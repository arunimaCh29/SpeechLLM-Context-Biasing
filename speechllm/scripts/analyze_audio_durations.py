#!/usr/bin/env python3
"""Compare audio duration distributions of the vox3 test split and the MSNER split.

Reads ``full_text_audio_path`` from each split's JSONL files, takes durations from
the WAV headers (soundfile, no decode), prints a per-file and per-split stats table
(including the share of clips over the ~82s SONAR speech cap) and writes a
histogram comparison PNG next to this script.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = Path("/home/vscode/speech-data-gen")
SPLITS = {
    "vox3 test": sorted((ROOT / "data/split/test").glob("*.jsonl")),
    "msner": sorted((ROOT / "data/msner").glob("*_dataset_msner.jsonl")),
}
SONAR_CAP_S = 82.0
OUTPUT = Path(__file__).with_name("audio_durations.png")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
COLORS = {"vox3 test": "#2a78d6", "msner": "#1baf7a"}


def file_durations(jsonl_path: Path) -> tuple:
    """Return (durations array in seconds, count of missing/empty audio paths)."""
    durations, missing = [], 0
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            audio = json.loads(line).get("full_text_audio_path") or ""
            path = ROOT / audio
            if not audio or not path.exists():
                missing += 1
                continue
            durations.append(sf.info(path).duration)
    return np.array(durations), missing


def stats_cells(name: str, durs: np.ndarray, missing: int) -> list:
    if len(durs) == 0:
        return [name, "0", str(missing)] + ["-"] * 7
    return [
        name,
        str(len(durs)),
        str(missing),
        f"{durs.mean():.1f}",
        f"{np.median(durs):.1f}",
        f"{np.percentile(durs, 90):.1f}",
        f"{np.percentile(durs, 95):.1f}",
        f"{durs.min():.1f}",
        f"{durs.max():.1f}",
        f"{(durs > SONAR_CAP_S).mean() * 100:.1f}",
    ]


def plot_histograms(split_durs: dict):
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)

    upper = max(d.max() for d in split_durs.values() if len(d))
    bins = np.linspace(0, upper, 60)
    for name, durs in split_durs.items():
        if not len(durs):
            continue
        ax.hist(durs, bins=bins, density=True, histtype="stepfilled", alpha=0.35,
                color=COLORS[name], edgecolor=COLORS[name], linewidth=2, label=name)
    ax.axvline(SONAR_CAP_S, color=MUTED, linewidth=1.4, linestyle=(0, (4, 3)),
               label=f"SONAR cap ({SONAR_CAP_S:.0f}s)")

    ax.set_xlabel("audio duration (s)", color=INK_2, fontsize=10)
    ax.set_ylabel("density", color=INK_2, fontsize=10)
    ax.set_title("Audio duration distribution: vox3 test vs MSNER", color=INK,
                 fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=160)
    print(f"\nWrote {OUTPUT}")


def main():
    headers = ["split / file", "n", "missing", "mean", "median", "p90", "p95",
               "min", "max", f">{SONAR_CAP_S:.0f}s %"]
    rows = []
    split_durs = {}
    for split, files in SPLITS.items():
        per_split = []
        for path in files:
            durs, missing = file_durations(path)
            per_split.append((durs, missing))
            rows.append(stats_cells(f"{split} / {path.name}", durs, missing))
        all_durs = np.concatenate([d for d, _ in per_split]) if per_split else np.array([])
        split_durs[split] = all_durs
        rows.append(stats_cells(f"{split} (all)", all_durs, sum(m for _, m in per_split)))

    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for cells in rows:
        print("| " + " | ".join(cells) + " |")

    plot_histograms(split_durs)


if __name__ == "__main__":
    main()
