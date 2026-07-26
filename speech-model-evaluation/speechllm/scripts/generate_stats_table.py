#!/usr/bin/env python3
"""Generate a Markdown table of agg_wer, exact_match_rate and agg_ne_cer.

Reads every stat JSON in this folder (data/stats), its only_en/ subfolder and
its phoneme_retrieval/ subfolder, pulling the three metrics from each file's
`overall.statistics` block. Files from only_en/ get their name suffixed with
`_en` in the table, files from phoneme_retrieval/ with `_phoneme`.
"""

import argparse
import json
import re
from pathlib import Path

STATS_DIR = Path("/home/vscode/speech-data-gen/data/stats/test_split_monolingual_bug_vox3")
ONLY_EN_DIR = STATS_DIR / "only_en"
PHONEME_RETRIEVAL_DIR = STATS_DIR / "phoneme_retrieval"
OUTPUT = STATS_DIR / "stats_table_test_mono_bug.md"

# Folder holding retrieval accuracy results, one JSON per bias-list number.
RETRIEVAL_DIR = Path(
    "/home/vscode/speech-data-gen/evaluation_bias_experiment_test_split_mono_bug"
)

# Adds the at-least-one-entity-per-audio column (only present in results JSON
# written with calculate_retrieval_accuracy.py's msner=True). Other eval sets
# are single-entity by construction, so entity-level accuracy already IS
# audio-level there and the extra column would be redundant.
MSNER = True
RETRIEVAL_PREFIX = "retrieval_accuracy_results_overlap_"

# Files to ignore even though they parse as JSON.
EXCLUDE = {"retrieval_analysis.json"}

# metric label -> key inside overall.statistics
METRICS = {
    "agg_wer": "agg_wer",
    "exact_match_rate": "ne_exact_match_rate",
    "agg_ne_cer": "ne_agg_char_er",
}

# Bias-list token, e.g. the "10k" in "bias_10k" or "bias_10k_en", or the
# unpadded core list in "bias_base". The "bias_" prefix is required so that
# non-bias stat files (e.g. "baseline.json") never match.
BIAS_NUM_RE = re.compile(r"bias_(\d+k|base)")


def bias_token(name):
    """Extract the bias-list token ("10k", "base", ...) from a stat filename."""
    match = BIAS_NUM_RE.search(name)
    return match.group(1) if match else None


def build_retrieval_map():
    """Map bias-list number (e.g. "10k") -> (accuracy_percentage, audio_level_accuracy_percentage)."""
    mapping = {}
    if not RETRIEVAL_DIR.is_dir():
        return mapping
    for path in RETRIEVAL_DIR.glob(f"{RETRIEVAL_PREFIX}*.json"):
        num = path.stem[len(RETRIEVAL_PREFIX):]
        try:
            with open(path) as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        mapping[num] = (
            data.get("accuracy_percentage"),
            data.get("audio_level_accuracy_percentage"),
        )
    return mapping


RETRIEVAL = build_retrieval_map()


def retrieval_accuracy(name):
    """Look up entity-level retrieval accuracy for a stat file by its bias token, or None."""
    token = bias_token(name)
    if not token:
        return None
    entry = RETRIEVAL.get(token)
    return entry[0] if entry else None


def retrieval_accuracy_audio_level(name):
    """Look up at-least-one-per-audio retrieval accuracy, or None."""
    token = bias_token(name)
    if not token:
        return None
    entry = RETRIEVAL.get(token)
    return entry[1] if entry else None


def load_row(path: Path, name: str):
    """Return (name, {metric: value}) if the file has overall.statistics, else None."""
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    stats = data.get("overall", {}).get("statistics")
    if not isinstance(stats, dict):
        return None
    metrics = {label: stats.get(key) for label, key in METRICS.items()}
    metrics["retrieval_accuracy"] = retrieval_accuracy(name)
    if MSNER:
        metrics["retrieval_accuracy_audio_level"] = retrieval_accuracy_audio_level(name)
    return name, metrics


def collect_rows():
    rows = []
    # Top-level stats folder (files only, no recursion here).
    for path in sorted(STATS_DIR.iterdir()):
        if not path.is_file() or path.name in EXCLUDE or path.name == OUTPUT.name:
            continue
        row = load_row(path, path.name)
        if row:
            rows.append(row)
    # only_en subfolder, names suffixed with _en.
    if ONLY_EN_DIR.is_dir():
        for path in sorted(ONLY_EN_DIR.iterdir()):
            if not path.is_file() or path.name in EXCLUDE:
                continue
            row = load_row(path, f"{path.name}_en")
            if row:
                rows.append(row)
    # phoneme_retrieval subfolder, names suffixed with _phoneme.
    if PHONEME_RETRIEVAL_DIR.is_dir():
        for path in sorted(PHONEME_RETRIEVAL_DIR.iterdir()):
            if not path.is_file() or path.name in EXCLUDE:
                continue
            row = load_row(path, f"{path.name}_phoneme")
            if row:
                rows.append(row)
    return rows


def sort_key(row):
    """Order rows by bias size ascending; base first within each group.

    Groups are kept together in this order: top-level experiments, then the
    phoneme_retrieval replay (_phoneme), then only_en (_en). Non-bias files
    sort after the sized lists within their group.
    """
    name = row[0]
    is_en = name.endswith("_en")
    is_phoneme = name.endswith("_phoneme")
    group = 2 if is_en else (1 if is_phoneme else 0)
    token = bias_token(name)
    if token == "base":
        bias_value = 0  # unpadded core list, sorts before every sized list
    elif token:
        bias_value = int(token[:-1]) * 1000
    else:
        bias_value = float("inf")
    return (group, bias_value, name)


def fmt(value, empty="N/A", decimals=4):
    if value is None:
        return empty
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def build_table(rows):
    headers = ["file", *METRICS.keys(), "retrieval_accuracy"]
    if MSNER:
        headers.append("retrieval_accuracy_audio_level")
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for name, metrics in rows:
        cells = [name] + [fmt(metrics[label]) for label in METRICS]
        # Retrieval accuracy: blank cell when there's no matching JSON.
        cells.append(fmt(metrics["retrieval_accuracy"], empty="", decimals=2))
        if MSNER:
            cells.append(fmt(metrics["retrieval_accuracy_audio_level"], empty="", decimals=2))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    global STATS_DIR, ONLY_EN_DIR, PHONEME_RETRIEVAL_DIR, OUTPUT, RETRIEVAL_DIR, RETRIEVAL
    ap = argparse.ArgumentParser(description="Markdown stats table from per-folder stat JSONs")
    ap.add_argument("--stats-dir", default=str(STATS_DIR))
    ap.add_argument("--retrieval-dir", default=str(RETRIEVAL_DIR),
                    help="Folder with retrieval_accuracy_results_overlap_*.json")
    ap.add_argument("--output", default=None, help="default: <stats-dir>/stats_table.md")
    args = ap.parse_args()

    STATS_DIR = Path(args.stats_dir)
    ONLY_EN_DIR = STATS_DIR / "only_en"
    PHONEME_RETRIEVAL_DIR = STATS_DIR / "phoneme_retrieval"
    RETRIEVAL_DIR = Path(args.retrieval_dir)
    OUTPUT = Path(args.output) if args.output else STATS_DIR / "stats_table.md"
    RETRIEVAL = build_retrieval_map()

    rows = sorted(collect_rows(), key=sort_key)
    table = build_table(rows)
    OUTPUT.write_text(table)
    print(table)
    print(f"Wrote {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
