#!/usr/bin/env python3
"""Generate a Markdown table of agg_wer, exact_match_rate and agg_ne_cer.

Reads every stat JSON in this folder (data/stats) and its only_en/ subfolder,
pulling the three metrics from each file's `overall.statistics` block. Files
from only_en/ get their name suffixed with `_en` in the table.
"""

import json
import re
from pathlib import Path

STATS_DIR = Path("/home/vscode/speech-data-gen/data/stats/omnivoice")
ONLY_EN_DIR = STATS_DIR / "only_en"
OUTPUT = STATS_DIR / "stats_table_omnivoice.md"

# Folder holding retrieval accuracy results, one JSON per bias-list number.
RETRIEVAL_DIR = Path(
    "/home/vscode/speech-data-gen/evaluation_bias_experiment_multilingual_full_omnivoice"
)
RETRIEVAL_PREFIX = "retrieval_accuracy_results_overlap_"

# Files to ignore even though they parse as JSON.
EXCLUDE = {"retrieval_analysis.json"}

# metric label -> key inside overall.statistics
METRICS = {
    "agg_wer": "agg_wer",
    "exact_match_rate": "ne_exact_match_rate",
    "agg_ne_cer": "ne_agg_char_er",
}

# Bias-list number token, e.g. the "10k" in "bias_10k" or "bias_10k_en".
BIAS_NUM_RE = re.compile(r"(\d+k)")


def build_retrieval_map():
    """Map bias-list number (e.g. "10k") -> accuracy_percentage."""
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
        mapping[num] = data.get("accuracy_percentage")
    return mapping


RETRIEVAL = build_retrieval_map()


def retrieval_accuracy(name):
    """Look up retrieval accuracy for a stat file by its bias number, or None."""
    match = BIAS_NUM_RE.search(name)
    if not match:
        return None
    return RETRIEVAL.get(match.group(1))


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
    return rows


def sort_key(row):
    """Order rows by bias size ascending; _en group last, non-bias files after."""
    name = row[0]
    is_en = name.endswith("_en")
    match = BIAS_NUM_RE.search(name)
    bias_value = int(match.group(1)[:-1]) * 1000 if match else float("inf")
    return (is_en, bias_value, name)


def fmt(value, empty="N/A", decimals=4):
    if value is None:
        return empty
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def build_table(rows):
    headers = ["file", *METRICS.keys(), "retrieval_accuracy"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for name, metrics in rows:
        cells = [name] + [fmt(metrics[label]) for label in METRICS]
        # Retrieval accuracy: blank cell when there's no matching JSON.
        cells.append(fmt(metrics["retrieval_accuracy"], empty="", decimals=2))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    rows = sorted(collect_rows(), key=sort_key)
    table = build_table(rows)
    OUTPUT.write_text(table)
    print(table)
    print(f"Wrote {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
