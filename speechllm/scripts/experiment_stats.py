#!/usr/bin/env python3
"""Load biasing-experiment statistics into plain Python structures.

This is the reader shared by the plotting scripts. It understands the two
shapes results are stored in:

1. An experiment root written by ``run_all_experiments.py``::

       <root>/<model_tag>/stats/
           baseline.json                 no biasing
           context.json                  naive word/phrase list in the prompt
           context_phoneme.json          naive IPA list in the prompt
           bias_<size>.json              retrieval, word slot
           phoneme_retrieval/bias_<size>.json    retrieval, phoneme slot
           retrieval_accuracy/retrieval_accuracy_results_overlap_<size>.json
           stats_table.md

2. A ``stats_table.md`` produced by ``generate_stats_table.py``. Older sweeps
   (MSNER, OmniVoice, the monolingual splits) only survive in that form, so
   the Markdown reader is what makes cross-dataset plots possible.

Runs where every sample failed are *not* returned as zeros. ``read_stat_file``
gives back ``None`` for them, because a folder of failed generations scores
0.0 WER and 0.0 exact match, which would otherwise plot as a perfect run. The
naive phoneme-context experiment is exactly this case, its prompt exceeds the
model's context window on the full split, so nothing is generated.
"""

import json
import re
from pathlib import Path

# Canonical bias-list sizes, smallest first. "base" is the unpadded core list
# of gold entities, everything after it is that core plus distractors.
BIAS_ORDER = ["base", "5k", "10k", "30k", "50k", "80k", "100k",
              "150k", "200k", "300k", "400k", "500k", "600k"]

# Metric key in the returned dict -> key inside a stat file's
# `overall.statistics` block.
METRIC_KEYS = {
    "wer": "agg_wer",
    "ne_em": "ne_exact_match_rate",
    "ne_cer": "ne_agg_char_er",
}

# Display names and polarity, used for axis labels and "lower is better" notes.
METRIC_LABELS = {
    "wer": ("Word error rate (%)", "lower"),
    "ne_em": ("NE exact match (%)", "higher"),
    "ne_cer": ("NE character error rate (%)", "lower"),
    "recall": ("Retrieval recall (%)", "higher"),
}

_BIAS_TOKEN_RE = re.compile(r"bias_(\d+k|base)")
_RETRIEVAL_PREFIX = "retrieval_accuracy_results_overlap_"


def bias_token(name):
    """Extract the bias-list token ("10k", "base", ...) from a file name."""
    match = _BIAS_TOKEN_RE.search(name)
    return match.group(1) if match else None


def sort_bias_tokens(tokens):
    """Order bias tokens smallest list first, unknown tokens last."""
    return sorted(tokens, key=lambda t: (BIAS_ORDER.index(t)
                                         if t in BIAS_ORDER else len(BIAS_ORDER), t))


def read_stat_file(path):
    """Read one stat JSON into {wer, ne_em, ne_cer, samples, failed}.

    Returns ``None`` when the run produced no scored samples, so an
    all-failed experiment never reaches a plot as a row of zeros.
    """
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        blob = json.load(f)
    overall = blob.get("overall", {}).get("statistics")
    if not overall:
        return None
    scored = overall.get("sample_count", 0)
    if not scored:
        return None
    out = {name: overall.get(key, 0.0) * 100.0 for name, key in METRIC_KEYS.items()}
    out["samples"] = scored
    out["failed"] = overall.get("failed_count", 0)
    out["total"] = overall.get("total_count", scored)
    return out


def read_failure(path):
    """Return (failed, total) for a run, whether or not it scored anything.

    Used to report the naive phoneme-context failure honestly instead of
    silently dropping it.
    """
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        overall = json.load(f).get("overall", {}).get("statistics", {})
    return overall.get("failed_count", 0), overall.get("total_count", 0)


def read_retrieval_accuracy(stats_dir):
    """Map bias token -> (entity recall %, audio-level coverage %).

    The audio-level number only exists for multi-entity sets such as MSNER.
    Elsewhere each utterance carries one entity, so coverage equals recall and
    the second element repeats the first.
    """
    out = {}
    folder = Path(stats_dir) / "retrieval_accuracy"
    if not folder.is_dir():
        return out
    for path in folder.glob(f"{_RETRIEVAL_PREFIX}*.json"):
        token = path.stem[len(_RETRIEVAL_PREFIX):]
        with open(path, encoding="utf-8") as f:
            blob = json.load(f)
        entity = blob.get("accuracy_percentage")
        audio = blob.get("audio_level_accuracy_percentage", entity)
        if entity is not None:
            out[token] = (entity, audio)
    return out


def load_model_stats(stats_dir):
    """Load every experiment for one model from its ``stats/`` folder.

    Returns a dict with keys ``baseline``, ``context``, ``context_phoneme``
    (each a metric dict or ``None``), ``bias`` and ``phoneme_bias`` (token ->
    metric dict), ``recall`` (token -> (entity, audio)) and
    ``context_phoneme_failure`` (the (failed, total) pair, kept so the write-up
    can state why that run is missing).
    """
    stats_dir = Path(stats_dir)
    bias = {}
    for path in stats_dir.glob("bias_*.json"):
        token = bias_token(path.name)
        metrics = read_stat_file(path)
        if token and metrics:
            bias[token] = metrics

    phoneme_bias = {}
    phoneme_dir = stats_dir / "phoneme_retrieval"
    if phoneme_dir.is_dir():
        for path in phoneme_dir.glob("bias_*.json"):
            token = bias_token(path.name)
            metrics = read_stat_file(path)
            if token and metrics:
                phoneme_bias[token] = metrics

    return {
        "baseline": read_stat_file(stats_dir / "baseline.json"),
        "context": read_stat_file(stats_dir / "context.json"),
        "context_phoneme": read_stat_file(stats_dir / "context_phoneme.json"),
        "context_phoneme_failure": read_failure(stats_dir / "context_phoneme.json"),
        "bias": bias,
        "phoneme_bias": phoneme_bias,
        "recall": read_retrieval_accuracy(stats_dir),
    }


def load_experiment_root(root):
    """Load every ``<model_tag>/stats`` under an experiment root.

    Model tags keep their on-disk spelling. Use ``pretty_model`` for labels.
    """
    root = Path(root)
    out = {}
    for child in sorted(root.iterdir()):
        stats_dir = child / "stats"
        if stats_dir.is_dir():
            out[child.name] = load_model_stats(stats_dir)
    return out


# Long HuggingFace-style tags are unreadable in a legend.
_MODEL_LABELS = {
    "mistralai_Voxtral-Mini-3B-2507": "Voxtral Mini 3B",
    "mistralai_Voxtral-Small-24B-2507": "Voxtral Small 24B",
    "ultravox-v0_6-qwen-3-32b": "Ultravox v0.6 32B",
    "nvidia_audio-flamingo-3-hf": "Audio Flamingo 3",
    "ibm-granite_granite-speech-3.3-8b": "Granite Speech 8B",
    "Qwen_Qwen3-ASR-1.7B": "Qwen3-ASR 1.7B",
}


def pretty_model(tag):
    """Human-readable model name for a directory tag."""
    return _MODEL_LABELS.get(tag, tag.replace("_", " "))


def load_stats_table(path):
    """Parse a ``stats_table.md`` into {row label -> metric dict}.

    Percent-scaled to match :func:`read_stat_file`. Rows whose metrics are all
    zero are dropped, they are the all-failed runs. Retrieval columns are
    already percentages in the table and are passed through.
    """
    rows = {}
    header = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if all(set(c) <= {"-", ":"} for c in cells):
            continue
        record = dict(zip(header, cells))
        name = record.get("file", "")

        def num(key, scale):
            raw = record.get(key, "")
            return float(raw) * scale if raw else None

        wer, ne_em, ne_cer = (num("agg_wer", 100.0),
                              num("exact_match_rate", 100.0),
                              num("agg_ne_cer", 100.0))
        if not any(v for v in (wer, ne_em, ne_cer)):
            continue
        entry = {"wer": wer, "ne_em": ne_em, "ne_cer": ne_cer,
                 "recall": num("retrieval_accuracy", 1.0),
                 "coverage": num("retrieval_accuracy_audio_level", 1.0)}
        rows[name.replace(".json", "")] = entry
    return rows


def bias_row_series(rows):
    """Pull [(token, metrics)] out of the ``bias_*`` rows of a parsed table.

    ``rows`` is the mapping returned by :func:`load_stats_table`. Rows that are
    not bias-list runs are skipped, and the English-only and phoneme variants
    are left out so one token maps to one run.
    """
    tokens = sort_bias_tokens({t for t in (bias_token(n) for n in rows) if t})
    out = []
    for token in tokens:
        key = next((n for n in rows if bias_token(n) == token
                    and not n.endswith("_en") and not n.endswith("_phoneme")), None)
        if key is not None:
            out.append((token, rows[key]))
    return out


def load_per_language(path):
    """Read one stat JSON into {language: metric dict}.

    The per-file blocks of a stat file are one evaluation JSONL per language,
    so ``base_name`` is the language code. Used for the per-language figure,
    where an aggregate would hide that the bias slot behaves differently in
    each language.
    """
    path = Path(path)
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        blob = json.load(f)
    out = {}
    for entry in blob.get("files", []):
        stats = entry.get("statistics", {})
        if not stats.get("sample_count"):
            continue
        out[entry.get("base_name", "")] = {
            name: stats.get(key, 0.0) * 100.0 for name, key in METRIC_KEYS.items()
        } | {"samples": stats["sample_count"]}
    return out
