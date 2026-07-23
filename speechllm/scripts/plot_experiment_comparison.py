#!/usr/bin/env python3
"""Reusable comparison figures for the biasing experiments.

Every figure is generated from the stat files on disk, nothing is hard-coded,
so re-running a sweep and re-running this script is enough to refresh the
thesis figures.

Figures:

  methods          baseline vs naive prompt biasing vs retrieval, grouped bars
  scaling          bias-vocabulary sweep, one bar per size, sequential ramp
  word-vs-phoneme  word slot against phoneme slot at matched retrieval
  datasets         the same sweep across evaluation sets (corpus/MSNER/TTS)
  recall           end-to-end entity accuracy against retrieval recall
  languages        per-language breakdown of the biasing conditions
  pilot            decoding mode study on the reduced pilot subset

Usage::

    # everything, from the experiment root written by run_all_experiments.py
    poetry run python speechllm/scripts/plot_experiment_comparison.py all \
        --root /home/vscode/speech-data-gen/data/split/experiments \
        --out-dir figures/

    # one figure, a subset of models, vector output for LaTeX
    poetry run python speechllm/scripts/plot_experiment_comparison.py scaling \
        --root .../experiments --format pdf \
        --models mistralai_Voxtral-Mini-3B-2507 ultravox-v0_6-qwen-3-32b

    # cross-dataset figure, which reads generated Markdown tables instead
    poetry run python speechllm/scripts/plot_experiment_comparison.py datasets \
        --table "Corpus test=.../test_split_mono_promptfix/stats_table.md" \
        --table "MSNER=.../msner_24k_mono_bug_10/stats_table_10.md" \
        --table "OmniVoice=.../omnivoice/stats_table_omnivoice.md"

Chart forms follow the data. Model, condition, language, and bias-list size are
all categorical or ordinal, so they are drawn as grouped bars and never as
lines. The only line-like form here is the recall figure, where both axes are
continuous measurements.

Colors are pastel. Categorical hues are assigned by index in a fixed order and
never cycled, and every categorical slot also carries a hatch, which is the
secondary encoding that keeps the palette legible for the one adjacent pair
that sits below the comfortable colorblind separation margin. Bias-list size is
a magnitude rather than an identity, so it is encoded with a single-hue
sequential ramp, light for the small lists and dark for the large ones.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

try:
    from speechllm.scripts.experiment_stats import (
        METRIC_LABELS, bias_row_series, load_experiment_root, load_per_language,
        load_stats_table, pretty_model, sort_bias_tokens)
except ImportError:  # running the file directly
    from experiment_stats import (
        METRIC_LABELS, bias_row_series, load_experiment_root, load_per_language,
        load_stats_table, pretty_model, sort_bias_tokens)

# Pastel categorical palette, in fixed slot order. Assign by index and never
# cycle, so a series keeps its color when the series set changes. Checked for
# adjacent-pair separation under simulated protanopia, deuteranopia, and
# tritanopia, and against the white figure surface.
PALETTE = ["#8ab4e0", "#f0a882", "#7cc6a4", "#9b8fd0"]

# Secondary encoding for the categorical slots, so identity never rests on hue
# alone in print or for the blue/purple pair.
HATCHES = ["", "///", "...", "\\\\\\"]

# Sequential pastel ramp for bias-list size, light (small list) to dark (large).
RAMP = ["#dce8f6", "#c6dbf0", "#aecdea", "#95bee3",
        "#7aaedb", "#5f9dd2", "#4a8ac4", "#3a74ab"]

INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#d8d7d3"
EDGE = "#ffffff"


def style():
    """Recessive axes and grid, thin marks, text in ink rather than series color."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": INK_MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "hatch.linewidth": 0.6,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
    })


def _finish(ax, title, ylabel, polarity):
    ax.set_title(title, color=INK, pad=8)
    note = "lower is better" if polarity == "lower" else "higher is better"
    ax.set_ylabel(f"{ylabel}  ({note})", color=INK_MUTED)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_axisbelow(True)


def _bars(ax, positions, values, color, hatch="", width=0.8, label=None):
    """One series of bars, with a white gap between neighbouring fills."""
    return ax.bar(positions, values, width=width, label=label, color=color,
                  hatch=hatch, edgecolor=EDGE, linewidth=1.1)


def _grouped(ax, groups, series, width=0.82, ramp=False):
    """Grouped bars. ``series`` is [(label, {group: value})] in slot order."""
    step = width / max(len(series), 1)
    for idx, (label, values) in enumerate(series):
        xs, ys = [], []
        for g_idx, group in enumerate(groups):
            value = values.get(group)
            if value is None:
                continue
            xs.append(g_idx + (idx - (len(series) - 1) / 2) * step)
            ys.append(value)
        color = (RAMP[idx % len(RAMP)] if ramp else PALETTE[idx % len(PALETTE)])
        hatch = "" if ramp else HATCHES[idx % len(HATCHES)]
        _bars(ax, xs, ys, color, hatch, width=step * 0.9, label=label)
    ax.set_xticks(range(len(groups)))


def _legend(fig, ax, ncol=None, y=-0.06):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=ncol or min(len(labels), 4), bbox_to_anchor=(0.5, y))


def _save(fig, out_dir, name, fmt):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.{fmt}"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")
    return path


def plot_methods(models, out_dir, fmt, metrics=("ne_em", "ne_cer", "wer")):
    """Baseline vs naive word-list prompt vs retrieval, grouped bars per model.

    The naive phoneme prompt is deliberately absent. It produced no output on
    the full split, so it has no bar to draw, and the caller is told instead.
    """
    conditions = [("Unbiased", "baseline"), ("Naive word list", "context"),
                  ("Retrieval, base list", "bias_base")]
    tags = list(models)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 4.6))
    axes = axes if len(metrics) > 1 else [axes]
    for ax, metric in zip(axes, metrics):
        series = []
        for label, key in conditions:
            values = {}
            for tag in tags:
                stats = models[tag]
                entry = (stats["bias"].get("base") if key == "bias_base"
                         else stats.get(key))
                if entry:
                    values[tag] = entry[metric]
            series.append((label, values))
        _grouped(ax, tags, series)
        name, polarity = METRIC_LABELS[metric]
        _finish(ax, name.split(" (")[0], name, polarity)
        ax.set_xticklabels([pretty_model(t) for t in tags], rotation=30,
                           ha="right", fontsize=8)
    _legend(fig, axes[0], ncol=3, y=-0.10)
    fig.suptitle("Biasing strategies per backbone", color=INK, y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, "methods", fmt)


def plot_scaling(models, out_dir, fmt, metrics=("ne_em", "ne_cer", "wer")):
    """Bias-vocabulary sweep as bars, one bar per list size within each model.

    Size is an ordered magnitude, so it takes the sequential ramp rather than
    categorical hues, and the trend is read as the shading walks across a
    model's group. Retrieval recall is shared by every backbone, so it gets one
    panel of its own instead of being repeated five times.
    """
    tags = list(models)
    tokens = sort_bias_tokens({t for s in models.values() for t in s["bias"]})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, metric in zip(axes.flat, metrics):
        series = [(token, {tag: models[tag]["bias"][token][metric]
                           for tag in tags if token in models[tag]["bias"]})
                  for token in tokens]
        _grouped(ax, tags, series, ramp=True)
        # The unbiased baseline of each model, as a short reference tick.
        for g_idx, tag in enumerate(tags):
            base = models[tag].get("baseline")
            if base:
                ax.plot([g_idx - 0.45, g_idx + 0.45], [base[metric]] * 2,
                        color=INK_MUTED, linestyle=":", linewidth=1.2)
        name, polarity = METRIC_LABELS[metric]
        _finish(ax, name.split(" (")[0], name, polarity)
        ax.set_xticklabels([pretty_model(t) for t in tags], rotation=30,
                           ha="right", fontsize=8)

    ax = axes.flat[len(metrics)]
    recall = {}
    for stats in models.values():
        for token, value in stats["recall"].items():
            recall.setdefault(token, value[0])
    present = [t for t in tokens if t in recall]
    _bars(ax, range(len(present)), [recall[t] for t in present],
          color=None, width=0.72)
    for patch, token in zip(ax.patches, present):
        patch.set_facecolor(RAMP[tokens.index(token) % len(RAMP)])
    name, polarity = METRIC_LABELS["recall"]
    _finish(ax, "Retrieval recall, shared by all backbones", name, polarity)
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(present, fontsize=8)
    ax.set_xlabel("Bias vocabulary size", color=INK_MUTED)

    handles = [Patch(facecolor=RAMP[i % len(RAMP)], edgecolor=EDGE, label=t)
               for i, t in enumerate(tokens)]
    fig.legend(handles=handles, loc="lower center", ncol=len(tokens),
               bbox_to_anchor=(0.5, -0.03), title="Bias vocabulary size")
    fig.suptitle("Bias-vocabulary scaling, dotted ticks are unbiased baselines",
                 color=INK, y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, "scaling", fmt)


def plot_word_vs_phoneme(models, out_dir, fmt, metrics=("ne_em", "ne_cer", "wer")):
    """Word slot against phoneme slot, for models where both sweeps exist.

    Retrieval is identical in the two runs, only the surface form written into
    the prompt differs, so a gap between the paired bars is a prompt-format
    effect and nothing else.
    """
    usable = {t: s for t, s in models.items() if s["phoneme_bias"]}
    if not usable:
        print("no phoneme-retrieval sweeps found, skipping word-vs-phoneme")
        return None
    tags = list(usable)
    fig, axes = plt.subplots(len(tags), len(metrics),
                             figsize=(4.2 * len(metrics), 3.2 * len(tags)),
                             squeeze=False)
    for row, tag in enumerate(tags):
        stats = usable[tag]
        tokens = sort_bias_tokens(set(stats["bias"]) & set(stats["phoneme_bias"]))
        for col, metric in enumerate(metrics):
            ax = axes[row][col]
            series = [("Word slot", {t: stats["bias"][t][metric] for t in tokens}),
                      ("Phoneme slot",
                       {t: stats["phoneme_bias"][t][metric] for t in tokens})]
            _grouped(ax, tokens, series)
            name, polarity = METRIC_LABELS[metric]
            _finish(ax, f"{pretty_model(tag)}, {name.split(' (')[0]}",
                    name, polarity)
            ax.set_xticklabels(tokens, fontsize=8)
            if row == len(tags) - 1:
                ax.set_xlabel("Bias vocabulary size", color=INK_MUTED)
    _legend(fig, axes[0][0], ncol=2, y=-0.02)
    fig.suptitle("Word against phoneme bias slot, retrieval held fixed",
                 color=INK, y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, "word_vs_phoneme", fmt)


def plot_datasets(tables, out_dir, fmt, metrics=("ne_em", "ne_cer", "recall")):
    """The same sweep across evaluation sets, from generated Markdown tables.

    Only sizes every set was swept at are drawn, so the groups stay comparable.
    """
    per_set = {label: dict(bias_row_series(rows)) for label, rows in tables.items()}
    common = set.intersection(*(set(v) for v in per_set.values())) if per_set else set()
    tokens = sort_bias_tokens(common)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 4.6))
    axes = axes if len(metrics) > 1 else [axes]
    for ax, metric in zip(axes, metrics):
        series = [(label, {t: rows[t][metric] for t in tokens
                           if rows[t].get(metric) is not None})
                  for label, rows in per_set.items()]
        _grouped(ax, tokens, series)
        name, polarity = METRIC_LABELS[metric]
        _finish(ax, name.split(" (")[0], name, polarity)
        ax.set_xticklabels(tokens, fontsize=8)
        ax.set_xlabel("Bias vocabulary size", color=INK_MUTED)
    _legend(fig, axes[0], ncol=len(per_set), y=-0.08)
    fig.suptitle("Bias-vocabulary sweep across evaluation sets", color=INK, y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, "datasets", fmt)


def plot_recall(models, out_dir, fmt, metric="ne_em", max_series=3):
    """Entity accuracy against retrieval recall, each point one vocabulary size.

    Both axes are continuous measurements, which is the one case in this file
    where a connected series is the honest form. Capped at three series,
    because every pair of colors is adjacent in a scatter.
    """
    tags = [t for t in models if models[t]["recall"]][:max_series]
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    markers = ["o", "s", "^"]
    for idx, tag in enumerate(tags):
        stats = models[tag]
        tokens = [t for t in sort_bias_tokens(stats["bias"]) if t in stats["recall"]]
        ax.plot([stats["recall"][t][0] for t in tokens],
                [stats["bias"][t][metric] for t in tokens],
                marker=markers[idx % len(markers)], color=PALETTE[idx],
                markeredgecolor=EDGE, markeredgewidth=1.0,
                label=pretty_model(tag))
    name, polarity = METRIC_LABELS[metric]
    _finish(ax, "Entity accuracy tracks retrieval recall", name, polarity)
    ax.set_xlabel(METRIC_LABELS["recall"][0], color=INK_MUTED)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, out_dir, "recall_vs_accuracy", fmt)


def plot_languages(per_language, out_dir, fmt, metrics=("ne_em", "wer")):
    """Per-language breakdown of the biasing conditions for one backbone."""
    if not per_language:
        print("no per-language stats found, skipping languages")
        return None
    languages = sort_languages({lang for cond in per_language.values() for lang in cond})
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4.4))
    axes = axes if len(metrics) > 1 else [axes]
    for ax, metric in zip(axes, metrics):
        series = [(label, {lang: values[lang][metric] for lang in languages
                           if lang in values})
                  for label, values in per_language.items()]
        _grouped(ax, languages, series)
        name, polarity = METRIC_LABELS[metric]
        _finish(ax, name.split(" (")[0], name, polarity)
        ax.set_xticklabels([LANGUAGE_NAMES.get(l, l) for l in languages])
    _legend(fig, axes[0], ncol=len(per_language), y=-0.08)
    fig.suptitle("Per-language behaviour of the bias slot, Voxtral Mini 3B",
                 color=INK, y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, "languages", fmt)


def plot_pilot(rows, out_dir, fmt, metrics=("ne_em", "ne_cer", "wer")):
    """Pilot subset, constrained against free-form decoding.

    Read from a small CSV rather than the stat tree, because the pilot predates
    the experiment layout and only survives as a table.
    """
    if not rows:
        print("no pilot table given, skipping pilot")
        return None
    modes = ["json", "free"]
    mode_names = {"json": "JSON-constrained decoding", "free": "Free-form decoding"}
    conditions = [("Unbiased", "none"), ("Naive words", "word"),
                  ("Naive phonemes", "phoneme")]
    fig, axes = plt.subplots(len(modes), len(metrics),
                             figsize=(4.2 * len(metrics), 3.4 * len(modes)),
                             squeeze=False)
    for row, mode in enumerate(modes):
        tags = [t for t in dict.fromkeys(r["model"] for r in rows)
                if any(r["model"] == t and r["mode"] == mode for r in rows)]
        for col, metric in enumerate(metrics):
            ax = axes[row][col]
            series = []
            for label, cond in conditions:
                values = {}
                for record in rows:
                    if (record["mode"] == mode and record["condition"] == cond
                            and record.get(metric) is not None):
                        values[record["model"]] = record[metric]
                series.append((label, values))
            _grouped(ax, tags, series)
            name, polarity = METRIC_LABELS[metric]
            _finish(ax, f"{mode_names[mode]}, {name.split(' (')[0]}", name, polarity)
            ax.set_xticklabels(tags, rotation=30, ha="right", fontsize=8)
            if mode == "free" and metric == "wer":
                ax.axhline(100, color=INK_MUTED, linestyle=":", linewidth=1.2)
                ax.text(0.02, 100, " hypothesis longer than reference",
                        transform=ax.get_yaxis_transform(), va="bottom",
                        fontsize=7, color=INK_MUTED)
    _legend(fig, axes[0][0], ncol=3, y=-0.02)
    fig.suptitle("Pilot subset, decoding mode against bias-slot format",
                 color=INK, y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, "pilot_decoding", fmt)


LANGUAGE_NAMES = {"de": "German", "es": "Spanish", "fr": "French", "it": "Italian"}
_LANGUAGE_ORDER = ["de", "es", "fr", "it"]


def sort_languages(langs):
    return sorted(langs, key=lambda l: (_LANGUAGE_ORDER.index(l)
                                        if l in _LANGUAGE_ORDER
                                        else len(_LANGUAGE_ORDER), l))


def read_pilot(path):
    """Read the pilot CSV into records with percent-scaled metrics."""
    if not path or not Path(path).is_file():
        return []
    out = []
    with open(path, encoding="utf-8", newline="") as f:
        for record in csv.DictReader(f):
            entry = {"model": record["model"], "mode": record["mode"],
                     "condition": record["condition"]}
            for metric in ("wer", "ne_em", "ne_cer"):
                raw = record.get(metric, "").strip()
                entry[metric] = float(raw) if raw else None
            out.append(entry)
    return out


def parse_tables(specs):
    """Turn ``Label=path`` arguments into {label: rows}."""
    tables = {}
    for spec in specs or []:
        label, _, path = spec.partition("=")
        if not path:
            label, path = Path(spec).parent.name, spec
        tables[label] = load_stats_table(path)
    return tables


def parse_language_specs(specs):
    """Turn ``Label=path/to/stats.json`` arguments into {label: {lang: metrics}}."""
    out = {}
    for spec in specs or []:
        label, _, path = spec.partition("=")
        if not path:
            continue
        values = load_per_language(path)
        if values:
            out[label] = values
    return out


def report_failures(models):
    """Print runs that generated nothing, so they are not quietly omitted."""
    for tag, stats in models.items():
        failure = stats.get("context_phoneme_failure")
        if stats.get("context_phoneme") is None and failure and failure[1]:
            failed, total = failure
            print(f"note: {pretty_model(tag)} naive phoneme context produced no "
                  f"output ({failed}/{total} samples failed), excluded from figures")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure", choices=["all", "scaling", "methods",
                                           "word-vs-phoneme", "datasets", "recall",
                                           "languages", "pilot"])
    parser.add_argument("--root", help="experiment root holding <model_tag>/stats")
    parser.add_argument("--models", nargs="*", help="restrict to these model tags")
    parser.add_argument("--table", action="append",
                        help="'Label=path/to/stats_table.md', repeatable, for --figure datasets")
    parser.add_argument("--language", action="append",
                        help="'Label=path/to/stats.json', repeatable, for --figure languages")
    parser.add_argument("--pilot", help="CSV of the pilot subset, for --figure pilot")
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    args = parser.parse_args()

    style()

    models = {}
    if args.root:
        models = load_experiment_root(args.root)
        if args.models:
            models = {t: s for t, s in models.items() if t in args.models}
        # Models without any biasing run (baseline-only) would draw empty panels.
        models = {t: s for t, s in models.items() if s["bias"]}
        report_failures(models)

    tables = parse_tables(args.table)
    languages = parse_language_specs(args.language)
    pilot = read_pilot(args.pilot)
    wants = ({"scaling", "methods", "word-vs-phoneme", "datasets", "recall",
              "languages", "pilot"} if args.figure == "all" else {args.figure})

    needs_root = {"scaling", "methods", "word-vs-phoneme", "recall"}
    if wants & needs_root and not models:
        if args.figure != "all":
            parser.error("--root with at least one model holding bias runs is required")
        wants -= needs_root
    for name, data, flag in (("datasets", tables, "--table"),
                             ("languages", languages, "--language"),
                             ("pilot", pilot, "--pilot")):
        if name in wants and not data:
            if args.figure == name:
                parser.error(f"{flag} is required for the {name} figure")
            wants.discard(name)

    if "methods" in wants:
        plot_methods(models, args.out_dir, args.format)
    if "scaling" in wants:
        plot_scaling(models, args.out_dir, args.format)
    if "word-vs-phoneme" in wants:
        plot_word_vs_phoneme(models, args.out_dir, args.format)
    if "datasets" in wants:
        plot_datasets(tables, args.out_dir, args.format)
    if "recall" in wants:
        plot_recall(models, args.out_dir, args.format)
    if "languages" in wants:
        plot_languages(languages, args.out_dir, args.format)
    if "pilot" in wants:
        plot_pilot(pilot, args.out_dir, args.format)


if __name__ == "__main__":
    main()
