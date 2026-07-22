#!/usr/bin/env python3
"""Reusable comparison figures for the biasing experiments.

Every figure is generated from the stat files on disk, nothing is hard-coded,
so re-running a sweep and re-running this script is enough to refresh the
thesis figures.

Figures:

  scaling          per-metric panels against bias-list size, one line per model
  methods          baseline vs naive prompt biasing vs retrieval, grouped bars
  word-vs-phoneme  word slot against phoneme slot at matched retrieval
  datasets         the same sweep across evaluation sets (corpus/MSNER/TTS)
  recall           end-to-end entity accuracy against retrieval recall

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

Colors come from the data-viz reference categorical palette, used in its
documented slot order. That order is validated for adjacent-pair colorblind
separation, which is the pairlist that applies to lines and grouped bars. The
recall scatter compares at most three series, the all-pairs cap for that form.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from speechllm.scripts.experiment_stats import (
        METRIC_LABELS, bias_size_value, bias_series, load_experiment_root,
        load_stats_table, pretty_model, sort_bias_tokens)
except ImportError:  # running the file directly
    from experiment_stats import (
        METRIC_LABELS, bias_size_value, bias_series, load_experiment_root,
        load_stats_table, pretty_model, sort_bias_tokens)

# Reference categorical palette, in its validated slot order. Assign by index
# and never cycle, so a model keeps its color when the model set changes.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
           "#008300", "#4a3aa7", "#e34948"]

INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#d8d7d3"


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
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
    })


def _finish(ax, title, ylabel, polarity):
    ax.set_title(title, color=INK, pad=8)
    note = "lower is better" if polarity == "lower" else "higher is better"
    ax.set_ylabel(f"{ylabel}  ({note})", color=INK_MUTED)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_axisbelow(True)


def _log_x(ax):
    ax.set_xscale("log")
    ax.set_xlabel("Bias vocabulary size (thousands of entries)", color=INK_MUTED)
    ax.set_xticks([3.4, 10, 50, 200, 600])
    ax.set_xticklabels(["base", "10k", "50k", "200k", "600k"])
    ax.minorticks_off()


def _save(fig, out_dir, name, fmt):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.{fmt}"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")
    return path


def _series_points(stats, metric):
    """(sizes, values) across the bias sweep for one model and metric."""
    tokens = sort_bias_tokens(stats["bias"].keys())
    sizes, values = [], []
    for token in tokens:
        if metric == "recall":
            if token not in stats["recall"]:
                continue
            values.append(stats["recall"][token][0])
        else:
            values.append(stats["bias"][token][metric])
        sizes.append(bias_size_value(token))
    return sizes, values


def plot_scaling(models, out_dir, fmt, metrics=("ne_em", "ne_cer", "wer", "recall")):
    """Bias-vocabulary sweep, one panel per metric, one line per model."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, metric in zip(axes.flat, metrics):
        for idx, (tag, stats) in enumerate(models.items()):
            sizes, values = _series_points(stats, metric)
            if not sizes:
                continue
            color = PALETTE[idx % len(PALETTE)]
            ax.plot(sizes, values, marker="o", color=color, label=pretty_model(tag))
            # The unbiased baseline of the same model, for reference.
            base = stats.get("baseline")
            if metric != "recall" and base:
                ax.axhline(base[metric], color=color, linestyle=":",
                           linewidth=1.2, alpha=0.7)
        label, polarity = METRIC_LABELS[metric]
        _finish(ax, label.split(" (")[0], label, polarity)
        _log_x(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4),
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Bias-vocabulary scaling, dotted lines are unbiased baselines",
                 color=INK, y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, "scaling", fmt)


def plot_methods(models, out_dir, fmt, metrics=("ne_em", "ne_cer", "wer")):
    """Baseline vs naive word-list prompt vs retrieval, grouped bars per model.

    The naive phoneme prompt is deliberately absent. It produced no output on
    the full split, so it has no bar to draw, and the caller is told instead.
    """
    conditions = [("Unbiased", "baseline"), ("Naive word list", "context"),
                  ("Retrieval (base list)", "bias_base")]
    tags = list(models)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.2))
    axes = axes if len(metrics) > 1 else [axes]
    width = 0.8 / len(conditions)
    for ax, metric in zip(axes, metrics):
        for c_idx, (label, key) in enumerate(conditions):
            xs, ys = [], []
            for m_idx, tag in enumerate(tags):
                stats = models[tag]
                entry = (stats["bias"].get("base") if key == "bias_base"
                         else stats.get(key))
                if not entry:
                    continue
                xs.append(m_idx + (c_idx - (len(conditions) - 1) / 2) * width)
                ys.append(entry[metric])
            ax.bar(xs, ys, width=width * 0.92, label=label,
                   color=PALETTE[c_idx], edgecolor="white", linewidth=1.0)
        name, polarity = METRIC_LABELS[metric]
        _finish(ax, name.split(" (")[0], name, polarity)
        ax.set_xticks(range(len(tags)))
        ax.set_xticklabels([pretty_model(t) for t in tags], rotation=30,
                           ha="right", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Biasing strategies per model", color=INK, y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, "methods", fmt)


def plot_word_vs_phoneme(models, out_dir, fmt, metrics=("ne_em", "ne_cer", "wer")):
    """Word slot against phoneme slot, for models where both sweeps exist.

    Retrieval is identical in the two runs, only the surface form written into
    the prompt differs, so a gap between the lines is a prompt-format effect.
    """
    usable = {t: s for t, s in models.items() if s["phoneme_bias"]}
    if not usable:
        print("no phoneme-retrieval sweeps found, skipping word-vs-phoneme")
        return None
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.2))
    axes = axes if len(metrics) > 1 else [axes]
    for ax, metric in zip(axes, metrics):
        for idx, (tag, stats) in enumerate(usable.items()):
            color = PALETTE[idx % len(PALETTE)]
            tokens = sort_bias_tokens(stats["bias"].keys())
            sizes = [bias_size_value(t) for t in tokens]
            ax.plot(sizes, [stats["bias"][t][metric] for t in tokens],
                    marker="o", color=color, label=f"{pretty_model(tag)}, words")
            p_tokens = sort_bias_tokens(stats["phoneme_bias"].keys())
            ax.plot([bias_size_value(t) for t in p_tokens],
                    [stats["phoneme_bias"][t][metric] for t in p_tokens],
                    marker="s", linestyle="--", color=color,
                    label=f"{pretty_model(tag)}, phonemes")
        name, polarity = METRIC_LABELS[metric]
        _finish(ax, name.split(" (")[0], name, polarity)
        _log_x(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Word against phoneme bias slot, retrieval held fixed",
                 color=INK, y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, "word_vs_phoneme", fmt)


def plot_datasets(tables, out_dir, fmt, metrics=("ne_em", "ne_cer", "recall")):
    """The same sweep across evaluation sets, from generated Markdown tables."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.2))
    axes = axes if len(metrics) > 1 else [axes]
    for ax, metric in zip(axes, metrics):
        for idx, (label, rows) in enumerate(tables.items()):
            sizes, values = bias_series(rows, metric)
            if not sizes:
                continue
            ax.plot(sizes, values, marker="o", color=PALETTE[idx % len(PALETTE)],
                    label=label)
        name, polarity = METRIC_LABELS[metric]
        _finish(ax, name.split(" (")[0], name, polarity)
        _log_x(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Bias-vocabulary sweep across evaluation sets", color=INK, y=1.0)
    fig.tight_layout()
    return _save(fig, out_dir, "datasets", fmt)


def plot_recall(models, out_dir, fmt, metric="ne_em", max_series=3):
    """Entity accuracy against retrieval recall, each point one vocabulary size.

    Capped at three series. This is a scatter, so every pair of colors is
    adjacent and the palette only clears the all-pairs gate for three slots.
    """
    tags = [t for t in models if models[t]["recall"]][:max_series]
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    for idx, tag in enumerate(tags):
        stats = models[tag]
        tokens = [t for t in sort_bias_tokens(stats["bias"].keys())
                  if t in stats["recall"]]
        ax.plot([stats["recall"][t][0] for t in tokens],
                [stats["bias"][t][metric] for t in tokens],
                marker="o", color=PALETTE[idx], label=pretty_model(tag))
    name, polarity = METRIC_LABELS[metric]
    _finish(ax, "Entity accuracy tracks retrieval recall", name, polarity)
    ax.set_xlabel(METRIC_LABELS["recall"][0], color=INK_MUTED)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, out_dir, "recall_vs_accuracy", fmt)


def report_failures(models):
    """Print runs that generated nothing, so they are not quietly omitted."""
    for tag, stats in models.items():
        failure = stats.get("context_phoneme_failure")
        if stats.get("context_phoneme") is None and failure and failure[1]:
            failed, total = failure
            print(f"note: {pretty_model(tag)} naive phoneme context produced no "
                  f"output ({failed}/{total} samples failed), excluded from figures")


def parse_tables(specs):
    """Turn ``Label=path`` arguments into {label: rows}."""
    tables = {}
    for spec in specs or []:
        label, _, path = spec.partition("=")
        if not path:
            label, path = Path(spec).parent.name, spec
        tables[label] = load_stats_table(path)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure", choices=["all", "scaling", "methods",
                                           "word-vs-phoneme", "datasets", "recall"])
    parser.add_argument("--root", help="experiment root holding <model_tag>/stats")
    parser.add_argument("--models", nargs="*", help="restrict to these model tags")
    parser.add_argument("--table", action="append",
                        help="'Label=path/to/stats_table.md', repeatable, for --figure datasets")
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
    wants = ({"scaling", "methods", "word-vs-phoneme", "datasets", "recall"}
             if args.figure == "all" else {args.figure})

    if wants & {"scaling", "methods", "word-vs-phoneme", "recall"} and not models:
        parser.error("--root with at least one model holding bias runs is required")
    if "datasets" in wants and not tables:
        if args.figure == "datasets":
            parser.error("--table is required for the datasets figure")
        wants.discard("datasets")

    if "scaling" in wants:
        plot_scaling(models, args.out_dir, args.format)
    if "methods" in wants:
        plot_methods(models, args.out_dir, args.format)
    if "word-vs-phoneme" in wants:
        plot_word_vs_phoneme(models, args.out_dir, args.format)
    if "datasets" in wants:
        plot_datasets(tables, args.out_dir, args.format)
    if "recall" in wants:
        plot_recall(models, args.out_dir, args.format)


if __name__ == "__main__":
    main()
