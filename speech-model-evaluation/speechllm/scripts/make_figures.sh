#!/usr/bin/env bash
# Regenerate every comparison figure for the evaluation chapter.
#
# The per-model figures come from the experiment root written by
# run_all_experiments.py. The cross-dataset figure comes from the Markdown
# tables of the older sweeps, which are the only surviving form of the MSNER
# and OmniVoice runs. The per-language figure reads the per-file blocks of the
# stat JSONs, and the pilot figure reads pilot_subset.csv, since the pilot
# predates the experiment layout.
#
# Usage:
#   speechllm/scripts/make_figures.sh [out_dir] [format]
#
# Override the input locations with EXPERIMENT_ROOT and STATS_ROOT.
set -euo pipefail

OUT_DIR="${1:-figures}"
FORMAT="${2:-pdf}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/home/vscode/speech-data-gen/data/split/experiments}"
STATS_ROOT="${STATS_ROOT:-/home/vscode/speech-data-gen/data/stats}"

HERE="$(dirname "$0")"
PLOT="$HERE/plot_experiment_comparison.py"
PYTHON="${PYTHON:-python}"
VOX="$EXPERIMENT_ROOT/mistralai_Voxtral-Mini-3B-2507/stats"

"$PYTHON" "$PLOT" all \
  --root "$EXPERIMENT_ROOT" \
  --out-dir "$OUT_DIR" \
  --format "$FORMAT" \
  --pilot "$HERE/pilot_subset.csv" \
  --table "Corpus test=${STATS_ROOT}/test_split_mono_promptfix/stats_table.md" \
  --table "MSNER=${STATS_ROOT}/msner_24k_mono_bug_10/stats_table_10.md" \
  --table "OmniVoice=${STATS_ROOT}/omnivoice/stats_table_omnivoice.md" \
  --language "Unbiased=${STATS_ROOT}/eval_vox3_test_split_base" \
  --language "Naive words=${VOX}/context.json" \
  --language "Retrieval words=${VOX}/bias_base.json" \
  --language "Retrieval phonemes=${VOX}/phoneme_retrieval/bias_base.json"
