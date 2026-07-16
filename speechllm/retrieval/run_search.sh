#!/usr/bin/env bash
# Parallel Optuna search for the bias-retrieval heads. N worker processes share one SQLite
# study; each runs its slice of the trials, then one final process retrains+saves the best
# config. Multi-process (not Optuna's thread-based n_jobs) so each trial gets its own GIL,
# CUDA context, and RNG state. See train_contrastive.py.
set -euo pipefail

CACHE_DIR=/home/vscode/speech-data-gen/data/split/embedding_cache_with_monolingual/
OUT_DIR=/home/vscode/speech-data-gen/data/split/heads_ref_300_fix_monolingual
DB=/home/vscode/speech-data-gen/data/split/optuna.db
STORAGE="sqlite:///${DB}"
STUDY=optuna_retrieval_refactor_300_fix_monolingual
WORKERS=8
TRIALS_PER_WORKER=48          # 8 x 38 = 304 >= 300 (each worker runs its own n_trials)
EPOCHS=25
SEED=50                        # fixed across workers: deterministic objective per config
SCRIPT="$(dirname "$0")/train_contrastive.py"

# WAL: concurrent readers + a single writer -> far fewer "database is locked" stalls under 8
# workers. Set via Python's stdlib sqlite3 (the sqlite3 CLI is often absent); WAL is a
# persistent property of the DB file, so every later Optuna connection inherits it.
poetry run python -c "import sqlite3, pathlib; pathlib.Path('${DB}').parent.mkdir(parents=True, exist_ok=True); c=sqlite3.connect('${DB}'); print('journal_mode =', c.execute('PRAGMA journal_mode=WAL').fetchone()[0]); c.close()"

# Create the study up front so 8 simultaneous starts don't race on creation.
poetry run python -c "import optuna; optuna.create_study(study_name='${STUDY}', storage='${STORAGE}', direction='maximize', load_if_exists=True)"

# Mine + cache hard negatives once (hard_negs.npy); every worker then hits the warm cache
# instead of paying the O(n^2) mine 300x and spiking RAM 8x.
poetry run python "${SCRIPT}" --cache-dir "${CACHE_DIR}" --export-only

# Fan out the workers. No --out-dir: search only, no head writes (avoids 8-way save race).
# OMP/MKL capped at 16 so 8 workers x 16 threads == 128 cores (no BLAS oversubscription).
pids=()
for i in $(seq 1 "${WORKERS}"); do
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  poetry run python "${SCRIPT}" \
    --cache-dir "${CACHE_DIR}" \
    --tune --n-trials "${TRIALS_PER_WORKER}" \
    --study-name "${STUDY}" --storage "${STORAGE}" \
    --epochs "${EPOCHS}" --device cuda --seed "${SEED}" &
  pids+=($!)
done
# Wait for every worker, but tolerate individual failures: a crashed worker's completed
# trials are already durable in the shared DB, so one failure must not (via set -e) abort
# the run before the retrain. Count failures, then retrain on whatever completed.
failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=$((failed + 1))
    echo "warn: search worker pid ${pid} exited nonzero"
  fi
done
[ "${failed}" -gt 0 ] && echo "warn: ${failed}/${WORKERS} workers failed; retraining on the trials that did complete"

echo "Search done; retraining best config -> ${OUT_DIR}"
poetry run python "${SCRIPT}" \
  --cache-dir "${CACHE_DIR}" --out-dir "${OUT_DIR}" \
  --retrain-best --study-name "${STUDY}" --storage "${STORAGE}" \
  --epochs "${EPOCHS}" --device cuda --seed "${SEED}"
