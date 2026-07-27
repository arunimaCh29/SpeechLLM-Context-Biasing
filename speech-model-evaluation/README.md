# SpeechLLM Evaluation

Decoding and evaluation for contextual biasing of speech LLMs on multilingual
audio containing English named entities. Transcribes a test split with a speech
LLM under four biasing strategies and reports WER, NE-CER, and NE-EM.

Dataset construction is not part of this project. Text, audio, and splits are
produced by `speech-data-gen`; this project only reads them.

## The four strategies

| # | Strategy | Entities come from | Config state | Entry point |
|---|----------|--------------------|--------------|-------------|
| 1 | unbiased | nothing injected | `use_context: false`, `use_retrieval: false` | `run_ray_evaluation.py` |
| 2 | word bias | fixed list of entities the baseline got wrong (NE-WER > threshold) | `use_context: true`, `phoneme_prompt: false` | `run_ray_evaluation.py` |
| 3 | phoneme bias | same entities, injected as `entity: IPA` | `use_context: true`, `phoneme_prompt: true` | `run_ray_evaluation.py` |
| 4a | retrieval, word bias | top-k retrieved per utterance from a FAISS bias index | `use_retrieval: true`, `use_context: false` | `run_bias_list_experiment.py` |
| 4b | retrieval, phoneme bias | the same retrieved entities, replayed as `entity: IPA` | `use_context: true`, `phoneme_prompt: true`, `use_retrieval: false` | `run_phoneme_retrieval_experiment.py` |

Strategies 2 and 3 depend on strategy 1: the entity list is derived from the
baseline's `evaluation_results_*.jsonl`, keeping every entity whose NE-WER exceeds
`evaluation.nwer_threshold` (default 0.1). Run the baseline first.

Strategy 4b depends on 4a: it does not re-run retrieval, it replays the
`retrieval_log_bias_<label>.jsonl` files that 4a wrote, injecting each sample's own
retrieved entities with their phonemes. This isolates the prompt format from the
retrieval itself, since both runs see exactly the same retrieved entities.

## Services and API access

This project talks to one remote service: an OpenAI-compatible endpoint serving
the speech LLM being evaluated. There is no generator or judge LLM here, and no
TTS server; those belong to `speech-data-gen`.

**Disclaimer.** No API keys or tokens are committed to this repository. The
endpoints in `speechllm/config/config.yaml` are internal Fraunhofer addresses
recorded from the runs that produced the reported results. They will not resolve
from outside that network. Anyone reproducing this work must serve the models
themselves and repoint the config.

### Providing the endpoint

`speechllm.api_key` is `EMPTY` because the models were served locally by vLLM,
which does not check the key. Serve the model and point the config at it:

```bash
# example: serve the evaluated speech LLM with vLLM
vllm serve mistralai/Voxtral-Small-24B-2507 \
    --port 8000 --host 0.0.0.0 \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 64
```

Then in `speechllm/config/config.yaml`:

```yaml
speechllm:
  api_key: "EMPTY"                      # any non-empty string for a hosted API
  base_url: "http://localhost:8000/v1"  # your endpoint
  model: "mistralai/Voxtral-Small-24B-2507"
```

For a hosted API that does check the key, put the key in the environment rather
than in the file. `config_loader.py` expands `${VAR}` and `${VAR:-default}` at
load time, so this works:

```yaml
speechllm:
  api_key: ${SPEECHLLM_API_KEY:-EMPTY}
  base_url: ${SPEECHLLM_BASE_URL:-http://localhost:8000/v1}
```

```bash
export SPEECHLLM_API_KEY=...
export SPEECHLLM_BASE_URL=https://your-endpoint/v1
```

Gated weights (Audio Flamingo 3, Voxtral) need a Hugging Face token at
**download** time, on the machine serving the model:

```bash
export HF_TOKEN=hf_...        # or: huggingface-cli login
```

`secrets.txt` is gitignored. Never commit a token.

Models evaluated in this work: `mistralai/Voxtral-Small-24B-2507`,
`mistralai/Voxtral-Mini-3B-2507`, `fixie-ai/ultravox-v0_6-qwen-3-32b`,
`nvidia/audio-flamingo-3-hf`, `Qwen/Qwen3-ASR-1.7B`,
`ibm-granite/granite-speech-3.3-8b`.

## Install

```bash
cd /home/vscode/SpeechLLM-Context-Biasing/speech-model-evaluation
pyenv local 3.12.12
poetry env use $(pyenv which python)
poetry install
```

Requires Python 3.12, a CUDA GPU for SONAR retrieval, and `espeak-ng`
(`sudo apt-get install espeak-ng`) for IPA.

## Data locations

`data/` is not tracked. The runs that produced the reported results used these
absolute paths, which are also the script defaults:

| Path | Contents |
|------|----------|
| `/home/vscode/speech-data-gen/data/split/test` | test split, the `--input` for every strategy |
| `/home/vscode/speech-data-gen/data/split/bias_lists_multilingual_full_final` | cached bias lists, labels `base 5k 10k 50k 100k 200k 400k 600k` |
| `/home/vscode/speech-data-gen/data/split/index_mono_bug_test` | prebuilt FAISS index per bias list |
| `/home/vscode/speech-data-gen/data/split/heads_ref_300_fix_monolingual_bugtest` | trained projection heads |
| `/home/vscode/speech-data-gen/data/split/experiments` | results, one subdirectory per model tag |

Bias lists, indexes, and heads are built once and reused across all models.
Rebuilding them changes the retrieval condition and makes results incomparable
with those already reported.

Results for one model land under
`<eval-root>/<model_tag>/`, where `model_tag` is the model name with `/` and `:`
replaced by `_`:

```
/home/vscode/speech-data-gen/data/split/experiments/mistralai_Voxtral-Small-24B-2507/
├── baseline/                        # strategy 1
├── context/                         # strategy 2
├── context_phoneme/                 # strategy 3
│   └── retrieval/bias_<label>/      # strategy 4b
├── retrieval/bias_<label>/          # strategy 4a
├── configs/                         # generated per-experiment configs
│   └── retrieval/retrieval_log_bias_<label>.jsonl
└── stats/                           # WER / NE tables, stats_table.md
```

## Running the four strategies

Every command below is run from
`/home/vscode/SpeechLLM-Context-Biasing/speech-model-evaluation`.

`run_all_experiments.py` writes the correct config for each strategy and invokes
the decoder, so it is the exact way to run any single strategy. Select one with
`--experiments`. Set `MODEL` once:

```bash
export MODEL=mistralai/Voxtral-Small-24B-2507
export EVAL_ROOT=/home/vscode/speech-data-gen/data/split/experiments
export TEST=/home/vscode/speech-data-gen/data/split/test
```

### 1. Unbiased (baseline)

```bash
poetry run python speechllm/evaluation/run_all_experiments.py \
    --experiments baseline \
    --model "$MODEL" \
    --base-config speechllm/config/config.yaml \
    --test-input "$TEST" \
    --eval-root "$EVAL_ROOT" \
    --num-workers 32 --num-gpus 1 --batch-size 64 --phase both
```

Writes `$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/baseline/`. Must be run before
strategies 2 and 3.

### 2. Word bias (context biasing)

```bash
poetry run python speechllm/evaluation/run_all_experiments.py \
    --experiments context \
    --model "$MODEL" \
    --base-config speechllm/config/config.yaml \
    --test-input "$TEST" \
    --eval-root "$EVAL_ROOT" \
    --nwer-threshold 0.1 \
    --num-workers 32 --num-gpus 1 --batch-size 64 --phase both
```

Writes `.../context/`. Reads the baseline results to pick the injected entities.

### 3. Phoneme bias (context biasing with IPA)

```bash
poetry run python speechllm/evaluation/run_all_experiments.py \
    --experiments context_phoneme \
    --model "$MODEL" \
    --base-config speechllm/config/config.yaml \
    --test-input "$TEST" \
    --eval-root "$EVAL_ROOT" \
    --nwer-threshold 0.1 \
    --num-workers 32 --num-gpus 1 --batch-size 64 --phase both
```

Writes `.../context_phoneme/`. Same entity list as strategy 2, injected as
`entity: IPA`.

### 4a. Retrieval with word bias

One decode per bias-list size, retrieving the top-k entities per utterance from
that size's FAISS index:

```bash
poetry run python speechllm/evaluation/run_all_experiments.py \
    --experiments retrieval \
    --model "$MODEL" \
    --base-config speechllm/config/config.yaml \
    --test-input "$TEST" \
    --eval-root "$EVAL_ROOT" \
    --bias-lists-dir /home/vscode/speech-data-gen/data/split/bias_lists_multilingual_full_final \
    --projection-dir /home/vscode/speech-data-gen/data/split/heads_ref_300_fix_monolingual_bugtest \
    --index-root     /home/vscode/speech-data-gen/data/split/index_mono_bug_test \
    --num-workers 32 --num-gpus 1 --num-retrieval-actors 4 --batch-size 64 --phase both
```

Writes `.../retrieval/bias_<label>/` per label, and the retrieval logs to
`.../configs/retrieval/retrieval_log_bias_<label>.jsonl`. Index building is
skipped automatically when every label already has an index under `--index-root`.
Restrict the sweep with `--sizes base 5k 50k`.

Equivalently, without the wrapper:

```bash
poetry run python speechllm/evaluation/run_bias_list_experiment.py \
    --bias-lists-dir /home/vscode/speech-data-gen/data/split/bias_lists_multilingual_full_final \
    --test-input     "$TEST" \
    --projection-dir /home/vscode/speech-data-gen/data/split/heads_ref_300_fix_monolingual_bugtest \
    --base-config    speechllm/config/config.yaml \
    --index-root     /home/vscode/speech-data-gen/data/split/index_mono_bug_test \
    --eval-root      "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/retrieval" \
    --work-dir       "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/configs/retrieval" \
    --model "$MODEL" --skip-index \
    --num-workers 32 --num-gpus 1 --num-retrieval-actors 4 --batch-size 64 --phase both
```

### 4b. Retrieval with phoneme bias

Requires 4a to have run, because it replays its retrieval logs:

```bash
poetry run python speechllm/evaluation/run_all_experiments.py \
    --experiments context_phoneme_retrieval \
    --model "$MODEL" \
    --base-config speechllm/config/config.yaml \
    --test-input "$TEST" \
    --eval-root "$EVAL_ROOT" \
    --num-workers 32 --num-gpus 1 --batch-size 64 --phase both
```

Writes `.../context_phoneme/retrieval/bias_<label>/`, next to the live retrieval
run each replay derives from. Equivalently:

```bash
poetry run python speechllm/evaluation/run_phoneme_retrieval_experiment.py \
    --model "$MODEL" \
    --base-config speechllm/config/config.yaml \
    --test-input  "$TEST" \
    --eval-root   "$EVAL_ROOT" \
    --retrieval-log-dir "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/configs/retrieval" \
    --num-workers 32 --num-gpus 1 --batch-size 64 --phase both
```

### All four, plus statistics

```bash
poetry run python speechllm/evaluation/run_all_experiments.py \
    --model "$MODEL" \
    --base-config speechllm/config/config.yaml \
    --test-input "$TEST" \
    --eval-root  "$EVAL_ROOT" \
    --bias-lists-dir /home/vscode/speech-data-gen/data/split/bias_lists_multilingual_full_final \
    --projection-dir /home/vscode/speech-data-gen/data/split/heads_ref_300_fix_monolingual_bugtest \
    --index-root     /home/vscode/speech-data-gen/data/split/index_mono_bug_test \
    --num-workers 32 --num-gpus 1 --num-retrieval-actors 4 --batch-size 64 --phase both
```

Runs baseline, context, context_phoneme, retrieval, context_phoneme_retrieval, and
the statistics step in dependency order.

Add `--max-samples 50` to any of the above for a smoke test.

### run_all_experiments.py flags

| Flag | Description |
|------|-------------|
| `--model NAME` | speech LLM to evaluate; also written into every generated config |
| `--base-config PATH` | template config each per-experiment config is derived from |
| `--test-input PATH` | test split, file or directory |
| `--eval-root PATH` | results land under `<eval-root>/<model_tag>/<experiment>/` |
| `--experiments LIST` | subset of `baseline context context_phoneme retrieval context_phoneme_retrieval stats` |
| `--nwer-threshold F` | NE-WER cutoff selecting the entities injected in strategies 2 and 3 |
| `--bias-lists-dir PATH` | cached bias lists, one retrieval run per manifest label |
| `--sizes LIST` | subset of bias-list labels, e.g. `base 5k 50k` |
| `--projection-dir PATH` | projection heads; must match the heads the indexes were built with |
| `--index-root PATH` | per-label indexes under `<index-root>/bias_<label>/` |
| `--skip-index` | force-skip index building even when indexes are missing |
| `--num-retrieval-actors N` | GPU-resident SONAR/FAISS actors shared by the CPU decoding workers |
| `--num-workers N` | Ray decoding workers |
| `--num-gpus N` | GPUs made available to the run |
| `--batch-size N` | decoding batch size |
| `--max-samples N` | cap samples per experiment |
| `--phase {inference,evaluation,both}` | transcribe only, score only, or both |

## Running one decode directly

To drive a single decode without the wrapper, set the strategy in the config and
call the decoder. The relevant keys:

| Key | Description |
|-----|-------------|
| `evaluation.use_context` | inject a fixed entity list into the prompt |
| `evaluation.phoneme_prompt` | inject `entity: IPA` instead of the entity alone |
| `evaluation.evaluation_folder` | baseline results directory the entity list is derived from |
| `evaluation.nwer_threshold` | NE-WER cutoff for that derivation |
| `evaluation.no_json_output` | ask for plain-text transcripts instead of JSON |
| `retrieval.use_retrieval` | retrieve per utterance from the FAISS index |
| `retrieval.faiss_index_path` | index for this run |
| `retrieval.projection_dir` | projection heads, must match the index |
| `retrieval.top_k`, `retrieval.sonar.final_k` | candidates returned by the retriever |
| `retrieval.nprobe`, `index_factory`, `quantize` | FAISS search and construction settings |
| `retrieval.combine_weight` | build-time weight between the text and speech views of an entity |
| `retrieval.num_retrieval_actors` | size of the retrieval actor pool |
| `retrieval.retrieval_log_path` | where retrieved entities and scores are logged |

`use_context` and `use_retrieval` must not both be on. Context entities take
precedence in inference, so a retrieval run with `use_context` left on silently
never touches the index.

```bash
poetry run python speechllm/evaluation/run_ray_evaluation.py \
    --config speechllm/config/config.yaml \
    --input  /home/vscode/speech-data-gen/data/split/test \
    --output-dir /home/vscode/speech-data-gen/data/split/experiments/manual_run \
    --model "$MODEL" \
    --phase both \
    --num-workers 32 --num-gpus 1 --batch-size 64
```

| Flag | Description |
|------|-------------|
| `--config PATH` | config file |
| `--input PATH` | dataset JSONL or directory; for `--phase evaluation`, the transcription JSONL |
| `--output-dir PATH` | destination for `transcriptions*.jsonl` and `evaluation_results*.jsonl` |
| `--model NAME` | model override; the config's `speechllm.model` wins if set |
| `--phase {inference,evaluation,both}` | transcribe only, score only, or both |
| `--num-workers N`, `--num-gpus N`, `--batch-size N` | Ray resources and decoding batch size |
| `--max-samples N` | cap samples |

## Statistics

The `stats` experiment does all of this. Individually:

```bash
# one result folder
poetry run python speechllm/evaluation/calculate_folder_stats.py \
    --folder_path "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/baseline" \
    --output      "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/stats"

# every folder under a root
poetry run python -m speechllm.evaluation.calculate_all_folder_stats \
    --root_folder "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507" \
    --output      "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/stats"

# retrieval recall and similarity-threshold ROC
poetry run python speechllm/scripts/calculate_retrieval_accuracy.py \
    --retrieval-log-dir "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/configs/retrieval" \
    --test-input        "$TEST" \
    --output-dir        "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/stats/retrieval_accuracy"

# Markdown summary table across strategies
poetry run python speechllm/scripts/generate_stats_table.py \
    --stats-dir     "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/stats" \
    --retrieval-dir "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/stats/retrieval_accuracy" \
    --output        "$EVAL_ROOT/mistralai_Voxtral-Small-24B-2507/stats/stats_table.md"
```

Metrics are WER, NE-CER, and NE-EM (exact match on the entity span), per language
and aggregated.

## Rebuilding the retrieval assets

Only needed to change the retrieval condition; the reported results reuse the
prebuilt assets listed above.

```bash
# 1. bias lists: test entities first, then de/es/fr/it round-robin, English as fill
poetry run python speechllm/evaluation/build_multilingual_bias_lists.py \
    --split-root   /home/vscode/speech-data-gen/data/split \
    --entities-dir /home/vscode/speech-data-gen/data/entities \
    --out-dir      /home/vscode/speech-data-gen/data/split/bias_lists_new \
    --languages de es fr it \
    --sizes 5000 10000 50000 100000 200000 400000 600000

# 2. projection heads, contrastive with Optuna tuning
poetry run python speechllm/retrieval/train_contrastive.py \
    --cache-dir /home/vscode/speech-data-gen/data/split/embedding_cache \
    --out-dir   /home/vscode/speech-data-gen/data/split/heads_new \
    --tune --n-trials 30 --export-negs \
    --storage sqlite:////home/vscode/speech-data-gen/data/split/optuna.db \
    --study-name retrieval

# 3. FAISS index for one list
poetry run python speechllm/retrieval/build_sonar_index.py \
    --input  /home/vscode/speech-data-gen/data/split/bias_lists_new/bias_list_base.jsonl \
    --output /home/vscode/speech-data-gen/data/split/index_new/bias_base/sonar_faiss_index \
    --projection-dir /home/vscode/speech-data-gen/data/split/heads_new \
    --config speechllm/config/config.yaml
```

`run_bias_list_experiment.py` builds every label's index itself when they are
missing, so step 3 is only for one-off indexes. The heads used to build an index
must be the heads used to query it.

## Project layout

```
speech-model-evaluation/
├── speechllm/
│   ├── config/              # config.yaml + config_loader.py (${VAR} expansion)
│   ├── evaluation/          # decoding, the four strategies, WER/NE metrics, stats
│   ├── retrieval/           # SONAR retriever, FAISS index builder, contrastive training
│   ├── schema/schemas.py    # Pydantic contract for the dataset records
│   ├── scripts/             # retrieval accuracy, stats tables, figures
│   ├── speechllm_client/    # OpenAI-compatible speech LLM client
│   └── logger.py
├── tests/
├── pyproject.toml
└── pytest.ini
```

## Notes

- `retrieval.bias_mode` in `config.yaml` is vestigial and read by no code. Word
  versus phoneme retrieval bias is determined by which script runs, 4a or 4b.
- Several test modules reference APIs removed in earlier cleanups and currently
  fail or do not collect. They are stale, not regressions.
- Logs are written under `logs/`: `ray_inference.log`, `ray_evaluation.log`,
  `evaluation.log`.

## Author

Arunima Chaurasia (arunima.chaurasia@iais.fraunhofer.de)
