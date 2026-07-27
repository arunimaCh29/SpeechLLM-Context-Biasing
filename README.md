# SpeechLLM-Context-Biasing

Monorepo for contextual biasing of speech LLMs on multilingual audio containing
English named entities. It holds two Poetry projects with disjoint
responsibilities, both retaining their complete original commit history:

| Directory | Responsibility |
|-----------|----------------|
| `speech-data-gen/` | dataset construction: entity collection, multi-agent text generation, phonemes, TTS audio |
| `speech-model-evaluation/` | decoding and evaluation: baseline, context biasing, retrieval-based biasing, WER / NE-CER / NE-EM statistics |
| `deployment-scripts/` | Kubernetes manifests with the vLLM commands that serve every model online |

The two are separate virtualenvs with no shared code and no import between them.
The only interface is on disk: `speech-data-gen` writes dataset JSONL and audio,
`speech-model-evaluation` reads them. Install and run each from its own directory;
there is no root-level Poetry project.

Each project's README carries the runnable commands and its own API-access notes:
`speech-data-gen/README.md` for the generation pipeline, and
`speech-model-evaluation/README.md` for the four biasing strategies (unbiased, word
bias, phoneme bias, and retrieval with word or phoneme bias).

```
speech-data-gen
  raw entities -> clean -> personas -> Generator/Critic/Refiner -> phonemes -> JSONL -> TTS audio
                                                                                          |
                                                                                    dataset splits
                                                                                          |
speech-model-evaluation                                                                    v
  bias lists -> SONAR index (+ projection heads) -> retrieval -> decoding -> WER / NE metrics
```

## Branches

Every branch of both source repositories is preserved under a prefix:

- `data-gen/*` — branches of the data-generation project
- `eval/*` — branches of the evaluation project

`main` is a subtree merge of `data-gen/main` and `eval/shallow-fusion` and is the
branch to use for the reported results. `eval/main` is an older (2026-03) state and
is kept for history only.

On `eval/*` and `data-gen/*` the respective project sits at the repository root,
whereas `main` nests both under subdirectories. Paths in this file assume `main`.

```bash
git switch main                    # both projects, shallow-fusion evaluation code
git switch data-gen/main           # data-generation project only
git switch eval/overlapping-window # segmentation study, evaluation project only
```

### `data-gen/main`

Authoritative state of the data-generation project, and the code that produced the
dataset splits under `data/split/`. It covers:

- entity collection from biomedical NER corpora (`entity_coll.py`) and from
  Mantra GSC / MSNER for de, es, fr (`entity_coll_multilingual.py`)
- the Generator -> Critic -> Refiner loop with a Critic score gate, parallelised
  with Ray
- IPA phoneme generation via `phonemizer` / espeak-ng
- Qwen3-TTS synthesis with per-language voice cloning, run as a step separate from
  text generation
- dataset maintenance and publishing scripts (duration filtering, subset sampling,
  Hugging Face upload)

Its content is what `speech-data-gen/` on `main` contains. Evaluation does not
depend on this code at runtime, only on its output JSONL and audio.

### `eval/shallow-fusion` (merged into `main`)

The retrieval-biasing line of work and the source of the final numbers. Retrieved
entities are fused into decoding by injecting them into the transcription prompt of
the speech LLM, so no model weights are modified. Relative to the earlier `eval`
branches it adds:

- `retrieval/train_contrastive.py` — contrastive training of the audio/text
  projection heads, with Optuna tuning and hard-negative mining
- `retrieval/build_sonar_index.py` — FAISS bias index over an entity list, using
  the SONAR text encoder and the trained heads
- `retrieval/phonetic_embedding_sonar.py` — SONAR speech/text retriever used at
  decoding time
- `evaluation/build_bias_lists.py`, `build_multilingual_bias_lists.py` — cached
  bias lists at fixed sizes (base, 5k, 10k, 50k, 100k, 200k), with the test
  entities always at the front and de/es/fr/it interleaved round-robin so that
  every prefix stays language-balanced
- `evaluation/run_bias_list_experiment.py` — bias-list-size scaling sweep, retrieval
  with word bias
- `evaluation/run_phoneme_retrieval_experiment.py` — replays the retrieval logs as
  phoneme biasing, retrieval with phoneme bias
- `evaluation/run_all_experiments.py` — the full suite for one model
  (baseline, context, context+phoneme, retrieval, phoneme retrieval)

### `eval/overlapping-window`

A separate, diverged experiment on how long audio is split before retrieval. It is
not merged into `main` and does not contain the bias-list or contrastive-training
scripts. Use it to reproduce the segmentation study:

- `retrieval/mel_pause_segmenter.py` — fixed-length overlapping-window
  segmentation, with an optional forced-alignment baseline
- `retrieval/phonetic_embedding_wav2vec.py` — wav2vec2 phonetic embedding as an
  alternative to the SONAR speech encoder

Config keys specific to this branch, under `retrieval`:

| Key | Description |
|-----|-------------|
| `use_segments` | segment the utterance before retrieval instead of embedding it whole |
| `segment_duration` | window length in seconds |
| `auto_segment_threshold` | utterance duration above which segmentation is applied |
| `mel_pause_segmenter.overlap_window_size` | window length used by the segmenter |
| `mel_pause_segmenter.overlap_duration` | overlap between consecutive windows, in seconds |
| `mel_pause_segmenter.baseline_forced_alignment` | use forced alignment instead of fixed windows, as the comparison baseline |
| `mel_pause_segmenter.alignment_device` | device for the alignment model |
| `mel_pause_segmenter.segment_stats_log` | destination for per-utterance segment statistics |
| `sonar.window_k` | candidates kept per window |
| `sonar.final_k` | candidates kept after merging windows |

## Prerequisites

- Python 3.12 (`>=3.12,<3.13`) and Poetry
- `espeak-ng` for IPA generation: `sudo apt-get install espeak-ng`
- A Qwen3-TTS server (data generation only)
- OpenAI-compatible endpoints for the generator LLM (local vLLM) and the judge LLM
- An OpenAI-compatible endpoint serving the speech LLM under evaluation
  (Voxtral, Ultravox, Qwen3-Omni, Audio Flamingo 3)
- `JUDGE_API_KEY` exported for the judge endpoint; a Hugging Face token in
  `secrets.txt` for gated model weights
- A CUDA GPU for SONAR retrieval and projection-head training

## Model deployment (`deployment-scripts/`)

Every model in this work was served online as an OpenAI-compatible endpoint, and
both projects only ever talk HTTP to those endpoints. `deployment-scripts/` holds
the Kubernetes manifests that ran them, each a `Job` that starts a vLLM server
plus a `NodePort` `Service` that exposes it. The `vllm serve` command line inside
each manifest is the record of how a model was actually served, including the
flags a given model needs.

| Manifest | Model served | Role | Port | GPUs |
|----------|--------------|------|------|------|
| `voxtral-job.yaml` | `mistralai/Voxtral-Small-24B-2507` | evaluated speech LLM | 8093 | 1 |
| `voxtral-3b.yaml` | `mistralai/Voxtral-Mini-3B-2507` | evaluated speech LLM | 8093 | 1 |
| `ultravox-job.yaml` | `fixie-ai/ultravox-v0_6-qwen-3-32b` | evaluated speech LLM | 8094 | 1 |
| `audio-flamingo3.yaml` | `nvidia/audio-flamingo-3-hf` | evaluated speech LLM | 8094 | 1 |
| `speechllm-client-job.yaml` | `Qwen/Qwen3-ASR-1.7B` | evaluated speech LLM | 8094 | 1 |
| `qwen3-omni-job.yaml` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` (`--omni`) | evaluated speech LLM | 8091 | 2 |
| `qwen3-tts-job.yaml` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | TTS for data generation | 8092 | 1 |
| `voxtraltts.yaml` | `k2-fsa/OmniVoice` | alternative TTS, used by `regen_split_audio.py` | 8092 | 1 |

`qwen3-omni-service.yml`, `qwen3-tts-service.yml`, and
`speechllm-client-service.yml` are the standalone `Service` objects for the jobs
whose manifest does not already bundle one.

Deploy one:

```bash
kubectl apply -f deployment-scripts/voxtral-job.yaml
kubectl apply -f deployment-scripts/qwen3-tts-job.yaml -f deployment-scripts/qwen3-tts-service.yml
kubectl logs -f job/speechllm-client-job     # wait for the vLLM server to come up
```

Then point the consuming project at the resulting address: `speechllm.base_url` in
`speech-model-evaluation/speechllm/config/config.yaml` for an evaluated model, or
`tts_server.base_url` in `speech-data-gen/src/speech_data_gen/config/config.yaml`
for TTS.

Two cluster-specific details to change before reuse: the manifests mount a
`persistentVolumeClaim` named `home-arunima` at `/data`, and they read the Hugging
Face token from a `Secret` named `hf-secret` under the key `token`. Create that
secret rather than putting a token in the manifest:

```bash
kubectl create secret generic hf-secret --from-literal=token=hf_...
```

Most manifests use an official `vllm/vllm-openai` image; the Omni and TTS models
need `vllm/vllm-omni`. Several install a vLLM nightly on container start, so the
served build is whatever was current at run time rather than a pinned version.

To serve a model locally instead, the same `vllm serve` line works directly:

```bash
vllm serve mistralai/Voxtral-Small-24B-2507 \
    --tokenizer_mode mistral --config_format mistral --load_format mistral \
    --max-num-seqs 128 --gpu-memory-utilization 0.9 \
    --host 0.0.0.0 --port 8093 --trust-remote-code
```

## speech-data-gen

```bash
cd speech-data-gen
poetry install
```

Full reference: `speech-data-gen/USAGE.md` (configuration, every helper script,
`config.yaml` section by section) and `ARCHITECTURE.md` (module map, data flow,
Pydantic contract).

Text generation:

```bash
poetry run python -m speech_data_gen.data_gen.main \
    --config src/speech_data_gen/config/config.yaml
```

| Flag | Description |
|------|-------------|
| `--config`, `-c PATH` | config file; falls back to `CONFIG_PATH` when omitted |
| `--skip-cleaning` | reuse `paths.cleaned_entities` instead of re-cleaning entities |
| `--sequential` | run in a single process without Ray |
| `--max-entities N` | randomly sample at most N entities |
| `--max-personas N` | use at most N personas |

Audio is generated in a separate step, because text-generation concurrency far
exceeds what the TTS server sustains:

```bash
poetry run python -m speech_data_gen.data_gen.process_intermediate_audio \
    --intermediate-dir data/generated_minimax/intermediate \
    --config src/speech_data_gen/config/config.yaml
```

| Flag | Description |
|------|-------------|
| `--intermediate-dir PATH` | directory of per-sample intermediate JSON |
| `--config PATH` | config file |
| `--dry-run` | report what would change, write nothing |
| `--max-samples N` | process at most N files |
| `--workers N` | concurrent TTS worker threads (default 8) |

Runs are resumable: `paths.generated_registry` is a CSV ledger of completed
`(entity, language)` pairs, and samples that already have audio are skipped.

Voice-cloning reference clips live in `voice_clone_samples/<lang>/`, with their
transcripts mapped by filename in `ref_text.yaml`.

## speech-model-evaluation

```bash
cd speech-model-evaluation
pyenv local 3.12.12
poetry env use $(pyenv which python)
poetry install
export JUDGE_API_KEY=...
```

Configuration is `speechllm/config/config.yaml`. The keys that select an
experiment:

| Key | Description |
|-----|-------------|
| `speechllm.model`, `speechllm.base_url` | speech LLM under evaluation and its endpoint |
| `evaluation.use_context` | inject a fixed entity list into the prompt (context biasing) |
| `evaluation.phoneme_prompt` | include IPA phonemes alongside the injected entities |
| `evaluation.no_json_output` | request plain-text transcripts instead of JSON |
| `evaluation.nwer_threshold` | baseline NE-WER above which an entity counts as hard and enters the context list |
| `retrieval.use_retrieval` | retrieve entities per utterance from the FAISS index instead of using a fixed list |
| `retrieval.faiss_index_path`, `retrieval.projection_dir` | bias index and trained projection heads |
| `retrieval.top_k`, `retrieval.sonar.final_k` | candidates returned by the retriever |
| `retrieval.nprobe`, `index_factory`, `quantize` | FAISS search and index-construction settings |
| `retrieval.combine_weight` | build-time weight between the text and speech views of an entity |
| `retrieval.num_retrieval_actors` | Ray actors holding the retriever, separate from the decoding actors |
| `retrieval.retrieval_log_path` | per-sample log of retrieved entities and scores |

`use_context` and `use_retrieval` are mutually exclusive in practice: retrieval
runs must have `use_context` off, otherwise decoding consumes the injected list
instead of the index.

### Decoding and scoring

```bash
poetry run python speechllm/evaluation/run_ray_evaluation.py \
    --config speechllm/config/config.yaml \
    --input data/split/test \
    --output-dir data_persona/eval_result_vox_retrieval \
    --phase both \
    --num-workers 8
```

| Flag | Description |
|------|-------------|
| `--config PATH` | config file |
| `--input PATH` | dataset JSONL or directory of them; for `--phase evaluation`, the transcription JSONL |
| `--output-dir PATH` | destination for `transcriptions*.jsonl` and `evaluation_results*.jsonl` |
| `--phase {inference,evaluation,both}` | transcribe only, score only, or both |
| `--num-workers N` | Ray decoding workers |

Aggregate one result folder:

```bash
poetry run python speechllm/evaluation/calculate_folder_stats.py \
    --folder_path data_persona/eval_result_vox_retrieval \
    --output data_persona/stats
```

Reported metrics are WER, NE-CER, and NE-EM (exact match on the entity span), per
language and aggregated.

### Retrieval components

Train the projection heads on cached embeddings:

```bash
poetry run python speechllm/retrieval/train_contrastive.py \
    --cache-dir  data/split/embedding_cache \
    --out-dir    data/split/heads_ref \
    --tune --n-trials 30 --export-negs \
    --storage sqlite:///data/split/optuna.db --study-name retrieval
```

| Flag | Description |
|------|-------------|
| `--cache-dir PATH` | precomputed SONAR speech/text embeddings |
| `--out-dir PATH` | destination for the trained heads |
| `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--temp` | optimisation settings and contrastive temperature |
| `--hard-neg-k N` | hard negatives mined per anchor |
| `--combine-weight W` | weight between the text and speech views |
| `--out-dim`, `--hidden`, `--num-layers`, `--dropout` | head architecture |
| `--warmup-ratio`, `--patience`, `--min-delta` | schedule and early stopping |
| `--tune`, `--n-trials N`, `--storage URL`, `--study-name NAME` | Optuna search over the above |
| `--export-negs`, `--export-only` | write the mined hard negatives; do only that and exit |
| `--retrain-best` | retrain on the best trial's hyperparameters |
| `--device`, `--seed` | device and random seed |

Build a bias index over an entity list:

```bash
poetry run python speechllm/retrieval/build_sonar_index.py \
    --input data/split/bias_lists/base.jsonl \
    --output data/split/index/sonar_faiss_index \
    --projection-dir data/split/heads_ref \
    --config speechllm/config/config.yaml
```

| Flag | Description |
|------|-------------|
| `--input PATH` | entity list or dataset JSONL |
| `--output PATH` | index path prefix |
| `--entity-column NAME` | field holding the entity string |
| `--projection-dir PATH` | trained heads used to project the embeddings |
| `--index-factory SPEC` | FAISS index type |
| `--no-quantize` | build an exact index instead of a product-quantised one |
| `--max-samples N` | index at most N entities |

Retrieval accuracy and similarity-threshold selection:

```bash
poetry run python speechllm/scripts/calculate_retrieval_accuracy.py \
    --retrieval-log-dir data/split/retrieval_log \
    --test-input        data/split/test \
    --output-dir        data_persona/stats
```

| Flag | Description |
|------|-------------|
| `--retrieval-log-dir PATH` | directory of `retrieval_log*.jsonl` written during decoding |
| `--test-input PATH` | test split providing the gold entity per `sample_id` |
| `--output-dir PATH` | destination for recall curves and the ROC plot |
| `--msner` | treat the input as the MSNER real-audio split |

### Experiment suites

Full suite for one model, in dependency order (baseline, then context and
context+phoneme built from the baseline's hard entities, then retrieval):

```bash
poetry run python speechllm/evaluation/run_all_experiments.py \
    --model           mistralai/Voxtral-Small-24B-2507 \
    --base-config     speechllm/config/config.yaml \
    --test-input      data/split/test \
    --eval-root       data_persona/eval_result_vox \
    --bias-lists-dir  data/split/bias_lists \
    --projection-dir  data/split/heads_ref \
    --index-root      data/split/index
```

| Flag | Description |
|------|-------------|
| `--model NAME` | speech LLM to evaluate, overriding the config |
| `--base-config PATH` | template config from which each per-experiment config is derived |
| `--test-input PATH` | test split |
| `--eval-root PATH` | parent directory; each experiment writes to its own subdirectory |
| `--experiments LIST` | subset of `baseline,context,context_phoneme,retrieval` |
| `--nwer-threshold F` | NE-WER cutoff selecting the entities injected in the context runs |
| `--bias-lists-dir PATH` | cached bias lists used by the retrieval runs |
| `--sizes LIST` | bias-list sizes to include |
| `--projection-dir PATH` | trained heads |
| `--index-root PATH` | where per-list indexes are written |
| `--skip-index` | reuse indexes already present under `--index-root` |
| `--num-workers`, `--num-gpus`, `--num-retrieval-actors`, `--batch-size` | Ray resource allocation |
| `--max-samples N` | cap samples per experiment, for smoke runs |
| `--phase {inference,evaluation,both}` | phase passed through to each run |

Bias-list-size scaling only:

```bash
poetry run python speechllm/evaluation/run_bias_list_experiment.py \
    --bias-lists-dir data/split/bias_lists \
    --test-input     data/split/test \
    --projection-dir data/split/heads_ref \
    --base-config    speechllm/config/config.yaml \
    --index-root     data/split/index \
    --eval-root      data_persona/eval_result_vox_sizes
```

Its flags match `run_all_experiments.py`, with `--work-dir PATH` for the generated
per-size configs, `--skip-decode` to build indexes without decoding, and
`--no-quantize` to build exact indexes.

Build the bias lists:

```bash
poetry run python speechllm/evaluation/build_multilingual_bias_lists.py \
    --split-root   data/split \
    --entities-dir data/entities \
    --out-dir      data/split/bias_lists \
    --languages de es fr it \
    --sizes 5000 10000 50000 100000 200000
```

| Flag | Description |
|------|-------------|
| `--split-root PATH` | dataset splits, source of the test entities |
| `--entities-dir PATH` | per-language entity files |
| `--out-dir PATH` | destination for the cached lists |
| `--languages LIST` | languages interleaved round-robin into each list |
| `--english-file PATH` | English fill pool |
| `--sizes LIST` | list sizes to emit |

Test entities are always included in full at the front of every list; the
de/es/fr/it entities are interleaved round-robin so each prefix stays
language-balanced, with English used as fill.

## Notes

- Bias lists, prebuilt indexes, and trained projection heads are produced once and
  reused across models. Regenerating them changes the retrieval condition and makes
  results incomparable with those already reported.
- Logs are written under `logs/` in each project (`data_generation.log`,
  `audio_generator.log`, `ray_inference.log`, `ray_evaluation.log`,
  `evaluation.log`).
- `speech-model-evaluation` retains `schema/schemas.py`, the Pydantic contract for
  the dataset records, because evaluation reads and validates the JSONL that
  `speech-data-gen` produces.

## Author

Arunima Chaurasia (arunima.chaurasia@iais.fraunhofer.de)
