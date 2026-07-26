# Usage

How to install, configure, run the generation pipeline, generate audio, and use the
helper scripts. For how the system is built, see [ARCHITECTURE.md](ARCHITECTURE.md).

## Requirements

- **Python 3.12** (`>=3.12,<3.13`)
- **[Poetry](https://python-poetry.org/)** for dependency management
- **espeak-ng** system package — required by `phonemizer` for IPA generation:
  `sudo apt-get install espeak-ng`
- Network access to the services configured in `config.yaml`:
  - an OpenAI-compatible **generator** LLM endpoint (e.g. a local vLLM server),
  - an OpenAI-compatible **judge** LLM endpoint,
  - a **Qwen3-TTS** server (only needed for audio generation).

## Install

```bash
cd speech-data-gen
poetry install
```

This creates a virtualenv and installs the package (editable) plus all dependencies.
Run everything with `poetry run …` (or `poetry shell` first).

## Configure

The whole run is driven by one YAML file, shipped at
`src/speech_data_gen/config/config.yaml`. Point at it with `--config <path>`, or set
the `CONFIG_PATH` environment variable (used as the default when `--config` is omitted).

`${VAR}` / `${VAR:-default}` placeholders in the YAML are resolved from the environment
at load time. The only secret wired this way today:

| Variable | Used for |
|----------|----------|
| `JUDGE_API_KEY` | injected into `secrets.judge_api_key` via `${JUDGE_API_KEY:-}` |
| `CONFIG_PATH`   | default config path when `--config` is omitted |

See the [config.yaml reference](#configyaml-reference) below for every section.

## Input data

Provide raw entities as JSONL at `paths.raw_entities`, one object per line:

```json
{"entity": "BRCA1", "entity_type": "GENE", "corpus": "BC2GM"}
```

`entity_type` is normalised to one of `entity_types.allowed`; non-English, empty, and
duplicate entities are dropped during cleaning. (Need a corpus? `scripts/entity_coll.py`
extracts entities from biomedical NER datasets into this format.)

## Run the pipeline

```bash
poetry run python -m speech_data_gen.data_gen.main \
    --config src/speech_data_gen/config/config.yaml
```

| Option | Description |
|--------|-------------|
| `--config`, `-c PATH` | config file (default `config/config.yaml`) |
| `--skip-cleaning` | reuse existing `paths.cleaned_entities` instead of re-cleaning |
| `--sequential` | disable Ray; run generation in one process (best for debugging) |
| `--max-entities N` | randomly sample at most N entities |
| `--max-personas N` | use at most N personas |

Small debug run — sequential and capped:

```bash
poetry run python -m speech_data_gen.data_gen.main \
    -c src/speech_data_gen/config/config.yaml \
    --sequential --max-entities 10 --max-personas 2
```

### What a run does

1. **Clean** entities (`entity_cleaner`) → `paths.cleaned_entities`.
2. **Personas** (`persona_hub_loader`) → cached at `paths.persona_cache`.
3. **Generate** per `(entity, persona, target-language)` via the Generator → Critic →
   Refiner loop (`multi_agents`), gated by `pipeline.min_acceptable_score`; phonemes
   are added and each accepted sample is written to `paths.intermediate_dir`.
4. **Combine** intermediate files into datasets.

### Output

- `paths.output_dataset` — combined dataset (e.g. `final_dataset.jsonl`)
- `paths.output_dir/<lang>_en_dataset_<run_id>.jsonl` — one file per target language
- `paths.intermediate_dir/…` — per-sample JSON (the source for audio generation)

> The main pipeline currently writes **empty audio paths** — audio is produced in a
> separate step (next section). The inline audio call in `worker.process_single_sample`
> is present but commented out: it was decoupled because the text-generation concurrency
> far exceeds what the TTS server can sustain, so running both in the same worker
> bottlenecked on audio. To generate audio as part of the pipeline run instead, uncomment
> those lines in `worker.process_single_sample`.

### Resuming / incremental runs

If `paths.generated_registry` (a CSV ledger of produced `(entity, language)` pairs)
exists, the distributed run skips pairs already in it. Build/refresh that ledger from
existing intermediates with:

```bash
poetry run python -m speech_data_gen.scripts.record_generated_entities \
    --intermediate-dir data/generated_minimax/intermediate \
    --out data/processed/generated_entities.csv
```

## Audio generation

Audio is synthesized against the **Qwen3-TTS** server configured under `tts_server`,
with optional voice cloning. The supported entry point reads the intermediate JSON from
a pipeline run and fills in any **missing** audio:

```bash
poetry run python -m speech_data_gen.data_gen.process_intermediate_audio \
    --intermediate-dir data/generated_minimax/intermediate \
    --config src/speech_data_gen/config/config.yaml
```

| Option | Description |
|--------|-------------|
| `--intermediate-dir PATH` | directory of intermediate sample JSON files |
| `--config PATH` | config file |
| `--dry-run` | report what would happen; make no changes |
| `--max-samples N` | process at most N files |
| `--workers N` | concurrent worker threads (default 8) |

### Voice cloning

When `voice_cloning.enabled: true`, audio generation conditions TTS on a reference clip
chosen for the target language:

- Place reference clips in `dataset.voice_clone_samples/<lang>/` (`.wav`, `.mp3`,
  `.flac`).
- Map each clip filename to its transcript in `dataset.ref_text_samples`
  (`ref_text.yaml`):

  ```yaml
  voice_clone:
    - id: "german_ottawa.wav"
      text: "ottawa ist kanadas bezaubernde zweisprachige hauptstadt …"
  ```

Reference clips for `de`, `es`, `fr`, `it` ship under `voice_clone_samples/`. To fetch
more distinct-speaker clips from VoxPopuli:

```bash
poetry run python src/speech_data_gen/scripts/download_voxpopuli_samples.py --target 10
```

### Generating audio from Python

```python
from speech_data_gen.config import load_config
from speech_data_gen.data_gen import AudioGenerator, AudioGenerationRequest

config = load_config("src/speech_data_gen/config/config.yaml")
generator = AudioGenerator(config.raw, output_dir="out_audio")

path = generator.generate_audio(
    AudioGenerationRequest(text="Hallo Berlin", language="de")
)
print("wrote", path)
```

## Helper scripts

All live in `src/speech_data_gen/scripts/` and most run via
`python -m speech_data_gen.scripts.<name>`. The destructive ones default to a **dry run**
— pass `--apply` to actually change files.

### Building / recording datasets
| Script | Purpose |
|--------|---------|
| `entity_coll.py` | extract named entities from biomedical NER datasets into raw-entity JSONL |
| `entity_coll_multilingual.py` | extract DISEASE/DRUG/DISORDER (Mantra GSC) and PERSON/ORG/LOC (MSNER-nlp) entities into per-language raw-entity JSONL (de, es, fr) |
| `record_generated_entities.py` | build the `(entity, language)` CSV ledger from intermediate files |
| `merge_intermediate_files.py` | merge intermediate JSON into per-language JSONL datasets |
| `count_refinement.py` | report how many samples needed refinement (+ iteration histogram) |

### Audio QA & maintenance
| Script | Purpose |
|--------|---------|
| `check_long_audio.py` | list audio files longer than a threshold (header read only) |
| `plot_audio_durations.py` | plot the distribution of audio durations across a folder |
| `filter_audio_by_duration.py` | drop dataset entries whose audio is out-of-range (`--apply`) |
| `clear_audio_paths.py` | blank stale `data/audio[_trial]` paths in records (`--apply`) |
| `move_dataset_audio.py` | move referenced audio into one folder and rewrite paths (`--apply`) |
| `sort_audio_files.py` | build a `metadata.csv` (file, language, named_entity) for a folder |

### Sampling & publishing
| Script | Purpose |
|--------|---------|
| `sample_audio_subset.py` | sample N entries/language, copy audio, write a new `metadata.csv` |
| `download_voxpopuli_samples.py` | download per-language reference clips for voice cloning |
| `upload_huggingface.py` | upload an audio dataset folder to the Hugging Face Hub |

### Demo webapp
| Script | Purpose |
|--------|---------|
| `build_webapp_manifest.py` | scan splits, experiment conditions and stats into `webapp_manifest.json` for `index.html` |

```bash
poetry run python src/speech_data_gen/scripts/build_webapp_manifest.py
python3 -m http.server 8000   # then open http://localhost:8000/index.html
```

Options: `--root` to scan a checkout other than this one, `--out` to write the
manifest elsewhere, `--no-line-counts` to skip the `wc -l` pass over the split
files. The page reads data over HTTP, so it has to be served from the repo root
rather than opened as a local file.

Run any script with `--help` for its full option list.

## Development

```bash
poetry install            # runtime + dev dependencies
poetry run pytest         # test suite (tests/)
poetry run ruff check .   # lint
```

## config.yaml reference

| Section | Purpose |
|---------|---------|
| `secrets` | API keys / base URLs for the generator and judge LLMs |
| `models` | generator and judge model names + sampling params (`temperature`, `max_tokens`, `top_p`) |
| `tts_server` | Qwen3-TTS base URL, model, `task_type`, token limit, default `instructions` |
| `audio` | output audio format (e.g. `wav`) |
| `languages` | `source`, `targets`, `language_names`, voice mapping, `language_pairs` |
| `entity_types` | `allowed` types (`GENE, DISEASE, LOC, ORG, PERSON`) and `type_aliases` |
| `personas` | `entity_type_mapping` (type → seed role) and `seed_roles` (role, description, persona-hub prompt) |
| `prompts` | Generator / Critic / Refiner system + user prompt templates |
| `ray` | `enabled`, `num_cpus`, `num_workers`, `max_concurrent_tasks` |
| `pipeline` | `max_agent_iterations`, `min_acceptable_score`, `retry_on_low_score`, `batch_size`, `enable_caching`, `skip_existing_audio` |
| `paths` | input/output locations: `raw_entities`, `cleaned_entities`, `output_dir`, `audio_dir`, `persona_cache`, `output_dataset`, `intermediate_dir`, `generated_registry` |
| `voice_cloning` | master on/off switch for voice cloning |
| `dataset` | `voice_clone_samples` dir and `ref_text_samples` YAML |

### Tuning notes

- **Quality gate:** `pipeline.min_acceptable_score` (0–10) is the bar the Critic must
  clear; `pipeline.max_agent_iterations` caps how many Refiner rounds run before giving
  up. Higher score + more iterations = better text, more LLM calls.
- **Parallelism:** `ray.num_workers` / `ray.max_concurrent_tasks` control fan-out; the
  workers share one GPU via the vLLM server. Use `--sequential` to bypass Ray entirely.
- **Ray & multi-GPU:** Ray was chosen so generation can scale across **multiple GPUs**,
  passed at launch through Ray's own resource options (e.g. `ray start`/`ray.init`
  GPU resources). In practice this work only ran on a **single GPU**, so only the **CPU
  concurrency** side of Ray was exercised — many CPU workers fanning requests at one
  shared vLLM server. With more GPUs available, raise the GPU allocation and `num_workers`
  to spread the generator/judge load across them.
- **Generator vs. judge:** they are independent endpoints (`secrets.*_api_base`) and can
  be different models — the judge is typically the heavier/stronger model.
