# Speech Data Generation

Builds a multilingual speech dataset around English named entities. For each entity
it picks a persona, runs a Generator -> Critic -> Refiner agent loop to produce a
natural sentence in a target language (de, it, fr, es) that keeps the English
entity intact, generates IPA phonemes, and in a separate step synthesizes audio
with Qwen3-TTS, optionally voice-cloned. Text generation is parallelised with Ray.

```
raw entities -> clean -> personas -> [Generator -> Critic -> Refiner] + phonemes
             -> intermediate JSON -> per-language JSONL -> TTS audio -> train/val/test split
```

Evaluation of the resulting dataset is a separate project,
`speech-model-evaluation`. This one only produces data.

## Documentation

- **[USAGE.md](USAGE.md)** — the full `config.yaml` reference.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — module map, data flow, the agent loop,
  the Pydantic data contract.

## Services and API access

Three external services, all OpenAI-compatible HTTP endpoints:

| Service | Config section | Used for | Default in config |
|---------|----------------|----------|-------------------|
| generator LLM | `secrets.generator_*`, `models.generator` | writes and refines the sentences | `openai/gpt-oss-20b` at `http://localhost:8000/v1` |
| judge LLM | `secrets.judge_*`, `models.judge` | Critic scoring the sentences | `MiniMaxAI/MiniMax-M2.5` at `https://fhgenie.fraunhofer.de/v1` |
| TTS server | `tts_server` | synthesizes the audio | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` |

The dataset audio was synthesized with Qwen3-TTS. Its serving manifest is
`../deployment-scripts/qwen3-tts-job.yaml`; see the root README.

**Disclaimer.** No API keys are committed to this repository. `generator_api_key`
and `tts_server.api_key` are the literal string `EMPTY` because those services were
served locally by vLLM, which does not check the key. `judge_api_key` is read from
the environment and is empty unless you export it. The judge and TTS addresses in
`config.yaml` are internal Fraunhofer endpoints recorded from the runs that
produced the dataset; they will not resolve from outside that network. Anyone
reproducing this work must supply their own endpoints.

### Adding your API access

The judge key is the only secret wired through the environment. `config.yaml`
declares it as `judge_api_key: ${JUDGE_API_KEY:-}`, which `config_loader.py`
expands at load time, so export it before running:

```bash
export JUDGE_API_KEY=your_key_here
```

To use a hosted provider instead of the defaults, either edit
`src/speech_data_gen/config/config.yaml`:

```yaml
secrets:
  generator_api_key: "EMPTY"
  generator_api_base: "http://localhost:8000/v1"
  judge_api_key: ${JUDGE_API_KEY:-}
  judge_api_base: "https://your-judge-endpoint/v1"

models:
  generator:
    name: "openai/gpt-oss-20b"
  judge:
    name: "MiniMaxAI/MiniMax-M2.5"

tts_server:
  base_url: "http://your-tts-host:8092"
  api_key: "EMPTY"
  model: "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
```

or keep every value in the environment, since `${VAR}` and `${VAR:-default}` work
in any field:

```yaml
secrets:
  generator_api_key: ${GENERATOR_API_KEY:-EMPTY}
  generator_api_base: ${GENERATOR_API_BASE:-http://localhost:8000/v1}
  judge_api_key: ${JUDGE_API_KEY:-}
  judge_api_base: ${JUDGE_API_BASE:-https://fhgenie.fraunhofer.de/v1}
```

```bash
export GENERATOR_API_BASE=http://localhost:8000/v1
export JUDGE_API_BASE=https://your-judge-endpoint/v1
export JUDGE_API_KEY=...
```

`secrets.txt` is gitignored. Never commit a key.

The generator and judge are independent endpoints and are normally different
models, the judge being the stronger one. To serve the generator locally:

```bash
vllm serve openai/gpt-oss-20b \
    --port 8000 --host 0.0.0.0 \
    --gpu-memory-utilization 0.7 \
    --max-num-seqs 64 --max-num-batched-tokens 8192
```

## Install

```bash
cd /home/vscode/SpeechLLM-Context-Biasing/speech-data-gen
poetry install
```

Requires Python 3.12 (`>=3.12,<3.13`), Poetry, and `espeak-ng` for IPA generation:

```bash
sudo apt-get install espeak-ng
```

Point at the config with `-c/--config`, or export `CONFIG_PATH` to make it the
default:

```bash
export CONFIG_PATH=src/speech_data_gen/config/config.yaml
```

## Running the pipeline

All commands are run from
`/home/vscode/SpeechLLM-Context-Biasing/speech-data-gen`. Paths are the
`config.yaml` defaults, relative to that directory.

### 0. Smoke test first

Cheap, sequential, and enough to prove the generator and judge endpoints work
before committing to a full run:

```bash
export JUDGE_API_KEY=your_key_here

poetry run python -m speech_data_gen.data_gen.main \
    --config src/speech_data_gen/config/config.yaml \
    --sequential --max-entities 10 --max-personas 2
```

### 1. Collect raw entities

Writes raw-entity JSONL to `paths.raw_entities`
(`data/entities/named_entities.jsonl`), one object per line:

```json
{"entity": "BRCA1", "entity_type": "GENE", "corpus": "BC2GM"}
```

Both collectors take no command-line arguments and write to hardcoded paths under
`/home/vscode/speech-data-gen/data/entities_new/`. Edit `output_file` in the script
to change the destination, then point `paths.raw_entities` at the result.

English corpora, BC2GM and NCBI Disease plus the MELD sources, into
`named_entities.jsonl`:

```bash
poetry run python src/speech_data_gen/scripts/entity_coll.py
```

Multilingual entities per language (de, it, es, fr) from Mantra GSC, MSNER,
Universal NER, MultiCoNER v2, CANTEMIST, and German-LER, into
`entities_<lang>.jsonl`:

```bash
poetry run python src/speech_data_gen/scripts/entity_coll_multilingual.py
```

The license-restricted MELD datasets (CoNLL-2003, EBM-NLP, MIT-Movie) are fetched
through the separate `meld-data` CLI and are skipped with a warning when that
download fails.

Skip this step if you already have a raw-entity file.

### 2. Generate text

Cleaning, personas, the agent loop, phonemes, and dataset assembly in one run:

```bash
poetry run python -m speech_data_gen.data_gen.main \
    --config src/speech_data_gen/config/config.yaml
```

| Flag | Description |
|------|-------------|
| `--config`, `-c PATH` | config file; falls back to `CONFIG_PATH` when omitted |
| `--skip-cleaning` | reuse `paths.cleaned_entities` instead of re-cleaning |
| `--sequential` | run in one process without Ray, for debugging |
| `--max-entities N` | randomly sample at most N entities |
| `--max-personas N` | use at most N personas |

What it does:

1. Cleans entities to `paths.cleaned_entities` (`data/cleaned/cleaned_entities.jsonl`),
   normalising `entity_type` to `entity_types.allowed` and dropping non-English,
   empty, and duplicate entities.
2. Loads or builds personas, cached at `paths.persona_cache` (`data/cache/personas.json`).
3. For every `(entity, persona, target language)` runs Generator -> Critic ->
   Refiner, gated by `pipeline.min_acceptable_score` (9) and capped at
   `pipeline.max_agent_iterations` (3) refinement rounds. Adds IPA phonemes and
   writes each accepted sample to `paths.intermediate_dir`
   (`data/generated_minimax/intermediate`).
4. Combines the intermediates into `paths.output_dataset`
   (`data/generated_minimax/final_dataset.jsonl`) plus one file per target language
   under `paths.output_dir`.

Audio paths are left empty here. Audio is a separate step, because text-generation
concurrency far exceeds what the TTS server sustains; running both in one worker
bottlenecks on TTS.

### 3. Generate audio

Reads the intermediate JSON and fills in any missing audio:

```bash
poetry run python -m speech_data_gen.data_gen.process_intermediate_audio \
    --intermediate-dir data/generated_minimax/intermediate \
    --config src/speech_data_gen/config/config.yaml \
    --workers 8
```

| Flag | Description |
|------|-------------|
| `--intermediate-dir PATH` | directory of per-sample intermediate JSON |
| `--config PATH` | config file |
| `--dry-run` | report what would happen, write nothing |
| `--max-samples N` | process at most N files |
| `--workers N` | concurrent worker threads (default 8) |

Audio lands in `paths.audio_dir`. With `voice_cloning.enabled: true` each request
is conditioned on a reference clip for the target language, taken from
`dataset.voice_clone_samples` (`voice_clone_samples/<lang>/`) with transcripts
mapped by filename in `dataset.ref_text_samples` (`ref_text.yaml`):

```yaml
voice_clone:
  - id: "german_ottawa.wav"
    text: "ottawa ist kanadas bezaubernde zweisprachige hauptstadt ..."
```

Clips for de, es, fr, it ship in `voice_clone_samples/`.

### 4. Merge and record

Rebuild the per-language JSONL from intermediates:

```bash
poetry run python -m speech_data_gen.scripts.merge_intermediate_files \
    --intermediate-dir data/generated_minimax/intermediate \
    --output-dir       data/generated_minimax \
    --output-dataset   data/generated_minimax/final_dataset.jsonl
```

Refresh the resume ledger, a CSV of completed `(entity, language)` pairs at
`paths.generated_registry`. When it exists, a distributed run skips pairs already
in it:

```bash
poetry run python -m speech_data_gen.scripts.record_generated_entities \
    --intermediate-dir data/generated_minimax/intermediate \
    --out              data/processed/generated_entities.csv
```

### 5. Split into train / val / test

Produces the splits the evaluation project consumes as its `--input`:

```bash
poetry run python src/speech_data_gen/scripts/split_dataset.py \
    --input-dir data/generated_minimax \
    --out-dir   data/split \
    --ratios 0.8 0.1 0.1 \
    --seed 42
```

| Flag | Description |
|------|-------------|
| `--input-dir PATH` | folder of generated per-language JSONL |
| `--out-dir PATH` | destination; writes `train/`, `val/`, `test/` |
| `--pattern GLOB` | which files to include |
| `--ratios A B C` | train / val / test proportions |
| `--split-by FIELD` | field to group by, so a group never straddles two splits |
| `--seed N` | random seed |

## Generating audio from Python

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

## Configuration

Full key-by-key reference in [USAGE.md](USAGE.md). The sections that matter most:

| Section | Purpose |
|---------|---------|
| `secrets` | keys and base URLs for the generator and judge LLMs |
| `models` | generator and judge model names, `temperature`, `max_tokens`, `top_p` |
| `tts_server` | TTS base URL, model, `task_type`, token limit, `instructions` template |
| `languages` | `source`, `targets`, voice mapping, `language_pairs` |
| `entity_types` | `allowed` types (GENE, DISEASE, LOC, ORG, PERSON) and `type_aliases` |
| `personas` | entity-type to seed-role mapping and the persona-hub prompts |
| `prompts` | Generator / Critic / Refiner system and user templates |
| `pipeline` | `max_agent_iterations`, `min_acceptable_score`, `batch_size`, `skip_existing_audio` |
| `ray` | `enabled`, `num_cpus`, `num_workers`, `max_concurrent_tasks` |
| `paths` | every input and output location |
| `voice_cloning`, `dataset` | voice-cloning switch, reference clips, transcript map |

Tuning notes:

- **Quality gate.** `pipeline.min_acceptable_score` (0-10) is the bar the Critic
  must clear, `pipeline.max_agent_iterations` caps the Refiner rounds. Higher score
  and more iterations mean better text and more LLM calls.
- **Parallelism.** `ray.num_workers` and `ray.max_concurrent_tasks` set the fan-out
  against one shared vLLM server. `--sequential` bypasses Ray entirely.
- **Multi-GPU.** Ray was chosen so generation could scale across several GPUs via
  its own resource options, but this work only ran on one GPU, so only the CPU
  concurrency side was exercised. With more GPUs, raise the GPU allocation and
  `num_workers`.
- The remote judge is the latency bottleneck. The quality parameters are
  deliberate; lowering them for speed changes the dataset.

If you edit configs programmatically, use a `ruamel.yaml` round-trip. A
`yaml.safe_dump` mangles the prompt block scalars.

## Project layout

```
speech-data-gen/
├── src/speech_data_gen/
│   ├── data_gen/         # main, distributed, worker, multi_agents, agents,
│   │                     # audio_generator, phoneme_generator, ...
│   ├── config/           # config_loader.py + config.yaml
│   ├── schema/schemas.py # Pydantic data models
│   └── scripts/          # dataset, audio, and conversion utilities
├── tests/
├── voice_clone_samples/  # per-language reference audio (de/es/fr/it)
├── collected_entities/
├── ref_text.yaml         # reference-clip transcripts
├── ARCHITECTURE.md
├── USAGE.md
└── pyproject.toml
```

## Development

```bash
poetry install            # runtime + dev dependencies
poetry run pytest         # test suite
poetry run ruff check .   # lint
```

## Author

Arunima Chaurasia (arunima.chaurasia@iais.fraunhofer.de)
