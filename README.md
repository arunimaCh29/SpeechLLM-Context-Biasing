# Speech Data Generation

Generates a multilingual speech dataset built around English named entities. For each
entity it selects a persona, runs a Generator → Critic → Refiner agent loop to produce a
natural sentence in a target language, generates IPA phonemes, and synthesizes audio with
Qwen3-TTS (optionally voice-cloned). Generation is parallelised with Ray.

## Pipeline

1. **Clean entities** — read raw entities, keep valid English entities only (`lingua` language detection), canonicalise entity types, deduplicate.
2. **Personas** — load or generate personas via CAMEL-AI PersonaHub.
3. **Generate** — per (entity, persona, target language): multi-agent text loop → phonemes → TTS audio.
4. **Write** — a combined JSONL dataset plus one JSONL per target language.

## Requirements

- **Python 3.12** (`>=3.12,<3.13`)
- **[Poetry](https://python-poetry.org/)** for dependency management
- **espeak-ng** system package — required by `phonemizer` for IPA generation
  (`sudo apt-get install espeak-ng`)
- Network access to three services (configured in `config.yaml`):
  - an OpenAI-compatible **generator** LLM endpoint (e.g. a local vLLM server)
  - an OpenAI-compatible **judge** LLM endpoint
  - a **Qwen3-TTS** server

## Installation

```bash
cd speech-data-gen
poetry install
```

This creates a virtualenv and installs the package (editable) plus all dependencies.
Run commands inside the environment with `poetry run ...` (or `poetry shell` first).

## Configuration

The pipeline is driven entirely by a YAML config. Two are shipped under
`src/speech_data_gen/config/`:

- `config.yaml` — default
- `config-v.yaml` — a variant (different judge/TTS targets)

Select a config with `--config <path>` on the CLI, or set the `CONFIG_PATH` environment
variable (used as the default when no path is passed).

### Environment variables

| Variable | Used for |
|----------|----------|
| `JUDGE_API_KEY` | Injected into `secrets.judge_api_key` via `${JUDGE_API_KEY:-}` |
| `CONFIG_PATH` | Default config path when `--config` is omitted |

Any `${VAR}` or `${VAR:-default}` placeholder in the YAML is resolved from the environment
at load time.

### Key config sections

| Section | Purpose |
|---------|---------|
| `secrets` | API keys / base URLs for the generator and judge LLMs |
| `models` | Generator and judge model names + sampling params |
| `tts_server` | Qwen3-TTS base URL, model, task type, token limits |
| `audio` | Output audio format (e.g. `wav`) |
| `languages` | `source`, `targets`, language names, voice mapping, language pairs |
| `entity_types` | Allowed types (`GENE, DISEASE, LOC, ORG, PERSON`) and aliases |
| `personas` | Seed roles and entity-type → persona mapping |
| `prompts` | Generator / critic / refiner prompt templates |
| `pipeline` | Agent iterations, acceptable score, batch size, retries |
| `paths` | Input/output file and directory locations |
| `voice_cloning` | Master on/off switch for voice cloning |
| `dataset` | Voice-clone sample dir and reference-text YAML |

## Input data

Provide raw entities as JSONL at `paths.raw_entities`. One object per line:

```json
{"entity": "BRCA1", "entity_type": "GENE", "corpus": "BC2GM"}
```

`entity_type` is normalised to one of the allowed types; non-English, empty, and
duplicate entities are dropped during cleaning.

## Running the pipeline

```bash
poetry run python -m speech_data_gen.data_gen.main --config src/speech_data_gen/config/config.yaml
```

Options:

| Option | Description |
|--------|-------------|
| `--config`, `-c PATH` | Config file (default `config/config.yaml`) |
| `--skip-cleaning` | Reuse existing `paths.cleaned_entities` instead of re-cleaning |
| `--sequential` | Disable Ray; run generation sequentially (useful for debugging) |
| `--max-entities N` | Randomly sample at most N entities |
| `--max-personas N` | Use at most N personas |

A small debug run, sequential and capped:

```bash
poetry run python -m speech_data_gen.data_gen.main -c src/speech_data_gen/config/config.yaml \
    --sequential --max-entities 10 --max-personas 2
```

### Output

- `paths.output_dataset` — combined dataset (`final_dataset.jsonl`)
- `paths.output_dir/<lang>_en_dataset_<run_id>.jsonl` — one file per target language
- Audio written under `paths.audio_dir` / `tts_server.speech_samples_dir`

## Voice cloning

When `voice_cloning.enabled: true`, the worker picks a random reference clip for the
target language and conditions TTS on it.

- Place reference clips in `dataset.voice_clone_samples/<lang>/` (`.wav`, `.mp3`, `.flac`).
- Map each clip filename to its transcript in `dataset.ref_text_samples` (`ref_text.yaml`):

```yaml
voice_clone:
  - id: "german_ottawa.wav"
    text: "ottawa ist kanadas bezaubernde zweisprachige hauptstadt …"
```

Samples for `de`, `es`, `fr`, `it` ship with the repo under `voice_clone_samples/`.

## Re-generating missing audio

Generate audio for intermediate samples that don't yet have it (e.g. after a TTS outage),
or merge sidecar update files:

```bash
poetry run python -m speech_data_gen.data_gen.process_intermediate_audio \
    --intermediate-dir data_persona/generated/intermediate \
    --config src/speech_data_gen/config/config.yaml
```

Options:

| Option | Description |
|--------|-------------|
| `--intermediate-dir PATH` | Directory of intermediate JSONL files |
| `--config PATH` | Config file |
| `--dry-run` | Report what would happen; make no changes |
| `--max-samples N` | Process at most N samples per file |
| `--merge-only` | Only merge existing sidecar updates; generate no new audio |

## Library usage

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

## Project structure

```
speech-data-gen/
├── src/speech_data_gen/
│   ├── data_gen/            # pipeline: main, distributed, worker, agents,
│   │                        # multi_agents, audio_generator, phoneme_generator,
│   │                        # persona_hub_loader, entity_cleaner, …
│   ├── config/              # config_loader.py, config.yaml, config-v.yaml
│   └── schema/schemas.py    # Pydantic models
├── tests/                   # pytest suite
├── voice_clone_samples/     # per-language reference audio (de/es/fr/it)
├── ref_text.yaml            # reference-clip transcripts
└── pyproject.toml
```

## Development

```bash
poetry install          # install runtime + dev dependencies
poetry run pytest       # run the test suite
poetry run ruff check . # lint
```

## Author

Arunima Chaurasia (arunima.chaurasia@iais.fraunhofer.de)
