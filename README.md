# Speech Data Generation

Generates a multilingual speech dataset built around English named entities. For each
entity it selects a persona, runs a **Generator → Critic → Refiner** agent loop to
produce a natural sentence in a target language, generates IPA phonemes, and (in a
separate step) synthesizes audio with Qwen3-TTS — optionally voice-cloned. Text
generation is parallelised with Ray.

```
raw entities → clean → personas → [Generator→Critic→Refiner] + phonemes → JSONL datasets → audio
```

## Documentation

- **[USAGE.md](USAGE.md)** — install, configure, run the pipeline, generate audio,
  helper scripts, and the full `config.yaml` reference.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — module map, data flow, the agent loop, the
  Pydantic data contract, and external service dependencies.

## Quickstart

```bash
# 1. install (Python 3.12 + Poetry; needs espeak-ng on the system)
poetry install

# 2. run a small sequential generation pass
poetry run python -m speech_data_gen.data_gen.main \
    -c src/speech_data_gen/config/config.yaml \
    --sequential --max-entities 10 --max-personas 2

# 3. generate audio for the produced samples
poetry run python -m speech_data_gen.data_gen.process_intermediate_audio \
    --intermediate-dir data/generated_minimax/intermediate \
    --config src/speech_data_gen/config/config.yaml
```

See [USAGE.md](USAGE.md) for everything else.

## Project layout

```
speech-data-gen/
├── src/speech_data_gen/
│   ├── data_gen/         # pipeline: main, distributed, worker, multi_agents,
│   │                     # agents, audio_generator, phoneme_generator, …
│   ├── config/           # config_loader.py + config.yaml
│   ├── schema/schemas.py # Pydantic data models
│   └── scripts/          # dataset & audio utilities
├── tests/                # pytest suite
├── voice_clone_samples/  # per-language reference audio (de/es/fr/it)
├── ref_text.yaml         # reference-clip transcripts
├── index.html            # dataset & results explorer (see below)
├── survey.html           # listener evaluation survey (Formstr + HF audio)
├── ARCHITECTURE.md
├── USAGE.md
└── pyproject.toml
```

## Dataset & results explorer

`index.html` is a dependency-free page for demoing the corpus and the
contextual-biasing results: browse generated samples with their audio, personas,
IPA and judge verdicts; read model transcriptions against the reference with a
word-level diff; chart the bias-list-size sweep; and diff two decode conditions
on the same utterance.

```bash
poetry run python src/speech_data_gen/scripts/build_webapp_manifest.py
python3 -m http.server 8000
# open http://localhost:8000/index.html
```

The manifest step scans `data/split/` for splits, experiment conditions and
stats, and writes `webapp_manifest.json`. Re-run it whenever new experiments
land. The page must be **served**, not opened via `file://`, because it fetches
the JSONL and audio over HTTP; split files reach 634 MB, so records are streamed
and capped rather than loaded whole.

## Author

Arunima Chaurasia (arunima.chaurasia@iais.fraunhofer.de)
