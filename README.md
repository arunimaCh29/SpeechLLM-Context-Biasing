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
├── ARCHITECTURE.md
├── USAGE.md
└── pyproject.toml
```

## Author

Arunima Chaurasia (arunima.chaurasia@iais.fraunhofer.de)
