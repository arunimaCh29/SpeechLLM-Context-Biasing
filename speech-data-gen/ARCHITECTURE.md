# Architecture

This document describes how `speech-data-gen` is put together: the modules, how
data flows through the pipeline, and the external services each stage depends on.
For installation and commands, see [USAGE.md](USAGE.md).

## What it produces

A multilingual NER speech dataset built around **English named entities**. For each
`(entity, persona, target-language)` triple the pipeline writes one validated record
containing:

- a natural sentence in the target language that embeds the English entity verbatim,
- IPA phonemes for the entity,
- the full Generator → Critic → Refiner conversation history and judge scores,
- (optionally) paths to synthesized audio.

Records are emitted as per-sample intermediate JSON, then combined into per-language
JSONL datasets and one merged dataset.

## High-level data flow

```
raw entities (JSONL)
      │
      ▼
[1] entity_cleaner ──────► cleaned entities (JSONL)
      │                     lingua language filter • type-alias canonicalisation • dedup
      ▼
[2] persona_hub_loader ──► personas (cached JSON)
      │                     CAMEL-AI PersonaHub: seed roles → expand → deduplicate
      ▼
[3] distributed / worker  (per entity × persona-or-seed-role × target language)
      │
      ├─ multi_agents.run_multi_agent_loop
      │     Generator ─► Critic ─► Refiner   (loop until score ≥ min, or max iters)
      │        │            │          │
      │        └────────────┴──────────┴──► agents.call_agent_structured
      │                                        (Pydantic-validated LLM output)
      ├─ phoneme_generator   (espeak-ng / phonemizer → IPA)
      ├─ audio_generator      (Qwen3-TTS, optional voice cloning)  ← see note below
      └─ writes one intermediate JSON per accepted sample
      │
      ▼
[4] utils.combine_intermediate_by_language
      └─► data/<output_dir>/<lang>_en_dataset_<run_id>.jsonl  +  final_dataset.jsonl
```

> **Note on audio:** the inline audio call in `worker.process_single_sample` is present
> but **commented out**, so a pipeline run produces **text + phonemes + metadata** and
> writes empty audio paths. It was decoupled because the concurrency level of text
> generation did not match that of audio generation — the LLM text loop fans out far
> wider than the TTS server can keep up with, so running both in the same worker
> bottlenecked on audio. Audio is therefore generated as a **separate step** via
> `process_intermediate_audio.py`, which reads the intermediate JSON and fills in
> missing audio at its own concurrency. To make it part of the pipeline again, simply
> uncomment those lines in `worker.process_single_sample`. See
> [USAGE.md → Audio generation](USAGE.md#audio-generation).

## Module map

```
src/speech_data_gen/
├── config/
│   ├── config_loader.py   # Config wrapper + load_config() + ${ENV} resolution
│   └── config.yaml        # the single source of truth for a run
├── data_gen/
│   ├── main.py            # CLI entry point — orchestrates the 4 stages
│   ├── entity_cleaner.py  # [1] clean + language-filter + canonicalise entity types
│   ├── persona_hub_loader.py # [2] CAMEL PersonaHub personas (+ cache)
│   ├── model_factory.py   # builds CAMEL ModelBackends → vLLM OpenAI-compatible servers
│   ├── distributed.py     # [3] Ray WorkerActors, generation ledger, task fan-out
│   ├── worker.py          # [3] process_single_sample: one (entity, persona, lang)
│   ├── multi_agents.py    # [3] Generator → Critic → Refiner loop
│   ├── agents.py          # structured LLM calls + JSON/<think> recovery
│   ├── phoneme_generator.py  # IPA via phonemizer/espeak-ng
│   ├── audio_generator.py # Qwen3-TTS client (+ voice cloning)
│   ├── process_intermediate_audio.py  # generate missing audio for intermediate files
│   ├── text_sample.py, language_pair.py  # small data holders
│   └── utils.py           # read/write JSONL, run-id, combine-by-language
├── schema/schemas.py      # all Pydantic models (the data contract)
├── scripts/               # standalone dataset/audio utilities (see USAGE.md)
└── logger.py              # per-module file logging
```

## Stage detail

### [1] Entity cleaning — `entity_cleaner.clean_entities`
Reads `paths.raw_entities` (one JSON object per line). For each entity it:
- canonicalises `entity_type` against `entity_types.allowed` + `type_aliases`
  (rejects unknown types),
- strips quotes/control chars/whitespace,
- deduplicates case-insensitively,
- keeps only English entities using a **lingua** detector (ASCII-only technical
  terms like gene names are also accepted).

Writes the survivors to `paths.cleaned_entities` and logs a stats breakdown.

### [2] Personas — `persona_hub_loader.get_or_create_personas`
Uses **CAMEL-AI `PersonaHub`** driven by the generator model. The `personas.seed_roles`
in config provide a role, a rich description, and a `persona_hub_prompt`. Each seed is
turned into a base persona, optionally expanded (`persona_to_persona`), then the whole
set is deduplicated. Results are cached to `paths.persona_cache` and reused when
`pipeline.enable_caching` is true.

`personas.entity_type_mapping` links each entity type to a seed role so that, e.g.,
`DISEASE` entities are written by the *doctor* persona.

### [3] Generation — `distributed` + `worker` + `multi_agents`
- **`model_factory`** creates two CAMEL `ModelBackend`s pointing at OpenAI-compatible
  (vLLM) endpoints: a **generator** and a **judge**, configured under `models` and
  `secrets`.
- **`distributed.run_distributed_pipeline`** spins up Ray `WorkerActor`s (count from
  `ray.num_workers`); each actor keeps the models + an `AudioGenerator` loaded and
  processes tasks. Tasks are `(entity, persona, target-language)` tuples. A CSV
  **generation ledger** (`paths.generated_registry`) lets a re-run skip
  `(entity, language)` pairs already produced. `--sequential` (or `ray.enabled: false`)
  uses `run_sequential_pipeline` instead — same logic, single process, good for
  debugging.
- **`worker.process_single_sample`** runs the agent loop, applies the
  `pipeline.min_acceptable_score` gate, generates phonemes, builds a
  `SampleMetadata` record, and saves it as an intermediate JSON.
- **`multi_agents.run_multi_agent_loop`** is the core text loop:
  1. **Generator** writes the sentence (iteration 1),
  2. **Critic** (judge model) scores grammar, entity preservation, relevance, fluency,
  3. **Refiner** rewrites using the critic's feedback (iterations 2…N).

  It exits early once `overall_score ≥ min_acceptable_score`, otherwise stops at
  `pipeline.max_agent_iterations`. Every prompt comes from `prompts.*` in config; every
  LLM response is parsed into a Pydantic schema by `agents.call_agent_structured`
  (which also recovers JSON from reasoning models that emit `<think>…</think>` blocks).

### [4] Combine — `utils.combine_intermediate_by_language`
Merges the per-sample intermediate JSON files into one JSONL per target language plus
the merged `paths.output_dataset`.

## The data contract — `schema/schemas.py`

Pydantic models are used at every boundary, which is what keeps LLM output structured
and the dataset validated. The important ones:

| Model | Role |
|-------|------|
| `CleanedEntity`, `EntityType` | output of stage [1] |
| `PersonaInfo`, `PersonaSelection` | persona representation |
| `GeneratedSentence` | Generator output schema |
| `JudgeEvaluation` (+ `GrammarAnalysis`, `EntityAnalysis`, `SentenceAnalysis`) | Critic output schema |
| `RefinedSentence` | Refiner output schema |
| `PhonemeData` | IPA result |
| `ConversationStep`, `IntermediateResults` | per-iteration audit trail |
| `SampleMetadata` | the final per-sample dataset record |

## External dependencies

| Concern | Used for |
|---------|----------|
| **vLLM / OpenAI-compatible LLM servers** | generator + judge models (via CAMEL-AI) |
| **Qwen3-TTS server** | audio synthesis (+ voice cloning) |
| **Ray** | parallel generation across worker actors |
| **CAMEL-AI** | `PersonaHub` and model backends |
| **lingua** | English-language filtering of entities |
| **phonemizer + espeak-ng** | IPA phoneme generation |
| **Pydantic** | structured LLM output + dataset validation |

## Configuration is the control plane

Everything above is parameterised by a single `config.yaml`, loaded through
`config_loader.load_config` into a typed `Config` wrapper. `${VAR}` /
`${VAR:-default}` placeholders are resolved from the environment at load time, and all
referenced output directories are created automatically. The config is also what each
Ray actor is reconstructed from (`Config(config_dict)`), so a run is fully reproducible
from one file. See [USAGE.md → config.yaml reference](USAGE.md#configyaml-reference).
