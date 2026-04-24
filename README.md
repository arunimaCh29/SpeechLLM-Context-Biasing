# SpeechLLM Evaluation

This project provides a comprehensive framework for evaluating speech recognition models (specifically AudioFlamingo-3) using Word Error Rate (WER) metrics. It includes functionality for generating multilingual audio datasets with named entities, transcribing audio, and calculating evaluation metrics.

## Table of Contents

- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Data Folder Structure](#data-folder-structure)
- [Data Generation Pipeline (data_gen)](#data-generation-pipeline-data_gen)
  - [Multi-Agent Loop](#multi-agent-loop)
  - [Intermediate Audio Generation](#intermediate-audio-generation)
  - [File Usage](#file-usage)
- [Evaluation Pipeline](#evaluation-pipeline)
  - [Inference Transcription Generation](#inference-transcription-generation)
  - [Evaluation Generation](#evaluation-generation)
  - [File Usage](#file-usage-1)
- [Usage Guide](#usage-guide)
  - [Step 1: Generate Text Samples](#step-1-generate-text-samples)
  - [Step 2: Generate Audio Files](#step-2-generate-audio-files)
  - [Step 3: Evaluate WER](#step-3-evaluate-wer)
- [Running evaluate_wer.py](#running-evaluate_werpy)
- [Audio Dataset Generation](#audio-dataset-generation)
- [Text Folder Structure](#text-folder-structure)
- [Output Results](#output-results)

## Project Structure

```
speech-model-evaluation/
├── speechllm/                      # Main Python package
│   ├── config/                     # Configuration files
│   ├── data_gen/                   # Data generation pipeline
│   ├── evaluation/                 # Evaluation pipeline
│   ├── speechllm_client/           # Speech LLM client
│   ├── schema/                     # Data schemas
│   ├── scripts/                    # Utility scripts
│   ├── huggingface_login.py
│   └── logger.py
├── tests/                          # Test suite
├── data/                          # Generated data (created at runtime)
├── data_persona/                  # Persona-based data generation
├── voice_clone_samples/           # Reference audio for voice cloning
├── collected_entities/            # Entity collections for text generation
├── pyproject.toml                 # Poetry dependencies
├── pytest.ini                     # Pytest configuration
├── ref_text.yaml                  # Reference text for voice cloning
└── README.md
```

## Prerequisites

- Python 3.12.x
- Poetry (Python package manager)

- Access to the following services:
  - Qwen3-TTS server (for audio generation) - Deployed using vLLM
- SpeechLLM hosted via OpenAI compatible api.
- local openai/gpt-oss-20b
- Fhgenie API access for MiniMax-M2.5

## Installation

1. **Clone the repository** (if not already done)

2. **Install dependencies using Poetry**:
```bash
cd speech-model-evaluation
pyenv local 3.12.12
poetry env use $(pyenv which python)
poetry shell
poetry install
```

3. **Configure authentication**:
   - Add your HuggingFace token to `secret.txt` (required for AudioFlamingo-3/Voxtral models)
   - Export JUDGE_API_KEY environment variable for MiniMax access:
     ```bash
     export JUDGE_API_KEY=your_minimax_api_key
     ```
   - Configure API keys in `speechllm/config/config.yaml`

4. **Update configuration** in `speechllm/config/config.yaml`:
   - Update server URLs to match your local services
   - Update Context setting for biasing with phoneme or without it
   - Configure model names and API keys

## Configuration

The main configuration file is [`speechllm/config/config.yaml`](speechllm/config/config.yaml). Key settings include:

```yaml
# Server Configuration
secrets:
  generator_api_key: "EMPTY"
  generator_api_base: "http://localhost:8000/v1"
  judge_api_key: ${JUDGE_API_KEY:-}
  judge_api_base: "https://fhgenie.fraunhofer.de/v1"

# Model Configuration
models:
  generator:
    name: "openai/gpt-oss-20b"
    temperature: 0.8
    max_tokens: 16384
  judge:
    name: "MiniMaxAI/MiniMax-M2.5"
    temperature: 0.8
    max_tokens: 128000

# TTS Server Configuration
tts_server:
  base_url: "http://10.116.25.40:30610"
  model: "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
  speech_samples_dir: "data_persona/audio"

# SpeechLLM Configuration
speechllm:
  base_url: "http://10.116.25.40:32110/v1"
  model: "fixie-ai/ultravox-v0_6-qwen-3-32b"  # or other models
  temperature: 0.0
  max_tokens: 4168

# Language Configuration
languages:
  source: "en"
  targets: ["de", "it", "fr", "es"]
  language_pairs:
    - ["de", "en"]
    - ["it", "en"]
    - ["fr", "en"]
    - ["es", "en"]
```


## Data Folder Structure

The project uses a structured data organization with the main `data_persona/` directory:

```
data_persona/
├── generated/                     # Generated datasets
│   ├── de_*.jsonl/it_*jsonl....       # Final dataset with audio paths
│   └── intermediate/              # Intermediate processing files 
├── cache/personas.jsonl                       # Cleaned entity data
├── entities/                      # Raw entity collections
├── eval_results/                  # Latest evaluation results
│   ├── evaluation_results.jsonl       # Transcription results
│   └── transcription.jsonl   # WER evaluation results
├── eval_result_*/                 # Model-specific evaluation results
│   ├── eval_result_vox_24/        # Voxtral-24B results
│   ├── eval_result_ultra/         # Ultravox results
│   ├── eval_result_afml_*/        # AudioFlamingo results
│   └── eval_result_qwen3_*/       # Qwen3 results
└── stats/                         # Statistical 
```

### Generated Dataset (`data_persona/generated/`)

Contains the main dataset files with text samples and associated metadata:

```json
{
  "sample_id": "de_en_PERSON_0001",
  "text": "Mein Kollege John Smith arbeitet in Berlin.",
  "named_entity": "john smith",
  "entity_category": "PERSON",
  "language_1": "de",
  "language_2": "en",
  "full_text_audio_path": "data_persona/audio/de/sample_001.wav",
  "named_entity_audio_path": "data_persona/audio/de/entity_001.wav",
  "source_file": "entities/persons.jsonl",
  "phoneme": {
    "ipa": "dʒɒn smɪθ",
    "backend": "espeak",
    "language": "en-us",
    "original": "John Smith"
  },
  "persona": {
    "name": "Professional Colleague",
    "description": "A formal business professional who discusses work-related topics",
    "role": "Business Professional",
    "seed_role": "colleague"
  },
  "judge_evaluation": {
    "chain_of_thought": "The sentence correctly uses the English entity 'John Smith' in a German context. Grammar is correct with proper article 'Mein Kollege'. The entity is preserved exactly and appears naturally in the sentence.",
    "grammar_analysis": {
      "is_correct": true,
      "errors_found": [],
      "corrections": []
    },
    "entity_analysis": {
      "entity_is_english": true,
      "entity_present_in_text": true,
      "entity_preserved_exactly": true,
      "entity_context_appropriate": true
    },
    "sentence_analysis": {
      "fluency_score": 9,
      "naturalness_score": 8,
      "complexity_score": 5,
      "word_count": 6
    },
    "relevance_score": 9,
    "relevance_notes": "The sentence appropriately uses the PERSON entity in a professional work context",
    "improvement_suggestions": "Consider adding more context about the workplace for richer detail",
    "overall_score": 9
  },
  "generation_output": {
    "sentence": "Mein Kollege John Smith arbeitet in Berlin.",
    "entity_used": "John Smith",
    "target_language": "de",
    "persona_voice": "Professional colleague discussing work",
    "generation_reasoning": "Created a simple professional sentence that naturally incorporates the English name as a colleague reference in German"
  },
  "refinement_output": {
    "original_sentence": "John Smith arbeitet in Berlin.",
    "refined_sentence": "Mein Kollege John Smith arbeitet in Berlin.",
    "changes_made": ["Added possessive determiner 'Mein Kollege' for natural German phrasing"],
    "refinement_reasoning": "Added 'Mein Kollege' to make the sentence more natural in German while keeping the entity exactly as provided"
  },
  "intermediate": {
    "total_attempts": 2,
    "final_score": 9,
    "conversation_history": [
      {
        "iteration": 1,
        "step": "generation",
        "prompt": "Generate a German sentence containing the entity 'John Smith'...",
        "CoT": "Creating a sentence that naturally incorporates the English entity...",
        "raw_response": {"content": "John Smith arbeitet in Berlin."},
        "parsed_response": {
          "sentence": "John Smith arbeitet in Berlin.",
          "entity_used": "John Smith",
          "target_language": "de",
          "persona_voice": "Professional colleague",
          "generation_reasoning": "Simple sentence structure"
        }
      },
      {
        "iteration": 1,
        "step": "critique",
        "prompt": "Evaluate the sentence 'John Smith arbeitet in Berlin.'...",
        "CoT": "Analyzing grammar and naturalness...",
        "raw_response": {"content": "The sentence is grammatically correct but could be more natural..."},
        "parsed_response": {
          "grammar_analysis": {"is_correct": true, "errors_found": [], "corrections": []},
          "entity_analysis": {"entity_is_english": true, "entity_present_in_text": true, "entity_preserved_exactly": true, "entity_context_appropriate": true},
          "sentence_analysis": {"fluency_score": 7, "naturalness_score": 6, "complexity_score": 3, "word_count": 4},
          "relevance_score": 8,
          "relevance_notes": "Could be more natural",
          "improvement_suggestions": "Add 'Mein Kollege' for better German phrasing",
          "overall_score": 7
        }
      },
      {
        "iteration": 1,
        "step": "refinement",
        "prompt": "Refine the sentence based on feedback...",
        "CoT": "Applying improvements suggested by critic...",
        "raw_response": {"content": "Mein Kollege John Smith arbeitet in Berlin."},
        "parsed_response": {
          "original_sentence": "John Smith arbeitet in Berlin.",
          "refined_sentence": "Mein Kollege John Smith arbeitet in Berlin.",
          "changes_made": ["Added possessive determiner"],
          "refinement_reasoning": "Improved naturalness"
        }
      }
    ]
  }
}
```

### Audio Folder (`data_persona/audio/`)
Audio files are named with language, timestamps, starting 10 chars of the text.

### Evaluation Results (`data_persona/eval_results/`)

Contains the latest evaluation results:
- `transcriptions.jsonl` - Raw transcription results from SpeechLLM models
- `evaluation_results.jsonl` - WER and NE-WER calculations

Each line in the evaluation results JSONL file contains:

```json
{
  "sample_id": "de_en_PERSON_0001",
  "ground_truth": "Mein Kollege John Smith arbeitet in Berlin.",
  "predicted": "Mein Kollege John Smith arbeitet in Bonn.",
  "entity_category": "PERSON",
  "entity_lang_code": "en",
  "wer": 0.16666666666666666,
  "wer_measure": {
    "insertions": 0,
    "deletions": 0,
    "substitutions": 1,
    "hits": 5,
    "total": 6
  },
  "language_code": "de",
  "predicted_op": {
    "text": "Mein Kollege John Smith arbeitet in Bonn.",
    "language": "de"
  },
  "audio_path": "data_persona/audio/de/sample_001.wav",
  "audio_duration_ms": 2500.5,
  "phoneme": {
    "ipa": "dʒɒn smɪθ",
    "backend": "espeak",
    "language": "en-us",
    "original": "John Smith"
  },
  "persona": {
    "name": "Professional Colleague",
    "description": "A formal business professional who discusses work-related topics",
    "role": "Business Professional",
    "seed_role": "colleague"
  },
  "source_file": "generated/de_en_PERSON_0001.jsonl",
  "named_entity": "john smith",
  "ne_wer": {
    "word_wer": 0.0,
    "word_ins": 0,
    "word_del": 0,
    "word_sub": 0,
    "word_hits": 2,
    "ref_words": 2,
    "char_er": 0.0,
    "char_ins": 0,
    "char_del": 0,
    "char_sub": 0,
    "ref_chars": 9,
    "exact_match": true,
    "matched_span": "John Smith"
  },
  "error": null
}
```

**Field Descriptions:**
- `sample_id`: Unique identifier for the sample
- `ground_truth`: The original text that was generated
- `predicted`: The transcription result from the SpeechLLM model
- `entity_category`: Type of named entity (GENE, DISEASE, LOC, ORG, PERSON)
- `entity_lang_code`: Language code of the entity (always "en")
- `wer`: Word Error Rate (0.0 = perfect, 1.0 = completely wrong)
- `wer_measure`: Detailed breakdown of WER calculation
- `language_code`: Target language code of the audio
- `predicted_op`: Structured transcription output with detected language
- `audio_path`: Path to the audio file that was transcribed
- `audio_duration_ms`: Duration of the audio in milliseconds
- `phoneme`: IPA transcription and phonemizer details for the entity
- `persona`: Persona information used during generation
- `source_file`: Source file containing the original sample
- `named_entity`: The English entity (lowercased)
- `ne_wer`: Named Entity WER metrics:
  - `word_wer`: WER calculated only on the named entity words
  - `char_er`: Character-level error rate for the entity
  - `exact_match`: Whether the entity was transcribed exactly correctly
  - `matched_span`: The transcribed entity span
- `error`: Error message if transcription failed, null otherwise

### Model-Specific Results (`data_persona/eval_result_*/`)

Each model has its own results directory:
- `eval_result_vox_24/` - Voxtral-24B model results
- `eval_result_ultra/` - Ultravox model results
- `eval_result_afml_*/` - AudioFlamingo model variants
- `eval_result_qwen3_*/` - Qwen3 model results

Each contains subdirectories for different evaluation configurations:
- `*_cb/` - Context biasing enabled
- `*_ph/` - Phoneme-based processing
- `*_wojs/` - Without json output

## Data Generation Pipeline (data_gen)

The data generation pipeline creates synthetic multilingual NER (Named Entity Recognition) datasets with audio. It uses a multi-agent system with Ray for distributed processing.

### Pipeline Overview

```
1. Load Config → Clean Entities → Generate/Load Personas
2. Distributed Generation (Multi-Agent Loop + Phoneme + TTS)
3. Write Final JSONL Dataset with Pydantic-validated Records
```

### Multi-Agent Loop

The multi-agent loop is implemented in [`speechllm/data_gen/multi_agents.py`](speechllm/data_gen/multi_agents.py) and performs iterative text generation with quality control:

1. **Generator Agent**: Creates initial sentences containing named entities in the target language
2. **Critic Agent**: Evaluates the generated text for quality, fluency, and entity placement
3. **Refiner Agent**: Improves the text based on critic feedback

The loop runs for a configurable number of iterations (default: 3) and continues until a minimum acceptable score is reached. This ensures high-quality, natural-sounding sentences that properly incorporate named entities.

**Key Components:**
- [`speechllm/data_gen/agents.py`](speechllm/data_gen/agents.py): Agent execution with structured output
- [`speechllm/data_gen/persona_hub_loader.py`](speechllm/data_gen/persona_hub_loader.py): Persona generation using CAMEL AI PersonaHub
- [`speechllm/data_gen/entity_cleaner.py`](speechllm/data_gen/entity_cleaner.py): Entity cleaning and filtering

### Intermediate Audio Generation

After the multi-agent loop generates text samples, the pipeline processes intermediate audio files using [`speechllm/data_gen/process_intermediate_audio.py`](speechllm/data_gen/process_intermediate_audio.py):

1. **Voice Cloning**: Uses reference audio from `voice_clone_samples/` to maintain consistent voice characteristics
2. **TTS Generation**: Converts text to speech using Qwen3-TTS
3. **Sidecar Updates**: Uses crash-safe sidecar files (`.updates.jsonl`) for resumable processing
4. **Merge**: Merges completed audio paths back into the original dataset

**Key Components:**
- [`speechllm/data_gen/audio_generator.py`](speechllm/data_gen/audio_generator.py): TTS audio generation
- [`speechllm/data_gen/phoneme_generator.py`](speechllm/data_gen/phoneme_generator.py): Phoneme-level processing
- [`speechllm/data_gen/worker.py`](speechllm/data_gen/worker.py): Worker for audio generation with voice cloning

### File Usage

| File | Purpose |
|------|---------|
| [`speechllm/data_gen/main.py`](speechllm/data_gen/main.py) | Main entry point for data generation pipeline |
| [`speechllm/data_gen/multi_agents.py`](speechllm/data_gen/multi_agents.py) | Multi-agent loop (Generator → Critic → Refiner) |
| [`speechllm/data_gen/agents.py`](speechllm/data_gen/agents.py) | Agent execution with structured output |
| [`speechllm/data_gen/distributed.py`](speechllm/data_gen/distributed.py) | Ray-based distributed processing |
| [`speechllm/data_gen/process_intermediate_audio.py`](speechllm/data_gen/process_intermediate_audio.py) | Intermediate audio generation |
| [`speechllm/data_gen/audio_generator.py`](speechllm/data_gen/audio_generator.py) | TTS audio generation |
| [`speechllm/data_gen/phoneme_generator.py`](speechllm/data_gen/phoneme_generator.py) | Phoneme processing |
| [`speechllm/data_gen/worker.py`](speechllm/data_gen/worker.py) | Worker for audio generation |
| [`speechllm/data_gen/entity_cleaner.py`](speechllm/data_gen/entity_cleaner.py) | Entity cleaning |
| [`speechllm/data_gen/persona_hub_loader.py`](speechllm/data_gen/persona_hub_loader.py) | Persona generation |
| [`speechllm/data_gen/language_pair.py`](speechllm/data_gen/language_pair.py) | Language pair configuration |
| [`speechllm/data_gen/text_sample.py`](speechllm/data_gen/text_sample.py) | Text sample data model |

### Running Data Generation

```bash
# Full pipeline with Ray distributed processing
python -m speechllm.data_gen.main --config speechllm/config/config.yaml

# Sequential processing (no Ray)
python -m speechllm.data_gen.main --config speechllm/config/config.yaml --sequential

# Skip entity cleaning (use existing cleaned entities)
python -m speechllm.data_gen.main --config speechllm/config/config.yaml --skip-cleaning

# Process intermediate audio (generate full text audio for existing samples)
python -m speechllm.data_gen.process_intermediate_audio \
    --intermediate-dir generated/intermediate \
    --config-path speechllm/config/config.yaml
```

## Evaluation Pipeline

The evaluation pipeline transcribes audio using SpeechLLM (AudioFlamingo-3) and calculates WER (Word Error Rate) and NE-WER (Named Entity WER) metrics using Ray for parallel processing.

### Pipeline Overview

```
1. Load Audio Samples from JSONL Dataset
2. Ray-based Parallel Transcription (Inference)
3. WER/NE-WER Evaluation
4. Save Results to JSONL
```

### Inference Transcription Generation

The inference phase uses Ray actors for parallel audio transcription:

1. **TranscriptionActor**: Maintains persistent SpeechLLM client for efficient GPU utilization
2. **RayInferenceEngine**: Manages actor pool and distributes work across GPUs
3. **Context Prompts**: Optional context-based prompting for improved NER

**Key Components:**
- [`speechllm/evaluation/ray_inference.py`](speechllm/evaluation/ray_inference.py): Ray-based parallel transcription
- [`speechllm/speechllm_client/speechllm_client.py`](speechllm/speechllm_client/speechllm_client.py): AudioFlamingo-3 client
- [`speechllm/evaluation/jsonl_dataset.py`](speechllm/evaluation/jsonl_dataset.py): JSONL dataset loading

### Evaluation Generation

The evaluation phase calculates WER and NE-WER metrics:

1. **WEREvaluator**: Calculates standard WER using Levenshtein distance
2. **NE-WER Evaluator**: Calculates Named Entity-specific WER
3. **RayEvaluationEngine**: Parallel evaluation across samples

**Key Components:**
- [`speechllm/evaluation/ray_evaluation.py`](speechllm/evaluation/ray_evaluation.py): Ray-based WER evaluation
- [`speechllm/evaluation/wer_ne.py`](speechllm/evaluation/wer_ne.py): Named Entity WER calculation
- [`speechllm/evaluation/evaluate_wer.py`](speechllm/evaluation/evaluate_wer.py): Legacy WER evaluation

### File Usage

| File | Purpose |
|------|---------|
| [`speechllm/evaluation/run_ray_evaluation.py`](speechllm/evaluation/run_ray_evaluation.py) | Main entry point for evaluation pipeline |
| [`speechllm/evaluation/ray_inference.py`](speechllm/evaluation/ray_inference.py) | Ray-based parallel transcription |
| [`speechllm/evaluation/ray_evaluation.py`](speechllm/evaluation/ray_evaluation.py) | Ray-based WER evaluation |
| [`speechllm/evaluation/wer_ne.py`](speechllm/evaluation/wer_ne.py) | Named Entity WER calculation |
| [`speechllm/evaluation/jsonl_dataset.py`](speechllm/evaluation/jsonl_dataset.py) | JSONL dataset loading |
| [`speechllm/speechllm_client/speechllm_client.py`](speechllm/speechllm_client/speechllm_client.py) | AudioFlamingo-3 client |

### Running Evaluation

```bash
# Run both inference and evaluation phases
python -m speechllm.evaluation.run_ray_evaluation \
    --input data_persona/generated/final_dataset.jsonl \
    --output-dir data_persona/eval_results \
    --phase both \
    --num-workers 4

# Run inference only (transcription)
python -m speechllm.evaluation.run_ray_evaluation \
    --input data_persona/generated/final_dataset.jsonl \
    --output-dir data_persona/eval_results \
    --phase inference \
    --num-workers 4

# Run evaluation only (WER calculation)
python -m speechllm.evaluation.run_ray_evaluation \
    --input data_persona/eval_results/transcriptions.jsonl \
    --output-dir data_persona/eval_results \
    --phase evaluation \
    --num-workers 4
```
 |

## Usage Guide

### Step 1: Generate Text Samples

Generate text samples with named entities using the data generation pipeline:

```bash
cd speech-model-evaluation
#Run vLLM oss server
 vllm serve openai/gpt-oss-20b --port 8000 --gpu-memory-utilization 0.7 --host 0.0.0.0 --max-num-seqs 64             --max-num-batched-tokens 8192 \

# Generate text samples using the new data generation pipeline
poetry run python speechllm/data_gen/main.py --config speechllm/config/config.yaml --max-entities 1000 --max-personas 12


```

The text samples are saved to `data_persona/generated/` in JSONL format.

### Step 2: Generate Audio Files

Generate audio files from text samples using Qwen3-TTS:

```bash
cd speech-model-evaluation

# Generate audio using the new data generation pipeline (includes audio generation)
python -m speechllm.data_gen.main --config speechllm/config/config.yaml

# Process intermediate audio separately if needed
python -m speechllm.data_gen.process_intermediate_audio \
    --intermediate-dir generated/intermediate \
    --config-path speechllm/config/config.yaml
```

This will:
1. Read JSONL files from `data_persona/generated/`
2. Generate audio for each text sample using Qwen3-TTS
3. Save audio files to `data_persona/audio/`
4. Create metadata files with audio paths

**Voice Cloning**: The system supports voice cloning using reference audio files from `voice_clone_samples/`.

### Step 3: Evaluate WER

Run the evaluation pipeline to transcribe audio and calculate error rates:

```bash
cd speech-model-evaluation

# Run full evaluation pipeline (inference + WER calculation)
python -m speechllm.evaluation.run_ray_evaluation \
    --input data_persona/generated/final_dataset.jsonl \
    --output-dir data_persona/eval_results \
    --phase both \
    --num-workers 4

# Legacy evaluation method (if needed)
python -m speechllm.evaluate_wer --config speechllm/config/config.yaml
```

## Running evaluate_wer.py

The [`evaluate_wer.py`](speechllm/evaluate_wer.py) script is the main evaluation entry point. It performs the following steps:

1. **Load Configuration**: Reads settings from `config.yaml`
2. **Initialize Components**:
   - [`AudioDataset`](speechllm/audio_dataset.py): Loads audio samples from metadata
   - [`SpeechLLMClient`](speechllm/speechllm_client.py): Connects to AudioFlamingo-3 model
   - [`WEREvaluator`](speechllm/wer_evaluator.py): Calculates WER metrics
3. **Evaluate Dataset**: Transcribes each audio sample and calculates WER
4. **Save Results**: Writes evaluation results to JSONL file

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--config` | `speechllm/config/config.yaml` | Path to configuration file |
| `--input` | Required | Input JSONL dataset file |
| `--output-dir` | Required | Output directory for results |
| `--phase` | `both` | Phase to run: `inference`, `evaluation`, or `both` |
| `--num-workers` | `4` | Number of Ray workers |
| `--model` | From config | Model name to use |

### Example Usage

```bash
# Full evaluation pipeline
python -m speechllm.evaluation.poetry run python speechllm/evaluation/run_ray_evaluation.py --config speechllm/config/config.yaml --num-workers 8 --phase both --output-dir data_persona/eval_result_afml_ph --input data_persona/generated

# Inference only
python -m speechllm.evaluation.run_ray_evaluation \
    --input data_persona/generated/final_dataset.jsonl \
    --output-dir data_persona/eval_results \
    --phase inference \
    --num-workers 4

# Evaluation only (WER calculation)
python -m speechllm.evaluation.run_ray_evaluation \
    --input data_persona/eval_results/transcriptions.jsonl \
    --output-dir data_persona/eval_results \
    --phase evaluation \
    --num-workers 4

    # calculate stats
     poetry run python speechllm/evaluation/calculate_folder_stats.py --folder_path data_persona/eval_result_afml_ph  --output data_persona/stats 
```

## Audio Dataset Generation

The [`AudioDataset`](speechllm/audio_dataset.py) class handles audio generation with the following features:

### Key Features

1. **JSONL Processing**: Reads text samples from `data/text/*.jsonl` files
2. **Language Pair Support**: Automatically detects and processes language pairs
3. **Voice Cloning**: Optional voice cloning using reference audio
4. **Metadata Generation**: Creates metadata files for each language pair

### Audio Generation Flow

```
1. Load text samples from data/text/*.jsonl
   ↓
2. For each sample, find matching language pair
   ↓
3. Generate audio using AudioGenerator:
   - Full text audio (main language)
   - Named entity audio (entity language)
   ↓
4. Save audio to data/audio/
   ↓
5. Create metadata entry in data/metadata/metadata_{lang_pair}.jsonl
```

### Voice Cloning Configuration

Voice cloning is enabled by default. Configure reference audio in [`ref_text.yaml`](ref_text.yaml):

```yaml
voice_clone:
  - id: "german_ottawa.wav"
    text: "Dies ist ein Beispieltext für die Stimmenklonung."
  - id: "es_audio1.wav"
    text: "Este es un texto de ejemplo para la clonación de voz."
```

Reference audio files should be placed in `voice_clone_samples/{language_code}/`.

### Disabling Voice Cloning

To disable voice cloning, set `use_voice_cloning: False` in `config.yaml`
Pass `generate_audio=False` when creating the AudioDataset to avoid generating the audio files for the text

```python
dataset = AudioDataset(config_path='config.yaml', generate_audio=False)
```

### JSONL Format

Each line in the JSONL file contains:

```json
{
  "text": "The company Google was founded by Larry Page and Sergey Brin.",
  "named_entity": "Google",
  "entity_category": "ORGANIZATION",
  "language_1": "en",
  "language_2": "de"
}
```

## Troubleshooting

### Common Issues

1. **Audio file not found**: Ensure `data_persona/generated/` contains JSONL files before running audio generation
2. **HuggingFace authentication error**: Verify `secret.txt` contains a valid token
3. **TTS API connection failed**: Check `tts_server.base_url` in `speechllm/config/config.yaml`
4. **No language pair found**: Verify language codes in configuration match your data
5. **Ray cluster issues**: Ensure Ray is properly initialized for distributed processing

### Logs

All components write logs to the `logs/` directory:
- `evaluation.log` - WER evaluation logs
- `data_generation.log` - Data generation logs
- `audio_generator.log` - Audio generation logs
- `ray_inference.log` - Ray inference logs
- `ray_evaluation.log` - Ray evaluation logs

### System Dependencies

Install espeak for phoneme processing:
```bash
sudo apt-get install espeak
```

## Key Features

- **Multi-agent text generation** with quality control loops
- **Ray-based distributed processing** for scalable audio generation and evaluation
- **Named Entity Recognition (NER)** focused evaluation with NE-WER metrics
- **Voice cloning support** for consistent audio generation
- **Multi-language support** (German, Italian, French, Spanish, English)
- **Flexible configuration** system supporting multiple model providers