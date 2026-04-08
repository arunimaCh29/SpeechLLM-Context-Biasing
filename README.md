# SpeechLLM Evaluation

This project provides a comprehensive framework for evaluating speech recognition models (specifically AudioFlamingo-3) using Word Error Rate (WER) metrics. It includes functionality for generating multilingual audio datasets with named entities, transcribing audio, and calculating evaluation metrics.

## Table of Contents

- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Data Folder Structure](#data-folder-structure)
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
│   ├── __init__.py
│   ├── audio_dataset.py           # Audio dataset generation and management
│   ├── audio_generator.py         # Audio generation using Qwen3-TTS
│   ├── evaluate_wer.py            # Main evaluation script
│   ├── huggingface_login.py       # HuggingFace authentication
│   ├── language_pair.py           # Language pair configuration
│   ├── logger.py                  # Centralized logging
│   ├── speechllm_client.py        # AudioFlamingo-3 client
│   ├── text_generator.py          # Text generation using Camel AI
│   ├── text_sample.py             # Text sample data model
│   └── wer_evaluator.py           # WER calculation and evaluation
├── data/                          # Generated data (created at runtime)
│   ├── text/                      # Input text JSONL files
│   ├── audio/                     # Generated audio files
│   ├── metadata/                  # Audio metadata files
│   └── eval_result/               # Evaluation results
├── voice_clone_samples/           # Reference audio for voice cloning
│   ├── de/                        # German reference audio
│   ├── es/                        # Spanish reference audio
│   ├── fr/                        # French reference audio
│   └── it/                        # Italian reference audio
├── collected_entities/            # Entity collections for text generation
│   └── hotword_en.json
├── config.yaml                    # Main configuration file
├── ref_text.yaml                  # Reference text for voice cloning
├── secret.txt                     # HuggingFace API token
├── pyproject.toml                 # Poetry dependencies
└── README.md                      # This file
```

## Prerequisites

- Python 3.12.x
- Poetry (Python package manager)
- CUDA-enabled GPU (recommended for AudioFlamingo-3)
- Access to the following services:
  - Qwen3-TTS server (for audio generation) - We have used vllm for deploying the model and accessing it via API.(check vllm_script repo for the deployment files) 
  - AudioFlamingo-3 model (for transcription)
  - Camel AI / OpenAI-compatible API (for text generation)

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

3. **Configure HuggingFace authentication**:
   - Add your HuggingFace token to `secret.txt`
   - The token is required for accessing the AudioFlamingo-3 model

4. **Update configuration** in `config.yaml`:
   - Update server URLs to match your local services
   - Configure API keys if required

## Configuration

The main configuration file is [`config.yaml`](config.yaml). Key settings include:

```yaml
# Server Configuration
text_server:
  base_url: "http://0.0.0.0:8000/v1"      # Text generation server
  api_key: 'EMPTY'
  data_dir: 'data_samples'

tts_server:
  base_url: "http://10.116.25.40:30610"   # Qwen3-TTS server
  model: 'Qwen/Qwen3-TTS-12Hz-1.7B-Base'

# Dataset Configuration
dataset:
  output_dir: "data"
  voice_clone_samples: "voice_clone_samples"
  ref_text_samples: "ref_text.yaml"
  task_type: "Base"
  use_voice_cloning: True

# Language Configuration
languages:
  language_pairs:
    - ["es", "en"]  # Spanish-English
    - ["fr", "en"]  # French-English
    - ["de", "en"]  # German-English
    - ["it", "en"]  # Italian-English
```

## Data Folder Structure

The project uses a structured data organization:

```
data/
├── text/                          # Input text files (JSONL format)
│   ├── de_en_english_entities_300.jsonl    # German-English samples
│   ├── es_en_english_entities_300.jsonl  # Spanish-English samples, similary for other languages
├── audio/                         # Generated audio files
│   ├── 20240303_120000_de_hello_world.wav # text audio
│   ├── 20240303_120001_es_maria.wav        # named entity audio
│   └── ...
├── metadata/                      # Audio metadata (JSONL format)
│   ├── metadata_de_en.jsonl       # Metadata for de-en samples contains audio file path, ground truth, named entity
│   ├── metadata_es_en.jsonl       # Metadata for es-en samples
│   └── ...
└── eval_result/                   # Evaluation results
    └── results.jsonl              # WER evaluation results
```

### Text Folder (`data/text/`)

Contains JSONL files with text samples for audio generation. Each line is a JSON object with:

```json
{
  "text": "My friend María works as a doctor in Barcelona.",
  "named_entity": "María",
  "entity_category": "PERSON",
  "language_1": "es",
  "language_2": "en"
}
```

### Audio Folder (`data/audio/`)

Contains generated audio files in WAV format. Filenames include:
- Timestamp
- Language code
- First 30 characters of text (sanitized)

### Metadata Folder (`data/metadata/`)

Contains metadata JSONL files with information about each audio sample:
- Sample ID
- Text content
- Named entity
- Audio file paths
- Source file

## Usage Guide

### Step 1: Generate Text Samples

Generate text samples with named entities using Camel AI:

```bash
cd speech-model-evaluation

# Generate text samples for all language pairs and entity categories
poetry run python speechllm/text_generator

# Or with custom parameters
python -m speechllm.text_generator --json_path collected_entities/hotword_en.json \
    --sample_file_dir data/text \
    --samples_per_combination 100
```

The text samples are saved to `data/text/` in JSONL format.

### Step 2: Generate Audio Files

Generate audio files from text samples using Qwen3-TTS:

```bash
cd speech-model-evaluation

# Generate audio for all text files in data/text/
poetry run python speechllm/audio_dataset
```

This will:
1. Read JSONL files from `data/text/`
2. Generate audio for each text sample using Qwen3-TTS
3. Save audio files to `data/audio/`
4. Create metadata files in `data/metadata/`

**Voice Cloning**: The system supports voice cloning using reference audio files from `voice_clone_samples/`. Reference texts are configured in `ref_text.yaml`.

### Step 3: Evaluate WER

Run the WER evaluation script to transcribe audio and calculate error rates:

```bash
cd speech-model-evaluation

# Basic evaluation
poetry run python speechllm/evaluate_wer

# With custom output path
poetry run python speechllm/evaluate_wer --output data/eval_result/results.jsonl

# Context biasing evaluation with high NE-WER entities
poetry run python speechllm/evaluate_wer --result_file data/eval_result/results.jsonl --context_eval --output data/eval_result/results.jsonl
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
| `--config` | `config.yaml` | Path to configuration file |
| `--output` | `data/eval_result/results.jsonl` | Output file for results |
| `--model` | `nvidia/audio-flamingo-3-hf` | Model name to use |
| `--result_file` | `None` | Path to result file for filtering high NE-WER entities |
| `--context_eval` | `False` | Enable context evaluation with named entities |
| `--verbose` | `False` | Enable verbose logging |

### Example Usage

```bash
# Basic evaluation
python -m speechllm.evaluate_wer

# Context-aware evaluation (improves named entity recognition)
python -m speechllm.evaluate_wer --result_file data/eval_result/results.jsonl --context_eval

# Custom configuration
python -m speechllm.evaluate_wer --config my_config.yaml --output my_results.jsonl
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

## Output Results

Evaluation results are saved to `data/eval_result/results.jsonl` in JSONL format:

```json
{
  "sample_id": "de_en_PERSON_0001",
  "ground_truth": "Mein Kolleg John Smith ist Arzt in Berlin.",
  "predicted": "Mein Kollege John Smith ist ein Arzt in Berlin.",
  "wer": 0.0833,
  "language_code": "de",
  "reference_audio_path": "data/audio/20240303_120000_de_mein_kolleg.wav",
  "audio_duration_ms": 3456.0,
  "named_entity": "John Smith",
  "named_entity_wer": 0.0
}
```

### Result Fields

| Field | Description |
|-------|-------------|
| `sample_id` | Unique identifier for the sample |
| `ground_truth` | Original text from JSONL |
| `predicted` | Transcribed text from AudioFlamingo-3 |
| `wer` | Word Error Rate (0.0 to 1.0) |
| `language_code` | Language of the audio |
| `reference_audio_path` | Path to the audio file |
| `audio_duration_ms` | Duration in milliseconds |
| `named_entity` | The named entity from the sample |
| `named_entity_wer` | Named Entity WER (0.0 exact match, 1.0 not found) |


## Troubleshooting

### Common Issues

1. **Audio file not found**: Ensure `data/text/` contains JSONL files before running audio generation
2. **HuggingFace authentication error**: Verify `secret.txt` contains a valid token
3. **TTS API connection failed**: Check `tts_server.base_url` in `config.yaml`
4. **No language pair found**: Verify language codes in `config.yaml` match your data

### Logs

All components write logs to the `logs/` directory:
- `evaluation.log` - WER evaluation logs
- `audio_dataset.log` - Audio dataset generation logs
- `audio_generator.log` - Audio generation logs
- `text_generator.log` - Text generation logs
- `wer_evaluator.log` - WER evaluator logs

Have to install espeak using apt command