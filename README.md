# Multilingual Audio-Text Dataset Generator

A comprehensive toolkit for generating structured multilingual datasets with named entities and corresponding audio using Qwen3-Omni deployed on a local OpenAI-compliant server.

## Overview

This project generates structured datasets where each entry contains:
- **language_1**: Main language code (e.g., 'en')
- **language_2**: Entity language code (e.g., 'es') 
- **text**: Text containing main language content with named entities from language_2
- **named_entity**: The named entity extracted from the text


## Installation

### Prerequisites

1. Python 3.12+
2. OpenAI-compatible API
3. Required dependencies (see pyproject.toml)

### Setup

1. Clone or navigate to the project directory
2. Install dependencies using Poetry:
```bash
cd speechllm
poetry install
```

3. Configure your local LLM server server in `config.yaml`

## Configuration

Edit `config.yaml` to customize the generation process:

```yaml
# Server Configuration
server:
  base_url: "http://localhost:8000"  # Your Qwen3-Omni server URL
  api_key: "your-api-key-here"  # API key if required
  timeout: 30
  max_retries: 3


# Language Configuration
languages:
  language_pairs:
    - ["en", "es"]  # English-Spanish
    - ["en", "fr"]  # English-French
    - ["en", "de"]  # English-German
    - ["en", "zh"]  # English-Chinese

# Entity Categories
entity_categories:
  - "PERSON"
  - "ORGANIZATION" 
  - "LOCATION"
  - "PRODUCT"
  - "EVENT"
  - "MISCELLANEOUS"

# Audio Configuration
audio:
  sample_rate: 16000
  format: "wav"
  voice: "default"
  speed: 1.0

```

## Quick Start

### Basic Usage
Check trial.ipynb




