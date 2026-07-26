#!/usr/bin/env python3
"""
Script to download all required SONAR speech encoder models.

This script pre-downloads the SONAR speech encoders for all supported languages
to avoid download issues during inference.

Usage:
    python speechllm/retrieval/download_sonar_models.py
"""

import torch
from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline

# SONAR speech encoders for each language
SONAR_SPEECH_ENCODERS = {
    "de": "sonar_speech_encoder_deu",  # German
    "fr": "sonar_speech_encoder_fra",  # French
    "it": "sonar_speech_encoder_ita",  # Italian
    "es": "sonar_speech_encoder_spa",  # Spanish
    "en": "sonar_speech_encoder_eng"
}

def download_model(encoder_name: str, language: str):
    """Download a SONAR speech encoder model."""
    print(f"Downloading SONAR speech encoder: {encoder_name} for language: {language}")
    try:
        model = SpeechToEmbeddingModelPipeline(
            encoder=encoder_name,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        print(f"  Successfully loaded: {encoder_name}")
        return True
    except Exception as e:
        print(f"  Failed to load {encoder_name}: {e}")
        return False

def main():
    print("=" * 60)
    print("SONAR Speech Encoder Downloader")
    print("=" * 60)
    
    # Check CUDA availability
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA not available, will use CPU")
    
    print()
    
    # Download all models
    success_count = 0
    for lang, encoder in SONAR_SPEECH_ENCODERS.items():
        if download_model(encoder, lang):
            success_count += 1
        print()
    
    print("=" * 60)
    print(f"Downloaded {success_count}/{len(SONAR_SPEECH_ENCODERS)} models")
    print("=" * 60)

if __name__ == "__main__":
    main()