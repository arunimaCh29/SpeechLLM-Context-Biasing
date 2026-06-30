"""
Data Generation Module

Contains core components for generating multilingual speech data:
- Audio generation using Qwen3-TTS
- Phoneme generation using phonemizer
- Persona management via CAMEL-AI PersonaHub
- Multi-agent text generation and evaluation
- Worker for processing samples
"""

from speech_data_gen.data_gen.audio_generator import (
    AudioGenerationRequest,
    AudioGenerator,
)
from speech_data_gen.data_gen.language_pair import LanguagePair
from speech_data_gen.data_gen.persona_hub_loader import Persona, get_or_create_personas
from speech_data_gen.data_gen.phoneme_generator import generate_phoneme
from speech_data_gen.data_gen.text_sample import TextSample
from speech_data_gen.data_gen.worker import VoiceCloneContext, process_single_sample

__all__ = [
    "AudioGenerator",
    "AudioGenerationRequest",
    "process_single_sample",
    "VoiceCloneContext",
    "Persona",
    "get_or_create_personas",
    "generate_phoneme",
    "TextSample",
    "LanguagePair",
]
