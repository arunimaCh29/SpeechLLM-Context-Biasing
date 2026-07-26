"""
Speech Data Generation Package

This package provides tools for generating multilingual speech data with named entities.
"""

__version__ = "0.1.0"

from speech_data_gen.data_gen.audio_generator import AudioGenerator
from speech_data_gen.data_gen.persona_hub_loader import Persona, get_or_create_personas
from speech_data_gen.data_gen.phoneme_generator import generate_phoneme
from speech_data_gen.data_gen.worker import process_single_sample

__all__ = [
    "AudioGenerator",
    "process_single_sample",
    "Persona",
    "get_or_create_personas",
    "generate_phoneme",
]
