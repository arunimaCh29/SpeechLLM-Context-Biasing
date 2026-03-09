"""
SpeechLLM - Speech Language Model Tools

This package provides tools for speech generation, audio dataset creation,
and language model integration.
"""

from .audio_dataset import (
    AudioDataset,
    AudioSample
)

from .audio_generator import (
    AudioGenerator,
    AudioGenerationRequest,
)

from .text_sample import TextSample
from .language_pair import LanguagePair
from .speechllm_client import SpeechLLMClient
from .wer_evaluator import WEREvaluator, EvaluationResult, save_results_to_json

__all__ = [
    "AudioDataset",
    "AudioSample",
    "AudioGenerator",
    "AudioGenerationRequest",
    "TextSample",
    "LanguagePair",
    "SpeechLLMClient",
    "WEREvaluator",
    "EvaluationResult",
    "load_audio_dataset",
    "load_audio_dataset_from_directory",
    "load_audio_dataset_from_json",
    "save_results_to_json",
]

__version__ = "0.1.0"
