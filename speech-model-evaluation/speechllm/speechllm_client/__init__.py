"""
SpeechLLM Client Module

This module provides a client for interacting with speech models
like AudioFlamingo-3 from NVIDIA via the Hugging Face transformers library.
It also supports Camel AI ChatAgent with VLLM for distributed processing.
"""

from .speechllm_client import (
    AudioTranscription,
    SpeechLLMClient,
)

__all__ = [
    "AudioTranscription",
    "SpeechLLMClient",
]
