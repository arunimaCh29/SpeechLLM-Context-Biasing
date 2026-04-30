"""
SpeechLLM - Speech Language Model Tools

This package provides tools for speech generation, audio dataset creation,
and language model integration.
"""

# Audio dataset and generation
from .data_gen.audio_generator import AudioGenerationRequest, AudioGenerator

# Language and text models
from .data_gen.language_pair import LanguagePair
from .speechllm_client import AudioTranscription, SpeechLLMClient
from .data_gen.text_sample import TextSample

# WER evaluation
from .evaluation.wer_ne import (
    EvaluationResult,
    NEWERAggregator,
    NEWERResult,
    WEREvaluator,
    load_results_from_json,
    save_results_to_json,
)

# Logging and utilities
from .huggingface_login import huggingface_login, read_token_from_file
from .logger import get_logger, setup_logging

# Data gen modules
from .config.config_loader import Config, load_config
from .schema.schemas import (
    CleanedEntity,
    EntityAnalysis,
    EntityType,
    GeneratedSentence,
    GrammarAnalysis,
    JudgeEvaluation,
    RefinedSentence,
    SampleMetadata,
    SentenceAnalysis,
    TargetLanguage,
    PhonemeData,
    PersonaInfo,
    ConversationStep,
    IntermediateResults,
    RetrievedEntity,
    RetrievalMethod,
    RetrievalResult,
)
from .data_gen.persona_hub_loader import Persona, load_personas_cache
from .data_gen.worker import VoiceCloneContext
from .data_gen.utils import (
    generate_run_id,
    read_jsonl,
    split_results_by_language,
    write_jsonl,
)

# Entity retrieval modules
from .retrieval.phonetic_embedding_retriever import PhoneticEmbeddingRetriever
from .retrieval.hybrid_retriever import HybridEntityRetriever
from .retrieval.combined_retriever import CombinedEntityRetriever

__all__ = [
    # Audio dataset and generation
    "AudioGenerator",
    "AudioGenerationRequest",
    # Language and text models
    "TextSample",
    "LanguagePair",
    "SpeechLLMClient",
    "AudioTranscription",
    # WER evaluation
    "WEREvaluator",
    "EvaluationResult",
    "NEWERResult",
    "NEWERAggregator",
    "save_results_to_json",
    "load_results_from_json",
    # Logging and utilities
    "get_logger",
    "setup_logging",
    "huggingface_login",
    "read_token_from_file",
    # Src modules - config
    "Config",
    "load_config",
    # Src modules - schemas
    "EntityType",
    "TargetLanguage",
    "CleanedEntity",
    "GeneratedSentence",
    "GrammarAnalysis",
    "EntityAnalysis",
    "SentenceAnalysis",
    "JudgeEvaluation",
    "RefinedSentence",
    "PhonemeData",
    "PersonaInfo",
    "ConversationStep",
    "IntermediateResults",
    "SampleMetadata",
    "RetrievedEntity",
    "RetrievalMethod",
    "RetrievalResult",
    # Src modules - persona and worker
    "Persona",
    "load_personas_cache",
    "VoiceCloneContext",
    # Src modules - utils
    "write_jsonl",
    "read_jsonl",
    "generate_run_id",
    "split_results_by_language",
    # Entity retrieval
    "PhoneticEmbeddingRetriever",
    "HybridEntityRetriever",
    "CombinedEntityRetriever",
]

__version__ = "0.1.0"
