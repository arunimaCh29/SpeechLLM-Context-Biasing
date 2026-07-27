"""SpeechLLM - contextual biasing and evaluation for speech LLMs."""

# Speech LLM client
from .speechllm_client import AudioTranscription, SpeechLLMClient

# WER evaluation
from .evaluation.wer_ne import (
    EvaluationResult,
    NEWERAggregator,
    NEWERResult,
    WEREvaluator,
    load_results_from_json,
    save_results_to_json,
)

# Logging
from .logger import get_logger, setup_logging

# Config and record schemas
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

# Entity retrieval modules
from .retrieval.phonetic_embedding_sonar import PhoneticEmbeddingRetriever

__all__ = [
    # Speech LLM client
    "SpeechLLMClient",
    "AudioTranscription",
    # WER evaluation
    "WEREvaluator",
    "EvaluationResult",
    "NEWERResult",
    "NEWERAggregator",
    "save_results_to_json",
    "load_results_from_json",
    # Logging
    "get_logger",
    "setup_logging",
    # Config
    "Config",
    "load_config",
    # Record schemas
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
    # Entity retrieval
    "PhoneticEmbeddingRetriever",
]

__version__ = "0.1.0"
