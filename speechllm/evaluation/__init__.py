"""
SpeechLLM Evaluation Module

This module provides WER (Word Error Rate) evaluation functionality
for SpeechLLM transcriptions, including parallel processing with Ray
and per-language output support.
"""

from .jsonl_dataset import (
    JSONLDataset,
    group_samples_by_language,
    load_jsonl_samples,
)
from .ray_evaluation import (
    RayEvaluationEngine,
    calculate_and_save_statistics,
    evaluate_sample_remote,
)

# Ray-based evaluation modules
from .ray_inference import (
    RayInferenceEngine,
    TranscriptionActor,
    load_samples_from_jsonl,
)
from .wer_ne import (
    EvaluationResult,
    NEWERAggregator,
    NEWERResult,
    WEREvaluator,
    get_statistics,
    get_statistics_by_language,
    load_results_from_json,
    print_evaluation_summary,
    save_results_to_json,
)

__all__ = [
    # WER Evaluator
    "WEREvaluator",
    "EvaluationResult",
    "NEWERResult",
    "NEWERAggregator",
    "get_statistics",
    "get_statistics_by_language",
    "save_results_to_json",
    "load_results_from_json",
    "print_evaluation_summary",
    # JSONL Dataset
    "JSONLDataset",
    "load_jsonl_samples",
    "group_samples_by_language",
    # Ray Inference
    "RayInferenceEngine",
    "TranscriptionActor",
    "write_transcriptions_to_jsonl",
    "load_samples_from_jsonl",
    # Ray Evaluation
    "RayEvaluationEngine",
    "evaluate_sample_remote",
    "write_evaluation_results_to_jsonl",
    "load_transcriptions_from_jsonl",
    "aggregate_results",
    "calculate_and_save_statistics",
]
