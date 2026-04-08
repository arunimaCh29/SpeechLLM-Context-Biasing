"""
Ray-based Parallel Evaluation Engine for SpeechLLM

This module provides Ray-based parallel processing for WER and NE-WER
evaluation. It uses the existing compute measures from wer_ne.py and
adds Ray parallelization for distributed evaluation.
"""

import json
import os
from typing import Any, Dict, List, Optional

import ray

from speechllm.evaluation.jsonl_dataset import load_samples_from_jsonl
from speechllm.evaluation.wer_ne import (
    WEREvaluator,
)
from speechllm.evaluation.wer_ne import get_statistics_by_language as calc_stats
from speechllm.logger import get_logger
from speechllm.schema.schemas import EvaluationResult, PersonaInfo, PhonemeData

logger = get_logger(__name__, "ray_evaluation.log")


@ray.remote
def evaluate_sample_remote(
    sample: Dict[str, Any],
) -> EvaluationResult:
    """
    Ray remote function for evaluating a single sample.

    This function runs in a separate Ray worker and performs WER/NE-WER
    evaluation on a single transcription result. It uses the existing
    compute measures from wer_ne.py.

    Args:
        sample: Dictionary containing transcription results
            - sample_id: Unique identifier
            - ground_truth: Reference transcription
            - predicted: Predicted transcription
            - language_code: Language code
            - named_entity: Optional named entity for NE-WER

    Returns:
        EvaluationResult schema with evaluation results
    """
    sample_id = sample.get("sample_id", "unknown")
    ground_truth = sample.get("text", "")
    predicted = sample.get("predicted", "")
    language_code = sample.get("language_1", "en")
    named_entity = sample.get("named_entity")
    entity_category = sample.get("entity_category", "")
    entity_lang_code = sample.get("language_2", "")
    phoneme = sample.get("phoneme") or PhonemeData()
    persona = sample.get("persona") or PersonaInfo(name="", description="", role="")

    result = EvaluationResult(
        sample_id=sample_id,
        audio_path=sample.get("full_text_audio_path"),
        ground_truth=ground_truth,
        predicted=predicted,
        language_code=language_code,
        named_entity=named_entity,
        entity_category=entity_category,
        entity_lang_code=entity_lang_code,
        phoneme=phoneme,
        persona=persona,
        source_file=sample.get("source_file"),
        wer=1.0,
        wer_measure={},
        ne_wer=None,
        error=None,
    )
    
    # Early validation: fail fast with clear error for empty ground truth
    if not ground_truth:
        logger.warning(f"Sample {sample_id}: Empty ground truth, skipping evaluation")
        result.error = "Empty ground truth"
        return result

    try:
        # Create WER evaluator (stateless, can be created per call)
        evaluator = WEREvaluator()

        # Calculate WER
        wer_measure = evaluator.calculate_wer(ground_truth, predicted)
        result.wer_measure = wer_measure
        result.wer = wer_measure.get("wer", 1.0)

        # Calculate NE-WER if named entity is provided
        if named_entity:
            ne_wer_result = evaluator.calculate_ne_wer(named_entity, predicted)
            if ne_wer_result:
                result.ne_wer = ne_wer_result

        logger.debug(f"Sample {sample_id}: WER = {result.wer:.4f}")

    except ValueError as e:
        # Specific handling for validation errors (e.g., empty inputs)
        result.error = f"Validation error: {e}"
        logger.warning(f"Sample {sample_id}: {result.error}")

    except Exception as e:
        # Catch-all for unexpected errors
        result.error = f"Evaluation error: {e}"
        logger.error(f"Sample {sample_id}: {result.error}", exc_info=True)

    return result


class RayEvaluationEngine:
    """
    Ray-based parallel evaluation engine for WER and NE-WER.

    This class manages Ray tasks for distributed evaluation calculation.
    It uses the existing WER/NE-WER compute measures from wer_ne.py
    and adds Ray parallelization for faster processing.
    """

    def __init__(
        self,
        num_workers: int = 4,
    ):
        """
        Initialize the Ray evaluation engine.

        Args:
            num_workers: Number of Ray workers for evaluation
        """
        self.num_workers = num_workers

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init(
                num_cpus=num_workers,
                ignore_reinit_error=True,
            )
            logger.info(f"Initialized Ray with {num_workers} workers for evaluation")
        else:
            logger.info("Using existing Ray cluster")

    def _append_result_to_jsonl(
        self,
        result: EvaluationResult,
        output_path: str,
    ) -> None:
        """
        Append a single result to the output JSONL file (streaming write).

        Args:
            result: Single evaluation result
            output_path: Path to the output JSONL file
        """
        with open(output_path, "a") as f:
            f.write(result.model_dump_json() + "\n")

    def evaluate(
        self,
        input_path: Optional[str] = None,
        output_path: Optional[str] = None,
        samples: Optional[List[Dict[str, Any]]] = None,
        language_codes: Optional[List[str]] = None,
        max_samples: Optional[int] = None,
        batch_size: int = 48,
        progress_callback: Optional[callable] = None,
    ) -> List[Dict[str, Any]]:
        """
        Evaluate transcription samples in parallel using Ray.

        Can work with either:
        - input_path: Load samples from JSONL file
        - samples: Use provided list of samples

        Args:
            input_path: Path to input JSONL file with transcriptions
            output_path: Path to output JSONL file with evaluation results
            samples: List of sample dictionaries (alternative to input_path)
            language_codes: Optional list of language codes to filter
            max_samples: Maximum number of samples to evaluate
            batch_size: Number of samples to process per batch
            progress_callback: Optional callback for progress updates

        Returns:
            List of evaluation results
        """
        # Load samples from input_path or use provided samples
        if input_path:
            samples = load_samples_from_jsonl(
                jsonl_path=input_path,
                language_codes=language_codes,
                max_samples=max_samples,
            )
        elif samples is None:
            raise ValueError("Either input_path or samples must be provided")

        total_samples = len(samples)
        logger.info(
            f"Evaluating {total_samples} samples with {self.num_workers} workers"
        )

        # Clear output file if it exists (for fresh run)
        if output_path and os.path.exists(output_path):
            os.remove(output_path)

        # Track statistics
        successful = 0
        failed = 0
        completed = 0

        # Process in batches with streaming writes
        for batch_start in range(0, total_samples, batch_size):
            batch_end = min(batch_start + batch_size, total_samples)
            batch = samples[batch_start:batch_end]

            # Submit Ray tasks for this batch
            futures = [evaluate_sample_remote.remote(sample=sample) for sample in batch]

            # Get all results (ray.get blocks until all are done)
            try:
                batch_results = ray.get(futures)
            except Exception as e:
                logger.error(f"Error getting batch results: {e}")
                batch_results = []
                failed += len(futures)

            # Stream results to output file immediately after batch completes
            if output_path:
                for result in batch_results:
                    self._append_result_to_jsonl(result, output_path)

            # Update statistics
            for result in batch_results:
                if result.error is None:
                    successful += 1
                else:
                    failed += 1

            completed += len(batch_results)

            if progress_callback:
                progress_callback(completed, total_samples)

            logger.info(f"Evaluated {completed}/{total_samples} samples")

        # Print final statistics
        if output_path:
            logger.info(
                f"Evaluation complete: {successful} successful, {failed} failed"
            )

        # Return results by reading from output file (or empty list if no output_path)
        results = []
        if output_path and os.path.exists(output_path):
            results = load_samples_from_jsonl(output_path)

        return results

    def shutdown(self):
        """Shutdown Ray cluster."""
        if ray.is_initialized():
            ray.shutdown()
            logger.info("Ray cluster shutdown")


def calculate_and_save_statistics(
    results_path: str,
    output_stats_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Calculate statistics from evaluation results and save to file.

    This function reads evaluation results from a JSONL file, groups them
    by language, calculates statistics using the existing get_statistics_by_language
    function, and saves the results to a stats file.

    Args:
        results_path: Path to the evaluation results JSONL file
        output_stats_path: Path for the output stats JSON file.
                          If None, uses results_path.replace(".jsonl", "_stats.json")

    Returns:
        Dictionary with per-language and overall statistics
    """
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Results file not found: {results_path}")

    # Load results from file
    results = load_samples_from_jsonl(results_path)

    if not results:
        logger.warning("No results found in file")
        return {}

    # Group results by language
    results_by_lang: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        lang = r.get("language_code", "unknown")
        if lang not in results_by_lang:
            results_by_lang[lang] = []
        results_by_lang[lang].append(r)

    stats = calc_stats(results_by_lang)

    # Determine output path
    if output_stats_path is None:
        output_stats_path = results_path.replace(".jsonl", "_stats.json")

    # Save stats to file
    with open(output_stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logger.info(f"Saved statistics to {output_stats_path}")

    # Print summary
    if "overall" in stats:
        overall = stats["overall"]
        logger.info(
            f"Statistics: Overall WER = {overall.get('avg_wer', 'N/A'):.4f}, "
            f"Samples = {overall.get('sample_count', 'N/A')}"
        )

    return stats
