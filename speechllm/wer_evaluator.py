"""
WER Evaluator for SpeechLLM
Old file with initial logic for WER and NE-WER evaluation
This module provides functionality to calculate Word Error Rate (WER) by
transcribing audio samples using SpeechLLM and comparing them with ground truth text.
"""

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

import jiwer
import Levenshtein
import numpy as np
import yaml

try:
    from lingua import Language, LanguageDetectorBuilder

    LINGUA_AVAILABLE = True
except ImportError:
    LINGUA_AVAILABLE = False

from speechllm.logger import get_logger
from speechllm.speechllm_client import SpeechLLMClient

# Initialize logger
logger = get_logger(__name__, "wer_evaluator.log")

WER_TRANSFORMATION = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
    ]
)


@dataclass
class EvaluationResult:
    """Result of WER evaluation for a single sample"""

    sample_id: str
    ground_truth: str
    predicted: str
    wer: float
    wer_measure: dict
    language_code: str
    reference_audio_path: Optional[str] = None
    audio_duration_ms: Optional[float] = None
    named_entity: Optional[str] = None
    named_entity_wer: Optional[float] = None
    # is_valid_for_evaluation: bool = True

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


class WEREvaluator:
    """Evaluator for calculating WER on audio datasets"""

    def __init__(self, client: SpeechLLMClient, config_path: str = "config.yaml"):
        """
        Initialize the WER evaluator.

        Args:
            client: SpeechLLMClient instance
            config_path: Path to configuration file
        """
        self.client = client
        self.config = self._load_config(config_path)

        # Language names mapping
        self.language_names = {
            "en": "English",
            "es": "Spanish",
            "fr": "French",
            "de": "German",
            "it": "Italian",
        }

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return {}

    def calculate_wer(self, reference: str, hypothesis: str) -> float:
        """
        Calculate Word Error Rate between reference and hypothesis using jiwer.

        Args:
            reference: Ground truth text
            hypothesis: Predicted text

        Returns:
            WER as a float (0.0 to 1.0)
        """
        # Use jiwer's compute_measures which handles normalization internally
        transformation = jiwer.Compose(
            [
                jiwer.ToLowerCase(),
                jiwer.RemovePunctuation(),
                jiwer.RemoveMultipleSpaces(),
                jiwer.Strip(),
            ]
        )
        ref_trans = transformation(reference)
        hyp_trans = transformation(hypothesis)

        # and returns WER along with other metrics
        measures = jiwer.compute_measures(ref_trans, hyp_trans)
        return measures

    def _language_detection(self, text: str, lang_code: str) -> bool:
        """
        Returns whether text is in the language identified by language code.

        Args:
            text: Text to analyze
            lang_code: Language code (e.g., 'en', 'de', 'fr', 'es', 'it')

        Returns:
            True if text is in the specified language, False otherwise
        """
        if not LINGUA_AVAILABLE:
            logger.warning("lingua library not available, skipping language detection")
            return True

        languages = [
            Language.ENGLISH,
            Language.FRENCH,
            Language.SPANISH,
            Language.GERMAN,
            Language.ITALIAN,
            Language.PORTUGUESE,
            Language.DUTCH,
        ]
        detector = LanguageDetectorBuilder.from_languages(*languages).build()

        lang = detector.detect_language_of(text)
        if lang is None:
            logger.error("Unable to detect language (text too short or ambiguous)")
            return False
        if lang.iso_code_639_1.name.lower() == lang_code:
            return True
        logger.debug(
            f"Language code {lang_code} did not match detected language code {lang.iso_code_639_1.name}"
        )
        return False

    def calculate_named_entity_wer(
        self, reference_entity: str, predicted_text: str, lang_code: str
    ) -> Optional[float]:
        """
        Compute NER WER score for a single named entity.

        Args:
            reference_entity: The correct named entity string.
            predicted_text: ASR predicted text.
            lang_code: Expected language code of the prediction (e.g., 'es', 'fr').

        Returns:
            0.0  -> exact match
            [0,1] -> partial match based on character similarity
            1.0 -> entity not present at all
            None -> invalid language
        """
        # Step 1: Language check using your method
        """  if not self._language_detection(predicted_text, lang_code):
            # Invalid language, skip this entity
            return None
        """
        # Step 2: Normalize reference and predicted text
        ref_norm = reference_entity.lower().strip()
        pred_norm = predicted_text.lower().strip()

        # Step 3: Exact match
        if ref_norm in pred_norm:
            return 0.0

        # Step 4: Partial match using sliding window over predicted words
        ref_words = ref_norm.split()
        pred_words = pred_norm.split()
        n_ref = len(ref_words)
        best_score = 1.0  # worst case

        # Slide window over predicted words
        for i in range(len(pred_words) - n_ref + 1):
            window = " ".join(pred_words[i : i + n_ref])
            distance = Levenshtein.distance(ref_norm, window)
            score = (
                distance / max(len(ref_norm), len(window))
                if max(len(ref_norm), len(window)) > 0
                else 0.0
            )
            if score < best_score:
                best_score = score

        return best_score

    def evaluate_sample(
        self,
        sample: Dict[str, Any],
        audio_column: str = "full_text_audio_path",
    ) -> EvaluationResult:
        """
        Evaluate a single sample.

        Args:
            sample: Sample dictionary from AudioDataset
            audio_column: Which audio path to use

        Returns:
            EvaluationResult with WER
        """
        ground_truth = sample.get("text", "")
        audio_path = sample.get(audio_column, "")
        sample_id = sample.get("sample_id", "unknown")

        if not audio_path or not os.path.exists(audio_path):
            logger.warning(f"Audio file not found for sample {sample_id}: {audio_path}")
            return EvaluationResult(
                sample_id=sample_id,
                ground_truth=ground_truth,
                predicted="",
                wer=1.0,
                reference_audio_path=audio_path,
            )

        try:

            # Determine language for prompt
            language_code = sample.get("language_1", "en")
            # Get audio duration
            audio_duration = self.client.get_audio_duration(audio_path)
            # Transcribe audio
            prompts = self.config.get("evaluation", {}).get("prompts", {})
            # prompt = prompts.get(language_code, prompts.get('default'))
            prompt = prompts.get("default").format(
                language=self.language_names.get(language_code)
            )

            logger.debug(f"Prompt: {prompt}")
            predicted = self.client.transcribe_with_chat_template(
                audio_path, prompt=prompt
            )

            # Get named entity from sample
            named_entity = sample.get("named_entity", "")

            # Calculate WER
            wer = self.calculate_wer(ground_truth, predicted)

            # Calculate named entity WER
            named_entity_wer = None
            if named_entity:
                named_entity_wer = self.calculate_named_entity_wer(
                    named_entity, predicted, language_code
                )

            # Check if valid for evaluation based on language
            # is_valid = self._language_detection(predicted, language_code)
            logger.debug(
                f"Wer content for audio {sample_id}: {wer}, NE-WER:{named_entity_wer}"
            )
            return EvaluationResult(
                sample_id=sample_id,
                ground_truth=ground_truth,
                predicted=predicted,
                wer=wer["wer"],
                wer_measure=wer,
                language_code=language_code,
                reference_audio_path=audio_path,
                audio_duration_ms=audio_duration,
                named_entity=named_entity,
                named_entity_wer=named_entity_wer,
                # is_valid_for_evaluation=is_valid
            )
        except Exception as e:
            logger.error(
                f"Error evaluating sample {sample_id} with audio path {audio_path}: {e}"
            )
            return EvaluationResult(
                sample_id=sample_id,
                ground_truth=ground_truth,
                predicted="",
                language_code=language_code,
                wer=-1,
                reference_audio_path=audio_path,
            )

    def contextual_biasing_evaluate_sample(
        self,
        sample: Dict[str, Any],
        audio_column: str = "full_text_audio_path",
        entity_column: str = "named_entity",
        named_entities: str = None,
    ) -> EvaluationResult:
        """
        Evaluate a single sample using contextual biasing with named entities in the prompt.

        This method enhances transcription by including named entities in the prompt,
        which helps the model focus on transcribing those specific entities accurately.

        Args:
            sample: Sample dictionary from AudioDataset
            audio_column: Which audio path to use
            entity_column: Column containing named entities for biasing
            biasing_prompt: Optional custom prompt for biasing. If None, builds from config.

        Returns:
            EvaluationResult with WER and NE-WER
        """
        ground_truth = sample.get("text", "")
        audio_path = sample.get(audio_column, "")
        sample_id = sample.get("sample_id", "unknown")

        if not audio_path or not os.path.exists(audio_path):
            logger.warning(f"Audio file not found for sample {sample_id}: {audio_path}")
            return EvaluationResult(
                sample_id=sample_id,
                ground_truth=ground_truth,
                predicted="",
                wer=1.0,
                reference_audio_path=audio_path,
            )

        try:
            # Determine language for prompt
            language_code = sample.get("language_1", "en")
            prompts = self.config.get("evaluation", {}).get("context_prompts", {})
            base_prompt = prompts.get("default", prompts.get("default"))

            if named_entities:
                biasing_prompt = base_prompt.format(
                    named_entities=named_entities,
                    language_name=self.language_names.get(language_code),
                )

            logger.debug(f"Contextual biasing prompt: {biasing_prompt}")
            # Get audio duration
            audio_duration = self.client.get_audio_duration(audio_path)

            # Get named entities for biasing
            named_entity = sample.get(entity_column, "")

            # Transcribe audio with contextual biasing
            predicted = self.client.transcribe_with_chat_template(
                audio_path, prompt=biasing_prompt
            )

            # Calculate WER
            wer = self.calculate_wer(ground_truth, predicted)

            # Calculate named entity WER
            named_entity_wer = None
            if named_entity:
                named_entity_wer = self.calculate_named_entity_wer(
                    named_entity, predicted, language_code
                )

            logger.debug(
                f"Contextual biasing WER for audio {sample_id}: {wer}, NE-WER: {named_entity_wer}"
            )

            return EvaluationResult(
                sample_id=sample_id,
                ground_truth=ground_truth,
                predicted=predicted,
                wer=wer["wer"],
                wer_measure=wer,
                language_code=language_code,
                reference_audio_path=audio_path,
                audio_duration_ms=audio_duration,
                named_entity=named_entity,
                named_entity_wer=named_entity_wer,
            )
        except Exception as e:
            logger.error(
                f"Error evaluating sample {sample_id} with audio path {audio_path}: {e}"
            )
            return EvaluationResult(
                sample_id=sample_id,
                ground_truth=ground_truth,
                predicted="",
                language_code=sample.get("language_1", "en"),
                wer=-1,
                reference_audio_path=audio_path,
            )

    def evaluate_dataset(
        self,
        dataset: Any,
        with_context: bool = False,
        max_samples: Optional[int] = None,
        named_entities: str = None,
    ) -> List[EvaluationResult]:
        """
        Evaluate an entire dataset.

        Args:
            dataset: AudioDataset or HuggingFace Dataset
            max_samples: Maximum number of samples to evaluate (None for all)

        Returns:
            List of EvaluationResult objects
        """
        results = []

        if hasattr(dataset, "__len__"):
            dataset_len = len(dataset)
            samples_to_eval = min(max_samples or dataset_len, dataset_len)

            for i in range(samples_to_eval):
                sample = dataset[i]
                if sample["full_text_audio_path"]:
                    if with_context:
                        result = result = self.contextual_biasing_evaluate_sample(
                            sample, named_entities=named_entities
                        )
                    else:
                        result = self.evaluate_sample(sample)
                    results.append(result)

                logger.info(f"Sample {i+1}/{samples_to_eval}: WER = {result.wer:.4f}")
        else:
            logger.error("Invalid dataset format")

        return results

    def calculate_average_wer(
        self, results: List[EvaluationResult]
    ) -> Dict[str, float]:
        """
        Calculate average WER and statistics.

        Args:
            results: List of EvaluationResult objects

        Returns:
            Dictionary with WER statistics
        """
        if not results:
            return {
                "average_wer": 0.0,
                "median_wer": 0.0,
                "min_wer": 0.0,
                "max_wer": 0.0,
                "sample_count": 0,
                "average_named_entity_wer": 0.0,
                "median_named_entity_wer": 0.0,
                "valid_sample_count": 0,
            }

        # Calculate WER using aggregated counts instead of averaging individual WERs
        # WER = (Substitutions + Insertions + Deletions) / Total Ground Truth Words
        total_substitutions = 0
        total_insertions = 0
        total_deletions = 0
        total_ground_truth_words = 0

        for result in results:
            if result.wer_measure and "wer" in result.wer_measure:
                # Extract counts from wer_measure
                subs = result.wer_measure.get("substitutions", 0)
                ins = result.wer_measure.get("insertions", 0)
                dels = result.wer_measure.get("deletions", 0)

                total_substitutions += subs
                total_insertions += ins
                total_deletions += dels

                # Calculate ground truth word count from truth array length
                if "truth" in result.wer_measure and result.wer_measure["truth"]:
                    # truth is a list of lists, sum the lengths of all inner lists
                    truth_lists = result.wer_measure["truth"]
                    for truth_list in truth_lists:
                        total_ground_truth_words += len(truth_list)

        # Calculate WER using the aggregated counts
        if total_ground_truth_words > 0:
            aggregated_wer = (
                total_substitutions + total_insertions + total_deletions
            ) / total_ground_truth_words
        else:
            aggregated_wer = 0.0

        # Also calculate statistics from individual WER values for comparison
        wers = [r.wer for r in results if r.predicted]
        named_entity_wers = [
            r.named_entity_wer for r in results if r.named_entity_wer is not None
        ]

        return {
            "average_wer": float(np.mean(wers)),  # Simple average of individual WERs
            "aggregated_wer": aggregated_wer,  # WER calculated from aggregated counts
            "median_wer": float(np.median(wers)),
            "min_wer": float(min(wers)),
            "max_wer": float(max(wers)),
            "sample_count": len(wers),
            "total_substitutions": total_substitutions,
            "total_insertions": total_insertions,
            "total_deletions": total_deletions,
            "total_ground_truth_words": total_ground_truth_words,
            "average_named_entity_wer": (
                float(np.mean(named_entity_wers)) if named_entity_wers else 0.0
            ),
            "median_named_entity_wer": (
                float(np.median(named_entity_wers)) if named_entity_wers else 0.0
            ),
            "valid_sample_count": len(results),
        }


def save_results_to_json(
    results: List[EvaluationResult],
    output_path: str,
    statistics: Optional[Dict[str, float]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save evaluation results to a JSON file.

    Args:
        results: List of EvaluationResult objects
        output_path: Path to output JSON file
        statistics: Optional statistics dictionary
        metadata: Optional metadata dictionary
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")

    logger.info(f"Results saved to: {output_path}")
