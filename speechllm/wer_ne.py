"""
WER Evaluator for SpeechLLM

This module provides functionality to calculate Word Error Rate (WER) by
transcribing audio samples using SpeechLLM and comparing them with ground truth text.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field
from dataclasses import dataclass, asdict

import numpy as np
from speechllm.speechllm_client import AudioTranscription
import yaml
import jiwer
import Levenshtein

from speechllm.logger import get_logger
from speechllm.speechllm_client import SpeechLLMClient

logger = get_logger(__name__, "wer_evaluator.log")

# Standard text transformation

WER_TRANSFORM = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
    ]
)


class NEWERResult(BaseModel):
    """Named Entity WER result with word and character level metrics."""

    # Word-level
    word_wer: float = 1.0
    word_ins: int = 0
    word_del: int = 0
    word_sub: int = 0
    word_hits: int = 0
    ref_words: int = 0

    # Character-level
    char_er: float = 1.0
    char_ins: int = 0
    char_del: int = 0
    char_sub: int = 0
    ref_chars: int = 0

    # Match info
    exact_match: bool = False
    matched_span: str = ""

    @classmethod
    def from_dict(cls, d: Dict) -> "NEWERResult":
        """Create NEWERResult from dictionary."""
        if d is None:
            return None
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class EvaluationResult(BaseModel):
    """WER evaluation result for a single sample."""

    sample_id: str
    ground_truth: str
    predicted: str
    wer: float
    wer_measure: dict
    language_code: str
    predicted_op: Optional[AudioTranscription] = None
    audio_path: Optional[str] = None
    audio_duration_ms: Optional[float] = None
    named_entity: Optional[str] = None
    ne_wer: Optional[NEWERResult] = None

    def to_dict(self) -> Dict:
        result = asdict(self)
        if self.predicted_op:
            result["predicted_op"] = asdict(self.predicted_op)
        if self.ne_wer:
            result["ne_wer"] = asdict(self.ne_wer)
        return result

    @classmethod
    def from_dict(cls, d: Dict) -> "EvaluationResult":
        """Create EvaluationResult from dictionary."""
        predicted_op_data = d.pop("predicted_op", None)
        predicted_op = (
            NEWERResult.from_dict(predicted_op_data) if predicted_op_data else None
        )
        ne_wer_data = d.pop("ne_wer", None)
        ne_wer = NEWERResult.from_dict(ne_wer_data) if ne_wer_data else None
        return cls(
            **{k: v for k, v in d.items() if k in cls.__dataclass_fields__},
            ne_wer=ne_wer,
            predicted_op=predicted_op,
        )


@dataclass
class NEWERAggregator:
    """Aggregates NE-WER results across multiple entities."""

    # Word-level totals
    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all counters."""
        # Word-level totals
        self.word_ins = 0
        self.word_del = 0
        self.word_sub = 0
        self.word_hits = 0
        self.ref_words = 0

        # Character-level totals
        self.char_ins = 0
        self.char_del = 0
        self.char_sub = 0
        self.ref_chars = 0

        # Counts
        self.total = 0
        self.exact_matches = 0

        # Individual results for macro averaging
        self.results: List[NEWERResult] = []

    def add(self, r: NEWERResult):
        """Add a single NEWERResult."""
        if r is None:
            return
        self.results.append(r)
        self.word_ins += r.word_ins
        self.word_del += r.word_del
        self.word_sub += r.word_sub
        self.word_hits += r.word_hits
        self.ref_words += r.ref_words
        self.char_ins += r.char_ins
        self.char_del += r.char_del
        self.char_sub += r.char_sub
        self.ref_chars += r.ref_chars
        self.total += 1
        if r.exact_match:
            self.exact_matches += 1

    @classmethod
    def from_results(cls, results: List[EvaluationResult]) -> "NEWERAggregator":
        """Create aggregator from list of EvaluationResults."""
        aggregator = cls()
        for r in results:
            if r.ne_wer:
                aggregator.add(r.ne_wer)
        return aggregator

    def summary(self) -> Dict:
        word_errors = self.word_ins + self.word_del + self.word_sub
        char_errors = self.char_ins + self.char_del + self.char_sub

        return {
            "total_entities": self.total,
            "exact_matches": self.exact_matches,
            "exact_match_rate": self.exact_matches / self.total if self.total else 0.0,
            # Word-level
            "agg_word_wer": word_errors / self.ref_words if self.ref_words else 0.0,
            "avg_word_wer": (
                np.mean([r.word_wer for r in self.results]) if self.results else 0.0
            ),
            "word_ins": self.word_ins,
            "word_del": self.word_del,
            "word_sub": self.word_sub,
            "ref_words": self.ref_words,
            # Character-level
            "agg_char_er": char_errors / self.ref_chars if self.ref_chars else 0.0,
            "avg_char_er": (
                np.mean([r.char_er for r in self.results]) if self.results else 0.0
            ),
            "char_ins": self.char_ins,
            "char_del": self.char_del,
            "char_sub": self.char_sub,
            "ref_chars": self.ref_chars,
        }


class WEREvaluator:
    """Evaluator for calculating WER on audio datasets."""

    LANG_NAMES = {
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "it": "Italian",
    }

    def __init__(self, client: SpeechLLMClient, config_path: str = "config.yaml"):
        self.client = client
        self.config = self._load_config(config_path)
        self.ne_aggregator = NEWERAggregator()

    def _load_config(self, path: str) -> Dict:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return {}

    def calculate_wer(self, reference: str, hypothesis: str) -> Dict:
        """Calculate WER using jiwer."""
        return jiwer.compute_measures(
            WER_TRANSFORM(reference), WER_TRANSFORM(hypothesis)
        )

    def calculate_ne_wer(self, entity: str, prediction: str) -> Optional[NEWERResult]:
        """
        Calculate NE-WER with both word and character level metrics.
        Finds best matching span in prediction for the entity.
        """
        ref = WER_TRANSFORM(entity)
        pred = WER_TRANSFORM(prediction)

        if not ref:
            return None

        ref_words = ref.split()
        pred_words = pred.split()
        n_ref_words = len(ref_words)
        n_ref_chars = len(ref)

        # Exact substring match
        if ref in pred:
            return NEWERResult(
                word_wer=0.0,
                word_hits=n_ref_words,
                ref_words=n_ref_words,
                char_er=0.0,
                ref_chars=n_ref_chars,
                exact_match=True,
                matched_span=ref,
            )

        # Empty prediction
        if not pred:
            return NEWERResult(
                word_wer=1.0,
                word_del=n_ref_words,
                ref_words=n_ref_words,
                char_er=1.0,
                char_del=n_ref_chars,
                ref_chars=n_ref_chars,
                exact_match=False,
                matched_span="",
            )

        # Find best matching span using sliding window
        best_span, best_dist = "", float("inf")
        max_window = min(len(pred_words), n_ref_words + 2)

        for win_size in range(1, max_window + 1):
            for i in range(len(pred_words) - win_size + 1):
                span = " ".join(pred_words[i : i + win_size])
                dist = Levenshtein.distance(ref, span)
                if dist < best_dist:
                    best_dist = dist
                    best_span = span
                    if dist == 0:
                        break
            if best_dist == 0:
                break

        # Word-level metrics
        w_measures = jiwer.compute_measures(ref, best_span)

        # Character-level metrics
        c_ops = Levenshtein.editops(ref, best_span)
        c_sub = sum(1 for op in c_ops if op[0] == "replace")
        c_del = sum(1 for op in c_ops if op[0] == "delete")
        c_ins = sum(1 for op in c_ops if op[0] == "insert")
        c_errors = c_sub + c_del + c_ins

        return NEWERResult(
            word_wer=w_measures["wer"],
            word_ins=w_measures["insertions"],
            word_del=w_measures["deletions"],
            word_sub=w_measures["substitutions"],
            word_hits=w_measures["hits"],
            ref_words=n_ref_words,
            char_er=c_errors / n_ref_chars if n_ref_chars else 0.0,
            char_ins=c_ins,
            char_del=c_del,
            char_sub=c_sub,
            ref_chars=n_ref_chars,
            exact_match=(w_measures["wer"] == 0.0),
            matched_span=best_span,
        )

    def evaluate_sample(
        self,
        sample: Dict[str, Any],
        audio_col: str = "full_text_audio_path",
        use_context: bool = False,
        context_entities: str = None,
    ) -> EvaluationResult:
        """Evaluate a single sample."""
        ground_truth = sample.get("text", "")
        audio_path = sample.get(audio_col, "")
        sample_id = sample.get("sample_id", "unknown")
        lang_code = sample.get("language_1", "en")
        named_entity = sample.get("named_entity", "")

        # Handle missing audio
        if not audio_path or not os.path.exists(audio_path):
            logger.warning(f"Audio not found: {audio_path}")
            return EvaluationResult(
                sample_id=sample_id,
                ground_truth=ground_truth,
                predicted="",
                wer=1.0,
                wer_measure={},
                language_code=lang_code,
                audio_path=audio_path,
            )

        try:
            # Build prompt
            prompts_cfg = self.config.get("evaluation", {})
            if use_context and context_entities:
                prompt_template = prompts_cfg.get("context_prompts", {}).get(
                    "default", ""
                )
                prompt = prompt_template.format(
                    named_entities=context_entities,
                    language_name=self.LANG_NAMES.get(lang_code),
                )
            else:
                prompt_template = prompts_cfg.get("prompts", {}).get("default", "")
                prompt = prompt_template.format(language=self.LANG_NAMES.get(lang_code))

            # logger.debug(prompt)
            # Transcribe
            audio_duration = self.client.get_audio_duration(audio_path)
            predicted_obj = self.client.transcribe_with_chat_template(
                audio_path, prompt=prompt
            )
            logger.debug(predicted_obj)
            predicted = predicted_obj.text

            # Calculate WER
            wer_measures = self.calculate_wer(ground_truth, predicted)

            # Calculate NE-WER
            ne_wer = None
            if named_entity:
                ne_wer = self.calculate_ne_wer(named_entity, predicted)
                self.ne_aggregator.add(ne_wer)

            return EvaluationResult(
                sample_id=sample_id,
                ground_truth=ground_truth,
                predicted=predicted,
                predicted_op=predicted_obj,
                wer=wer_measures["wer"],
                wer_measure=wer_measures,
                language_code=lang_code,
                audio_path=audio_path,
                audio_duration_ms=audio_duration,
                named_entity=named_entity,
                ne_wer=ne_wer,
            )
        except Exception as e:
            logger.error(f"Error evaluating {sample_id}: {e}")
            return EvaluationResult(
                sample_id=sample_id,
                ground_truth=ground_truth,
                predicted="",
                wer=-1,
                wer_measure={},
                language_code=lang_code,
                audio_path=audio_path,
            )

    def evaluate_dataset(
        self,
        dataset: Any,
        max_samples: Optional[int] = None,
        use_context: bool = False,
        context_entities: str = None,
    ) -> List[EvaluationResult]:
        """Evaluate entire dataset."""
        self.ne_aggregator.reset()
        results = []

        n_samples = min(max_samples or len(dataset), len(dataset))

        for i in range(n_samples):
            sample = dataset[i]
            if sample.get("full_text_audio_path"):
                result = self.evaluate_sample(
                    sample, use_context=use_context, context_entities=context_entities
                )
                results.append(result)
                logger.info(f"Sample {i+1}/{n_samples}: WER = {result.wer:.4f}")

        return results

    def get_statistics(self, results: List[EvaluationResult]) -> Dict:
        """Calculate aggregate statistics."""
        if not results:
            return {}

        ne_agg = NEWERAggregator.from_results(results)
        # Aggregate WER counts
        total_sub, total_ins, total_del, total_words = 0, 0, 0, 0
        for r in results:
            if r.wer_measure and "wer" in r.wer_measure:
                total_sub += r.wer_measure.get("substitutions", 0)
                total_ins += r.wer_measure.get("insertions", 0)
                total_del += r.wer_measure.get("deletions", 0)
                if "truth" in r.wer_measure:
                    for t in r.wer_measure["truth"]:
                        total_words += len(t)

        wers = [r.wer for r in results if r.predicted and r.wer >= 0]

        stats = {
            # WER stats
            "avg_wer": float(np.mean(wers)) if wers else 0.0,
            "agg_wer": (
                (total_sub + total_ins + total_del) / total_words
                if total_words
                else 0.0
            ),
            "median_wer": float(np.median(wers)) if wers else 0.0,
            "min_wer": float(min(wers)) if wers else 0.0,
            "max_wer": float(max(wers)) if wers else 0.0,
            "total_sub": total_sub,
            "total_ins": total_ins,
            "total_del": total_del,
            "total_ref_words": total_words,
            "sample_count": len(results),
        }

        # Add NE-WER stats
        stats.update({f"ne_{k}": v for k, v in ne_agg.summary().items()})

        return stats


def save_results_to_json(results: List[EvaluationResult], output_path: str):
    """Save results to JSONL file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")
    logger.info(f"Results saved to: {output_path}")
