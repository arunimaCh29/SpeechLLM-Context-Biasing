"""
WER Evaluator for SpeechLLM

This module provides functionality to calculate Word Error Rate (WER) by
transcribing audio samples using SpeechLLM and comparing them with ground truth text.
It supports parallel evaluation across languages and per-language output.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import jiwer
import Levenshtein
import numpy as np
import ray

from speechllm.config.config_loader import Config, load_config
from speechllm.evaluation.jsonl_dataset import JSONLDataset
from speechllm.logger import get_logger
from speechllm.schema.schemas import EvaluationResult, NEWERResult
from speechllm.speechllm_client import SpeechLLMClient

logger = get_logger(__name__, "wer_evaluator.log")

WER_TRANSFORM = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
    ]
)


# still processing in seq inside single language
@ray.remote
def _evaluate_language_remote(
    lang: str,
    samples: List[Dict],
    max_samples: Optional[int] = None,
    output_dir: Optional[str] = None,
) -> tuple:
    """
    Ray remote function to evaluate samples for a single language.

    Args:
        lang: Language code
        samples: List of sample dictionaries
        max_samples: Maximum samples to process
        output_dir: Output directory for results

    Returns:
        Tuple of (language_code, list of EvaluationResult)
    """
    # Create a local evaluator instance
    evaluator = WEREvaluator()

    logger.info(f"Evaluating {len(samples)} samples for language: {lang}")
    lang_results = []

    # Limit samples if specified
    samples_to_process = samples[:max_samples] if max_samples else samples

    for i, sample in enumerate(samples_to_process):
        result = evaluator.evaluate_sample(sample)
        lang_results.append(result)

        if (i + 1) % 10 == 0:
            logger.info(
                f"  {lang}: {i + 1}/{len(samples_to_process)} - WER: {result.wer:.4f}"
            )

    # Save results for this language if output_dir provided
    if output_dir:
        output_file = os.path.join(output_dir, f"results_{lang}.jsonl")
        save_results_to_json(lang_results, output_file)
        logger.info(f"Saved {len(lang_results)} results to {output_file}")

    return lang, lang_results


class NEWERAggregator:
    """Aggregates NE-WER results across multiple entities."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all counters."""
        self.word_ins = 0
        self.word_del = 0
        self.word_sub = 0
        self.word_hits = 0
        self.ref_words = 0
        self.char_ins = 0
        self.char_del = 0
        self.char_sub = 0
        self.ref_chars = 0
        self.total = 0
        self.exact_matches = 0
        self.results: List[NEWERResult] = []

    def add(self, r: Optional[NEWERResult]):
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

    def summary(self) -> Dict[str, Any]:
        """Generate summary statistics."""
        word_errors = self.word_ins + self.word_del + self.word_sub
        char_errors = self.char_ins + self.char_del + self.char_sub

        return {
            "total_entities": self.total,
            "exact_matches": self.exact_matches,
            "exact_match_rate": self.exact_matches / self.total if self.total else 0.0,
            "agg_word_wer": word_errors / self.ref_words if self.ref_words else 0.0,
            "avg_word_wer": float(np.mean([r.word_wer for r in self.results]))
            if self.results
            else 0.0,
            "word_ins": self.word_ins,
            "word_del": self.word_del,
            "word_sub": self.word_sub,
            "ref_words": self.ref_words,
            "agg_char_er": char_errors / self.ref_chars if self.ref_chars else 0.0,
            "avg_char_er": float(np.mean([r.char_er for r in self.results]))
            if self.results
            else 0.0,
            "char_ins": self.char_ins,
            "char_del": self.char_del,
            "char_sub": self.char_sub,
            "ref_chars": self.ref_chars,
        }


class WEREvaluator:
    """Evaluator for calculating WER on audio datasets."""

    def __init__(
        self,
        config_path: str = "config.yaml",
        use_camel: bool = False,
        camel_model_config: Optional[Dict] = None,
        client: Optional[SpeechLLMClient]= None,
    ):
        self.client = client
        self.config = self._load_config(config_path)
        self.ne_aggregator = NEWERAggregator()
        self.use_camel = use_camel
        self.camel_model_config = camel_model_config or {}

    def _load_config(self, config_path: str) -> Config:
        """Load configuration using Config class."""
        try:
            config = load_config(config_path)
            logger.info(f"Loaded config from {config_path}")
            return config

        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return Config({})

    def calculate_wer(self, reference: str, hypothesis: str) -> Dict:
        """Calculate WER using jiwer."""
        return jiwer.compute_measures(
            WER_TRANSFORM(reference), WER_TRANSFORM(hypothesis)
        )

    def calculate_ne_wer(self, entity: str, prediction: str) -> Optional[NEWERResult]:
        """Calculate NE-WER with word and character level metrics."""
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
        context_entities: Optional[str] = None,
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
            language_names = self.config.languages.get("language_names", {})
            if use_context and context_entities:
                prompt_template = prompts_cfg.get("context_prompts", {}).get(
                    "default", ""
                )
                prompt = prompt_template.format(
                    named_entities=context_entities,
                    language=language_names.get(lang_code, lang_code),
                )
            else:
                prompt_template = prompts_cfg.get("prompts", {}).get("default", "")
                prompt = prompt_template.format(
                    language=language_names.get(lang_code, lang_code)
                )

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
        context_entities: Optional[str] = None,
    ) -> List[EvaluationResult]:
        """Evaluate entire dataset."""
        self.ne_aggregator.reset()
        results = []

        n_samples = min(max_samples or len(dataset), len(dataset))

        for i in range(n_samples):
            sample = dataset[i]
            if sample.get("full_text_audio_path"):
                result = self.evaluate_sample(
                    sample,
                    use_context=use_context,
                    context_entities=context_entities,
                )
                results.append(result)
                logger.info(f"Sample {i + 1}/{n_samples}: WER = {result.wer:.4f}")

        return results

    def evaluate_jsonl(
        self,
        jsonl_path: str,
        output_dir: str,
        use_camel: bool = False,
        max_samples: Optional[int] = None,
        max_workers: int = 4,
    ) -> Dict[str, List[EvaluationResult]]:
        """
        Evaluate samples from JSONL file, grouped by language.

        Args:
            jsonl_path: Path to the JSONL metadata file
            output_dir: Directory to save results per language
            use_camel: Whether to use Camel AI for transcription
            max_samples: Maximum samples per language
            max_workers: Number of parallel workers

        Returns:
            Dictionary mapping language code to list of EvaluationResult
        """
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Load dataset
        dataset = JSONLDataset(jsonl_path=jsonl_path)

        # Group samples by language
        samples_by_lang = dataset.get_samples_by_language()
        logger.info(
            f"Found {len(samples_by_lang)} languages: {list(samples_by_lang.keys())}"
        )

        # Process each language in parallel using Ray
        results_by_lang: Dict[str, List[EvaluationResult]] = {}

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init(num_cpus=max_workers, ignore_reinit_error=True)

        # Submit Ray tasks for each language using module-level remote function
        futures = {
            _evaluate_language_remote.remote(
                lang, samples, max_samples, output_dir
            ): lang
            for lang, samples in samples_by_lang.items()
        }

        # Collect results
        for future in futures:
            lang = futures[future]
            try:
                lang_code, lang_results = ray.get(future)
                results_by_lang[lang_code] = lang_results
                logger.info(
                    f"Completed evaluation for {lang_code}: {len(lang_results)} samples"
                )
            except Exception as e:
                logger.error(f"Error evaluating language {lang}: {e}")

        # Save summary statistics
        summary = get_statistics_by_language(results_by_lang)
        summary_file = os.path.join(output_dir, "results_summary.json")
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Saved summary to {summary_file}")

        return results_by_lang


def get_statistics_by_language(
    results_by_lang: Dict[str, List[EvaluationResult]],
) -> Dict[str, Any]:
    """
    Calculate aggregate statistics grouped by language.

    Args:
        results_by_lang: Dictionary mapping language code to list of results

    Returns:
        Dictionary with per-language and overall statistics
    """
    overall_stats = {}

    # Per-language statistics
    for lang_code, lang_results in results_by_lang.items():
        if lang_results:
            overall_stats[lang_code] = get_statistics(lang_results)

    # Overall statistics (all languages combined)
    all_results = [r for results in results_by_lang.values() for r in results]
    if all_results:
        overall_stats["overall"] = get_statistics(all_results)

    return overall_stats


def get_statistics(results: List[EvaluationResult]) -> Dict[str, Any]:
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
        "avg_wer": float(np.mean(wers)) if wers else 0.0,
        "agg_wer": (total_sub + total_ins + total_del) / total_words
        if total_words
        else 0.0,
        "median_wer": float(np.median(wers)) if wers else 0.0,
        "min_wer": float(min(wers)) if wers else 0.0,
        "max_wer": float(max(wers)) if wers else 0.0,
        "total_sub": total_sub,
        "total_ins": total_ins,
        "total_del": total_del,
        "total_ref_words": total_words,
        "sample_count": len(results),
    }

    stats.update({f"ne_{k}": v for k, v in ne_agg.summary().items()})
    return stats


def save_results_to_json(results: List[EvaluationResult], output_path: str) -> None:
    """Save results to JSONL file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(r.model_dump_json() + "\n")
    logger.info(f"Results saved to: {output_path}")


def load_results_from_json(input_path: str) -> List[EvaluationResult]:
    """Load results from JSONL file."""
    results = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                results.append(EvaluationResult.model_validate_json(line))
            except Exception as e:
                logger.warning(f"Failed to parse line {line_num}: {e}")
    logger.info(f"Loaded {len(results)} results from: {input_path}")
    return results


def print_evaluation_summary(summary: Dict[str, Any]) -> None:
    """
    Print evaluation summary in a formatted way.

    Args:
        summary: Dictionary containing per-language and overall statistics
    """
    logger.info("\n" + "=" * 70)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 70)

    # Print per-language results
    for lang_code, stats in summary.items():
        if lang_code == "overall":
            continue

        logger.info(f"\n--- {lang_code.upper()} ---")
        if stats:
            logger.info(f"  Samples:     {stats.get('sample_count', 0)}")
            logger.info(f"  Avg WER:     {stats.get('avg_wer', 0):.4f}")
            logger.info(f"  Median WER:  {stats.get('median_wer', 0):.4f}")
            logger.info(f"  Min WER:     {stats.get('min_wer', 0):.4f}")
            logger.info(f"  Max WER:     {stats.get('max_wer', 0):.4f}")

            # NE-WER stats if available
            if "ne_word_wer" in stats:
                logger.info(f"  NE-WER:      {stats.get('ne_word_wer', 0):.4f}")
                logger.info(f"  NE Exact:    {stats.get('ne_exact_matches', 0)}")

    # Print overall results
    if "overall" in summary:
        stats = summary["overall"]
        logger.info(f"\n{'=' * 70}")
        logger.info("OVERALL")
        logger.info("=" * 70)
        logger.info(f"  Total Samples: {stats.get('sample_count', 0)}")
        logger.info(f"  Avg WER:       {stats.get('avg_wer', 0):.4f}")
        logger.info(f"  Median WER:    {stats.get('median_wer', 0):.4f}")
        logger.info(f"  Min WER:       {stats.get('min_wer', 0):.4f}")
        logger.info(f"  Max WER:       {stats.get('max_wer', 0):.4f}")

        # NE-WER stats if available
        if "ne_word_wer" in stats:
            logger.info(f"  NE-WER:        {stats.get('ne_word_wer', 0):.4f}")
            logger.info(f"  NE Exact:      {stats.get('ne_exact_matches', 0)}")

    logger.info("\n" + "=" * 70)
