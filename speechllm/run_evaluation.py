#!/usr/bin/env python3

"""
SpeechLLM Evaluation Pipeline

This script evaluates pre-generated inference results and calculates WER metrics.
"""

import argparse
import json
import sys
from pathlib import Path

# Add parent directory to path for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

from speechllm.wer_evaluator import (
    WEREvaluator,
    EvaluationResult,
    load_inference_batch_from_json,
    load_results_from_json,
    save_results_to_json,
)
from speechllm.logger import get_logger

# Initialize logger
logger = get_logger(__name__, "evaluation.log")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SpeechLLM inference results using WER"
    )

    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Path to configuration file"
    )
    parser.add_argument(
        "--inference_input",
        type=str,
        default=None,
        help="Path to inference batch JSON file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/eval_result/evaluation_results.jsonl",
        help="Output file for evaluation results",
    )
    parser.add_argument(
        "--stats_output",
        type=str,
        default="data/eval_result/evaluation_stats.json",
        help="Output file for evaluation statistics",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="NE-WER threshold for filtering high NE-WER entities (default: 0.1)",
    )
    parser.add_argument(
        "--result_file",
        type=str,
        default=None,
        help="Path to result file for filtering high NE-WER entities",
    )
    parser.add_argument(
        "--stats_only",
        action="store_true",
        help="Only calculate stats for existing evaluation results",
    )

    return parser.parse_args()


def get_high_nwer_entities(result_file: str, threshold: float = 0.1) -> set:
    """
    Read result file and filter named entities with NE-WER above threshold.

    Args:
        result_file: Path to JSONL file containing evaluation results
        threshold: NE-WER threshold (default: 0.1)

    Returns:
        Set of unique named entities with NE-WER > threshold
    """
    high_nwer_entities = set()

    try:
        with open(result_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    result = json.loads(line)
                    named_entity = result.get("named_entity")
                    named_entity_wer = result.get("ne_wer")

                    if named_entity is not None and named_entity_wer is not None:
                        if named_entity_wer.get("char_er") > threshold:
                            high_nwer_entities.add(named_entity)
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse line: {line}, error: {e}")
                    continue
    except FileNotFoundError:
        logger.error(f"Result file not found: {result_file}")
        return set()
    except Exception as e:
        logger.error(f"Error reading result file: {e}")
        return set()

    logger.info(f"Found {len(high_nwer_entities)} entities with NE-WER > {threshold}")
    return high_nwer_entities


def main():
    """Main entry point for evaluation pipeline."""
    args = parse_args()

    logger.info("Starting SpeechLLM evaluation pipeline")

    if args.stats_only:
        # Load existing evaluation results and calculate stats
        if not args.result_file:
            logger.error("Result file required for stats-only mode with --result_file argument")
            sys.exit(1)
        
        logger.info(f"Loading evaluation results from: {args.result_file}")
        results = load_results_from_json(args.result_file)
        logger.info(f"Loaded {len(results)} evaluation results")
        
    else:
        # Load inference results and evaluate them
        if not args.inference_input:
            logger.error("Inference input file required with --inference_input argument")
            sys.exit(1)
        
        logger.info(f"Loading inference batch from: {args.inference_input}")
        inference_batch = load_inference_batch_from_json(args.inference_input)
        logger.info(f"Loaded inference batch with {len(inference_batch.results)} results")
        
        # Initialize evaluator
        evaluator = WEREvaluator(config_path=args.config)
        
        # Evaluate inference results
        logger.info("Evaluating inference results...")
        results = evaluator.evaluate_inference_batch(inference_batch)
        
        # Save evaluation results
        logger.info(f"Saving evaluation results to: {args.output}")
        save_results_to_json(results, args.output)

    # Calculate and save statistics
    logger.info("Calculating evaluation statistics...")
    evaluator = WEREvaluator(config_path=args.config)
    stats = evaluator.get_statistics(results)
    
    # Save statistics
    logger.info(f"Saving evaluation statistics to: {args.stats_output}")
    Path(args.stats_output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats_output, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    # Print summary
    logger.info("Evaluation completed successfully!")
    logger.info(f"Total samples evaluated: {stats.get('sample_count', 0)}")
    logger.info(f"Average WER: {stats.get('avg_wer', 0):.4f}")
    logger.info(f"Aggregate WER: {stats.get('agg_wer', 0):.4f}")
    logger.info(f"Median WER: {stats.get('median_wer', 0):.4f}")
    
    if 'ne_total_entities' in stats:
        logger.info(f"Named entities evaluated: {stats.get('ne_total_entities', 0)}")
        logger.info(f"NE exact match rate: {stats.get('ne_exact_match_rate', 0):.2%}")
        logger.info(f"Average NE word WER: {stats.get('ne_avg_word_wer', 0):.4f}")
        logger.info(f"Average NE char error rate: {stats.get('ne_avg_char_er', 0):.4f}")


if __name__ == "__main__":
    main()