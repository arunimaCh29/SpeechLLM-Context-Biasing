#!/usr/bin/env python3


import argparse
import json
import sys
from pathlib import Path

from speechllm.milestone1.wer_ne import (
    WEREvaluator,
    get_statistics,
    load_results_from_json,
    save_results_to_json,
)

# Add parent directory to path for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

from speechllm.milestone1.audio_dataset import AudioDataset

from speechllm.logger import get_logger
from speechllm.milestone1.speechllm_client import SpeechLLMClient

# Initialize logger
logger = get_logger(__name__, "evaluation_m.log")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SpeechLLM using WER on audio datasets"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/eval_result/results.jsonl",
        help="Output file for results",
    )
    parser.add_argument(
        "--stats_output",
        type=str,
        default="data/eval_result/results.jsonl",
        help="Stats Output file for results",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/audio-flamingo-3-hf",
        help="Model name to use (default: nvidia/audio-flamingo-3-hf)",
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
        "--context_eval",
        action="store_true",
        help="Do context evaluation after baseline results are generated",
    )
    parser.add_argument(
        "--stats_eval",
        action="store_true",
        help="Only calculate stats for the inference output generated, need to provide result_file for the calculation",
    )
    parser.add_argument(
        "--generated_data",
        type=str,
        default=None,
        help="Path to generated JSONL files folder (e.g., data_persona/generated)",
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
    """Main entry point for WER evaluation."""
    args = parse_args()

    logger.info("Starting WER evaluation")

    if args.stats_eval:
        if args.result_file:
            results = load_results_from_json(args.result_file)
        else:
            logger.debug(
                "Result file not provided, use option --result_file to provide the generated output"
            )

    else:
        dataset = AudioDataset(
            config_path=args.config,
            generate_audio=False,
            generated_data_path=args.generated_data,
        )
        client = SpeechLLMClient(
            model_name=args.model,
            secret="secrets/hf_token.txt",
            config_path="../../config.yaml",
        )
        evaluator = WEREvaluator(client=client, config_path=args.config)

        if args.context_eval:
            if args.result_file:
                high_nwer_entities = get_high_nwer_entities(
                    args.result_file,
                    threshold=args.threshold,
                )
                if high_nwer_entities:
                    entity_string = ", ".join(sorted(high_nwer_entities))
                    logger.debug(
                        f"High NE-WER entities (>{args.threshold}): {entity_string}",
                    )
                    results = evaluator.evaluate_dataset(
                        dataset=dataset,
                        use_context=True,
                        context_entities=entity_string,
                    )
                else:
                    logger.warning(
                        "No high NE-WER entities found, using without contextual biasing"
                    )
                    results = evaluator.evaluate_dataset(dataset)
            else:
                logger.error(
                    "Result file path required for context evaluation with --result_file argument"
                )
                sys.exit(1)
        else:
            results = evaluator.evaluate_dataset(dataset)#, max_samples=2)

        # Save results
        save_results_to_json(results=results, output_path=args.output)

    stats = get_statistics(results)
    op = args.stats_output
    Path(op).parent.mkdir(parents=True, exist_ok=True)
    with open(op, "w", encoding="utf-8") as f:
        logger.debug(stats)
        f.write(json.dumps(stats, ensure_ascii=False) + "\n")
    logger.info(f"Stat results saved to: {op}")


if __name__ == "__main__":
    main()
