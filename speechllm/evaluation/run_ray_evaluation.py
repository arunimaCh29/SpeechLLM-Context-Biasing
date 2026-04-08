#!/usr/bin/env python3
"""
Ray-based Evaluation Runner for SpeechLLM

This script runs WER/NE-WER evaluation on SpeechLLM transcriptions using
Ray for parallel processing. It supports both inference and evaluation phases,
or can run both in a single pipeline.

Usage:
    # Run both phases (inference + evaluation)
    python -m speechllm.evaluation.run_ray_evaluation \
        --input data_persona/generated/final_dataset.jsonl \
        --output-dir data_persona/eval_results \
        --phase both \
        --num-workers 4

    # Run inference only
    python -m speechllm.evaluation.run_ray_evaluation \
        --input data_persona/generated/final_dataset.jsonl \
        --output-dir data_persona/eval_results \
        --phase inference \
        --num-workers 4

    # Run evaluation only
    python -m speechllm.evaluation.run_ray_evaluation \
        --input data_persona/eval_results/transcriptions.jsonl \
        --output-dir data_persona/eval_results \
        --phase evaluation \
        --num-workers 4
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import ray

# Add parent directory to path for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir.parent.parent))

from speechllm.evaluation.ray_evaluation import RayEvaluationEngine
from speechllm.evaluation.ray_inference import RayInferenceEngine
from speechllm.logger import get_logger

# Initialize logger
logger = get_logger(__name__, "run_ray_evaluation.log")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Ray-based WER/NE-WER evaluation on SpeechLLM transcriptions"
    )

    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input JSONL metadata file (for inference) or transcriptions (for evaluation)",
    )

    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="data_persona/eval_results",
        help="Output directory for results (default: data_persona/eval_results)",
    )

    parser.add_argument(
        "--phase",
        type=str,
        choices=["inference", "evaluation", "both"],
        default="both",
        help="Evaluation phase: 'inference' (transcribe audio), 'evaluation' (calculate WER), or 'both' (default)",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/audio-flamingo-3-hf",
        help="Model name for SpeechLLMClient (default: nvidia/audio-flamingo-3-hf)",
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples to process (default: all)",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="speechllm/config/config.yaml",
        help="Config file path (default: config.yaml)",
    )

    parser.add_argument(
        "--num-workers", type=int, default=4, help="Number of Ray workers (default: 4)"
    )

    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="Number of GPUs to use for inference (default: 1)",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=48,
        help="Batch size for processing (default: 48)",
    )

    parser.add_argument(
        "--transcription-file",
        type=str,
        default=None,
        help="Output file for transcriptions (default: <output-dir>/transcriptions.jsonl)",
    )

    parser.add_argument(
        "--evaluation-file",
        type=str,
        default=None,
        help="Output file for evaluation results (default: <output-dir>/evaluation_results.jsonl)",
    )

    return parser.parse_args()


def run_inference(
    input_path: str,
    output_path: str,
    config_path: str,
    max_samples: Optional[int],
    num_workers: int,
    num_gpus: int,
    batch_size: int,
) -> int:
    """
    Run inference phase: transcribe audio files.

    Args:
        input_path: Path to input JSONL with audio metadata
        output_path: Path to output JSONL for transcriptions
        model_name: Model name for SpeechLLM
        config_path: Config file path
        max_samples: Maximum samples
        num_workers: Number of Ray workers
        num_gpus: Number of GPUs
        batch_size: Batch size

    Returns:
        Number of samples processed
    """
    logger.info("=" * 60)
    logger.info("Starting INFERENCE phase")
    logger.info("=" * 60)

    # Initialize Ray inference engine
    inference_engine = RayInferenceEngine(
        config_path=config_path,
        num_workers=num_workers,
        num_gpus=num_gpus,
    )

    # Progress callback
    def progress_callback(completed: int, total: int):
        logger.info(
            f"Progress: {completed}/{total} samples ({100 * completed / total:.1f}%)"
        )

    # Run inference
    num_processed = inference_engine.transcribe(
        input_path=input_path,
        output_path=output_path,
        max_samples=max_samples,
        progress_callback=progress_callback,
    )

    # Shutdown Ray
    inference_engine.shutdown()

    logger.info(f"Inference complete: {num_processed} samples processed")
    return num_processed


def run_evaluation(
    input_path: str,
    output_path: str,
    max_samples: Optional[int],
    num_workers: int,
    batch_size: int,
) -> int:
    """
    Run evaluation phase: calculate WER/NE-WER.

    Args:
        input_path: Path to input JSONL with transcriptions
        output_path: Path to output JSONL for evaluation results
        language_codes: Languages to process
        max_samples: Maximum samples
        num_workers: Number of Ray workers
        batch_size: Batch size

    Returns:
        Number of samples evaluated
    """
    logger.info("=" * 60)
    logger.info("Starting EVALUATION phase")
    logger.info("=" * 60)

    # Initialize Ray evaluation engine
    evaluation_engine = RayEvaluationEngine(
        num_workers=num_workers,
    )

    # Progress callback
    def progress_callback(completed: int, total: int):
        logger.info(
            f"Progress: {completed}/{total} samples ({100 * completed / total:.1f}%)"
        )

    # Run evaluation
    num_evaluated = evaluation_engine.evaluate(
        input_path=input_path,
        output_path=output_path,
        max_samples=max_samples,
        progress_callback=progress_callback,
    )

    # Load and aggregate results
    results = []
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))


    # Shutdown Ray
    evaluation_engine.shutdown()

    logger.info(f"Evaluation complete: {num_evaluated} samples evaluated")
    return num_evaluated


def main():
    """Main entry point for Ray-based evaluation."""
    args = parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Determine output files
    transcription_file = args.transcription_file or os.path.join(
        args.output_dir, "transcriptions.jsonl"
    )
    evaluation_file = args.evaluation_file or os.path.join(
        args.output_dir, "evaluation_results.jsonl"
    )

    logger.info("=" * 60)
    logger.info("SpeechLLM Ray-based Evaluation")
    logger.info("=" * 60)
    logger.info(f"Input: {args.input}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Phase: {args.phase}")
    logger.info(f"Num workers: {args.num_workers}")
    logger.info(f"Num GPUs: {args.num_gpus}")
    logger.info(f"Max samples: {args.max_samples}")
    logger.info("=" * 60)

    try:
        if args.phase in ["inference", "both"]:
            # Run inference
            num_inference = run_inference(
                input_path=args.input,
                output_path=transcription_file,
                config_path=args.config,
                max_samples=args.max_samples,
                num_workers=args.num_workers,
                num_gpus=args.num_gpus,
                batch_size=args.batch_size,
            )

            logger.info(f"Inference phase complete: {num_inference} samples")

            # If running both phases, use transcription output as evaluation input
            if args.phase == "both":
                eval_input = transcription_file
            else:
                logger.info("Inference only - skipping evaluation")
                return 0
        else:
            # Evaluation only
            eval_input = args.input

        if args.phase in ["evaluation", "both"]:
            # Run evaluation
            logger.debug('Evaluation started')
            num_evaluation = run_evaluation(
                input_path=eval_input,
                output_path=evaluation_file,
                max_samples=args.max_samples,
                num_workers=args.num_workers,
                batch_size=args.batch_size,
            )

            logger.info(f"Evaluation phase complete: {num_evaluation} samples")
            logger.info(f"Results saved to: {evaluation_file}")

        logger.info("=" * 60)
        logger.info("All phases complete!")
        logger.info("=" * 60)

        return 0

    except Exception as e:
        logger.error(f"Error during evaluation: {e}", exc_info=True)
        return 1
    finally:
        # Ensure Ray is shutdown
        if ray.is_initialized():
            ray.shutdown()
            logger.info("Ray cluster shutdown")


if __name__ == "__main__":
    sys.exit(main())
