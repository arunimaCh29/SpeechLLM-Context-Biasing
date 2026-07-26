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

from speechllm.config.config_loader import load_config
from speechllm.evaluation.ray_evaluation import RayEvaluationEngine
from speechllm.evaluation.ray_inference import RayInferenceEngine
from speechllm.evaluation.entity_utils import (
    get_high_nwer_entities,
    format_context_entities,
    get_entity_phoneme_dict_from_results,
    format_context_entities_with_phoneme,
    load_sample_phoneme_context_from_log,
)
from speechllm.logger import get_logger

# Initialize logger
logger = get_logger(__name__, "run_ray_evaluation.log")



def generate_output_filename(
    output_dir: str, prefix: str, model_name: str, extension: str = "jsonl"
) -> str:
    """
    Generate output filename with timestamp and model name.

    Args:
        output_dir: Output directory path
        prefix: Filename prefix (e.g., 'transcriptions', 'evaluation_results')
        model_name: Model name (will be sanitized for filesystem)
        extension: File extension (default: jsonl)

    Returns:
        Full output file path
    """
    # Sanitize model name for filesystem (replace / and : with _)
    sanitized_model = model_name.replace("/", "_").replace(":", "_")
    filename = f"{prefix}_{sanitized_model}.{extension}"
    return os.path.join(output_dir, filename)


def get_input_files(input_path: str) -> list[str]:
    """
    Get list of input JSONL files from path (file or directory).

    Args:
        input_path: Path to input JSONL file or directory

    Returns:
        List of input file paths
    """
    if os.path.isfile(input_path):
        return [input_path]
    elif os.path.isdir(input_path):
        jsonl_files = []
        for filename in os.listdir(input_path):
            if filename.endswith(".jsonl"):
                jsonl_files.append(os.path.join(input_path, filename))
        return sorted(jsonl_files)
    else:
        raise ValueError(f"Input path does not exist: {input_path}")


def get_output_name_from_input(input_path: str) -> str:
    """
    Extract base name from input file path for generating output filenames.

    Args:
        input_path: Path to input file (e.g., /path/to/dataset.jsonl)

    Returns:
        Base name without extension (e.g., dataset)
    """
    basename = os.path.basename(input_path)
    # Remove .jsonl extension
    if basename.endswith(".jsonl"):
        return basename[:-6]
    return basename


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
        help="Path to input JSONL file or directory containing JSONL files (for inference) or transcriptions (for evaluation)",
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
        "--sample-context-log",
        type=str,
        default=None,
        help="Retrieval-log JSONL (retrieval_log_bias_<label>.jsonl). When set, "
        "each sample's retrieved entities+phonemes are injected as its per-sample "
        "context (replaces the eval-folder high-NE-WER context). Requires "
        "evaluation.use_context=true in the config.",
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
    context_entities: Optional[str] = None,
    sample_context_map: Optional[dict] = None,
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
        context_entities: Comma-separated named entities for context prompts

    Returns:
        Number of samples processed
    """
    logger.info("=" * 60)
    logger.info("Starting INFERENCE phase")
    if context_entities:
        logger.info(f"Using context entities: {context_entities[:100]}...")
    logger.info("=" * 60)

    # Initialize Ray inference engine
    inference_engine = RayInferenceEngine(
        config_path=config_path,
        num_workers=num_workers,
        num_gpus=num_gpus,
        context_entities=context_entities,
        sample_context_map=sample_context_map,
    )

    # Run inference 
    num_processed = inference_engine.transcribe(
        input_path=input_path,
        output_path=output_path,
        max_samples=max_samples,
    )

    # Shutdown Ray
    inference_engine.shutdown()

    logger.info(f"Inference complete: {len(num_processed)} samples processed")
    return len(num_processed)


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

    # Run evaluation
    num_evaluated = evaluation_engine.evaluate(
        input_path=input_path,
        output_path=output_path,
        max_samples=max_samples,
    )

    # Load and aggregate results
    results = []
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))


    # Shutdown Ray
    evaluation_engine.shutdown()

    logger.info(f"Evaluation complete: {len(num_evaluated)} samples evaluated")
    return len(num_evaluated)


def main():
    """Main entry point for Ray-based evaluation."""
    args = parse_args()

    # Load config to get model_name
    config = load_config(args.config)
    # Get model_name from config, fallback to CLI arg, then to default
    config_model = config.get("speechllm", {}).get("model")
    model_name = config_model or args.model
    
    logger.info(f"Using model: {model_name} (config: {config_model}, CLI: {args.model})")

    # Check if use_context is enabled
    use_context = config.get("evaluation", {}).get("use_context", False)
    nwer_threshold = config.get("evaluation", {}).get("nwer_threshold", 0.1)
    eval_folder = config.get("evaluation", {}).get("evaluation_folder", "data_persona/eval_results")
    
    # Check if phoneme_prompt is enabled
    phoneme_prompt = config.get("evaluation", {}).get("phoneme_prompt", False)
    
    if use_context:
        logger.info(f"use_context is enabled with threshold: {nwer_threshold}")
        logger.info(f"Evaluation folder: {eval_folder}")
    if phoneme_prompt:
        logger.info(f"phoneme_prompt is enabled")

    # Per-sample context replayed from a retrieval log. When present, it drives
    # each sample's context directly and the eval-folder high-NE-WER lookup below
    # is skipped (the two are mutually exclusive sources of context).
    sample_context_map = None
    if args.sample_context_log:
        if not use_context:
            logger.warning(
                "--sample-context-log set but evaluation.use_context is false; "
                "per-sample context will be ignored by the inference actor"
            )
        sample_context_map = load_sample_phoneme_context_from_log(args.sample_context_log)
        logger.info(
            f"Loaded per-sample context for {len(sample_context_map)} samples "
            f"from {args.sample_context_log}"
        )

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Get list of input files (single file or all JSONL files in directory)
    input_files = get_input_files(args.input)

    # For evaluation-only phase on a directory, restrict to files starting with "transcriptions"
    if args.phase == "evaluation" and os.path.isdir(args.input):
        input_files = [
            f for f in input_files
            if os.path.basename(f).startswith("transcriptions")
        ]
        logger.info(f"Evaluation phase: filtered to {len(input_files)} transcription file(s)")

    if not input_files:
        logger.error(f"No JSONL files found in: {args.input}")
        return 1

    logger.info("=" * 60)
    logger.info("SpeechLLM Ray-based Evaluation")
    logger.info("=" * 60)
    logger.info(f"Input path: {args.input}")
    logger.info(f"Input files: {len(input_files)} file(s)")
    for f in input_files:
        logger.info(f"  - {f}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Phase: {args.phase}")
    logger.info(f"Model: {model_name}")
    logger.info(f"Num workers: {args.num_workers}")
    logger.info(f"Num GPUs: {args.num_gpus}")
    logger.info(f"Max samples: {args.max_samples}")
    logger.info("=" * 60)

    total_inference = 0
    total_evaluation = 0

    try:
        for input_file in input_files:
            # Get base name from input file for output naming
            base_name = get_output_name_from_input(input_file)

            # Generate output filenames with timestamp, model name, and input file name
            if args.transcription_file:
                transcription_file = args.transcription_file
            else:
                transcription_file = generate_output_filename(
                    output_dir=args.output_dir,
                    prefix=f"transcriptions_{base_name}",
                    model_name=model_name,
                    extension="jsonl"
                )

            if args.evaluation_file:
                evaluation_file = args.evaluation_file
            else:
                evaluation_file = generate_output_filename(
                    output_dir=args.output_dir,
                    prefix=f"evaluation_results_{base_name}",
                    model_name=model_name,
                    extension="jsonl"
                )

            file_context_entities = None
            if use_context and sample_context_map is None and os.path.isdir(eval_folder):
                # Evaluation files are named: evaluation_results_{base_name}_{model_name}.jsonl
                sanitized_model = model_name.replace("/", "_").replace(":", "_")
                expected_eval_filename = f"evaluation_results_{base_name}_{sanitized_model}.jsonl"
                matching_eval_file = os.path.join(eval_folder, expected_eval_filename)
                
                if os.path.exists(matching_eval_file):
                    logger.info(f"Found evaluation file: {matching_eval_file}")
                    
                    if phoneme_prompt:
                        # Get entity:phoneme dictionary for high NE-WER entities
                        entity_phoneme_dict = get_entity_phoneme_dict_from_results(matching_eval_file, threshold=nwer_threshold)
                        if entity_phoneme_dict:
                            file_context_entities = format_context_entities_with_phoneme(entity_phoneme_dict)
                            logger.debug(file_context_entities)
                            logger.info(f"Collected {len(entity_phoneme_dict)} high NWER entities with phonemes for context from {base_name}")
                        else:
                            logger.info(f"No high NWER entities with phonemes found in {matching_eval_file}")
                    else:
                        # Original behavior: get entity names only
                        high_nwer_entities = get_high_nwer_entities(matching_eval_file, threshold=nwer_threshold)
                        if high_nwer_entities:
                            file_context_entities = format_context_entities(high_nwer_entities)
                            logger.info(f"Collected {len(high_nwer_entities)} high NWER entities for context from {base_name}")
                        else:
                            logger.info(f"No high NWER entities found in {matching_eval_file}")
                else:
                    logger.warning(f"Evaluation file not found: {expected_eval_filename} in {eval_folder}")

            logger.info("-" * 40)
            logger.info(f"Processing: {input_file}")
            logger.info(f"Transcription file: {transcription_file}")
            logger.info(f"Evaluation file: {evaluation_file}")
            if file_context_entities:
                logger.info(f"Using context entities: {file_context_entities[:100]}...")
            logger.info("-" * 40)

            if args.phase in ["inference", "both"]:
                # Run inference
                num_inference = run_inference(
                    input_path=input_file,
                    output_path=transcription_file,
                    config_path=args.config,
                    max_samples=args.max_samples,
                    num_workers=args.num_workers,
                    num_gpus=args.num_gpus,
                    batch_size=args.batch_size,
                    context_entities=file_context_entities,
                    sample_context_map=sample_context_map,
                )

                total_inference += num_inference
                logger.info(f"Inference complete: {num_inference} samples")

                # If running both phases, use transcription output as evaluation input
                if args.phase == "both":
                    eval_input = transcription_file
                else:
                    logger.info("Inference only - skipping evaluation")
                    continue
            else:
                # Evaluation only: input files ARE the transcription files
                eval_input = input_file
                # Derive evaluation output filename from transcription filename
                transcription_basename = os.path.basename(input_file)
                eval_basename = transcription_basename.replace("transcriptions_", "evaluation_results_", 1)
                evaluation_file = os.path.join(args.output_dir, eval_basename)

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

                total_evaluation += num_evaluation
                logger.info(f"Evaluation complete: {num_evaluation} samples")
                logger.info(f"Results saved to: {evaluation_file}")

        logger.info("=" * 60)
        logger.info(f"All phases complete!")
        logger.info(f"Total inference: {total_inference} samples")
        logger.info(f"Total evaluation: {total_evaluation} samples")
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
