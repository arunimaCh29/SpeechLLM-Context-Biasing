#!/usr/bin/env python3

"""
SpeechLLM Inference Pipeline

This script runs inference on audio datasets and saves the results
without performing evaluation.
"""

import argparse
import json
import sys
from pathlib import Path

# Add parent directory to path for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

from speechllm.audio_dataset import AudioDataset
from speechllm.inference_engine import SpeechLLMInferenceEngine
from speechllm.inference_models import InferenceBatch
from speechllm.logger import get_logger
from speechllm.speechllm_client import SpeechLLMClient
from speechllm.wer_evaluator import save_inference_batch_to_json

# Initialize logger
logger = get_logger(__name__, "inference.log")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SpeechLLM inference on audio datasets"
    )

    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Path to configuration file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/inference_results/inference_batch.json",
        help="Output file for inference results",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/audio-flamingo-3-hf",
        help="Model name to use (default: nvidia/audio-flamingo-3-hf)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to process (default: all)",
    )
    parser.add_argument(
        "--context_entities",
        type=str,
        default=None,
        help="Named entities to use for context (comma-separated)",
    )
    parser.add_argument(
        "--use_context",
        action="store_true",
        help="Use context in prompts",
    )
    parser.add_argument(
        "--secret_file",
        type=str,
        default="secret.txt",
        help="Path to Hugging Face secret file",
    )

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        logger.warning(f"Config file not found: {config_path}")
        return {}
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return {}


def main():
    """Main entry point for inference pipeline."""
    args = parse_args()

    logger.info("Starting SpeechLLM inference pipeline")

    # Load configuration
    config = load_config(args.config)
    
    # Initialize dataset
    logger.info("Loading dataset...")
    dataset = AudioDataset(config_path=args.config, generate_audio=False)
    logger.info(f"Dataset loaded with {len(dataset)} samples")

    # Initialize client and inference engine
    logger.info(f"Initializing SpeechLLM client with model: {args.model}")
    client = SpeechLLMClient(model_name=args.model, secret=args.secret_file)
    inference_engine = SpeechLLMInferenceEngine(client=client, config=config)

    # Prepare context entities if provided
    context_entities = None
    if args.context_entities:
        context_entities = args.context_entities
        logger.info(f"Using context entities: {context_entities}")

    # Run inference
    logger.info("Starting inference...")
    inference_batch = inference_engine.infer_dataset(
        dataset=dataset,
        max_samples=args.max_samples,
        use_context=args.use_context,
        context_entities=context_entities,
    )

    # Save results
    logger.info(f"Saving inference results to: {args.output}")
    save_inference_batch_to_json(inference_batch, args.output)

    # Print summary
    logger.info("Inference completed successfully!")
    logger.info(f"Total samples: {inference_batch.total_samples}")
    logger.info(f"Successful inferences: {inference_batch.successful_inferences}")
    logger.info(f"Failed inferences: {inference_batch.failed_inferences}")
    logger.info(f"Success rate: {inference_batch.get_success_rate():.2%}")
    logger.info(f"Model used: {inference_batch.model_name}")


if __name__ == "__main__":
    main()