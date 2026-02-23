#!/usr/bin/env python3
"""
WER Evaluator for SpeechLLM

This script uses the AudioFlamingo-3 model via Hugging Face transformers library
and calculates Word Error Rate (WER) by transcribing audio samples and comparing
them with ground truth text.

Usage:
    python evaluate_wer.py --json-file data_sample_en/de_en_english_entities_100.json
                           --config config.yaml
                           --output results.json
                           --model nvidia/audio-flamingo-3-hf

Or using the module:
    from speechllm import SpeechLLMClient, WEREvaluator, load_audio_dataset_from_json
    
    client = SpeechLLMClient(model_name="nvidia/audio-flamingo-3-hf")
    evaluator = WEREvaluator(client=client, config_path="config.yaml")
    dataset = load_audio_dataset_from_json(json_file_path="data.json", generate_audio=False)
    results = evaluator.evaluate_dataset(dataset)
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path

# Add parent directory to path for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

from speechllm_client import SpeechLLMClient
from wer_evaluator import WEREvaluator, load_audio_dataset_from_json, save_results_to_json


def main():
    """Main entry point for WER evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate SpeechLLM using WER on audio datasets"
    )
    parser.add_argument(
        "--json-file",
        type=str,
        required=True,
        help="Path to JSON file containing audio samples"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="wer_results.json",
        help="Output file for results"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/audio-flamingo-3-hf",
        help="Model name to use (default: nvidia/audio-flamingo-3-hf)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run the model on ('cuda' or 'cpu'). Defaults to CUDA if available."
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to evaluate"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Starting WER evaluation for: {args.json_file}")
    
    # Initialize SpeechLLM client
    client = SpeechLLMClient(
        model_name=args.model,
        device=args.device
    )
    
    # Initialize evaluator
    evaluator = WEREvaluator(
        client=client,
        config_path=args.config
    )
    
    # Load dataset
    logger.info("Loading audio dataset...")
    dataset = load_audio_dataset_from_json(
        json_file_path=args.json_file,
        config_path=args.config,
        generate_audio=False
    )
    
    logger.info(f"Loaded {len(dataset)} samples")
    
    # Evaluate dataset
    logger.info("Evaluating dataset...")
    results = evaluator.evaluate_dataset(
        dataset,
        max_samples=args.max_samples
    )
    
    # Calculate statistics
    stats = evaluator.calculate_average_wer(results)
    
    # Prepare metadata
    metadata = {
        'dataset': args.json_file,
        'model': args.model,
        'device': args.device,
        'total_samples': len(dataset),
        'evaluated_samples': len(results),
        'max_samples': args.max_samples
    }
    
    # Save results
    save_results_to_json(
        results=results,
        output_path=args.output,
        statistics=stats,
        metadata=metadata
    )
    
    logger.info(f"Average WER: {stats['average_wer']:.4f}")
    logger.info(f"Median WER: {stats['median_wer']:.4f}")
    logger.info(f"Min WER: {stats['min_wer']:.4f}")
    logger.info(f"Max WER: {stats['max_wer']:.4f}")
    
    return stats


if __name__ == "__main__":
    main()
