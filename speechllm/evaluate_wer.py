#!/usr/bin/env python3


import os
import sys
import json
import argparse
import logging
from pathlib import Path

# Add parent directory to path for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

from logger import get_logger
from speechllm_client import SpeechLLMClient
from wer_evaluator import WEREvaluator, save_results_to_json
from audio_dataset import AudioDataset

# Initialize logger
logger = get_logger(__name__, 'evaluation.log')


def main():
    """Main entry point for WER evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate SpeechLLM using WER on audio datasets"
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
        default="data/eval_result/results.jsonl",
        help="Output file for results"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/audio-flamingo-3-hf",
        help="Model name to use (default: nvidia/audio-flamingo-3-hf)"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    logger.info(f"Starting WER evaluation")
    

    

    dataset = AudioDataset(config_path='config.yaml', generate_audio=False)
    client = SpeechLLMClient(model_name="nvidia/audio-flamingo-3-hf", secret="secret.txt")
    evaluator = WEREvaluator(client=client, config_path="config.yaml")
    results = evaluator.evaluate_dataset(dataset)
    
    # Save results
    save_results_to_json(
        results=results,
        output_path=args.output
    )
    

if __name__ == "__main__":
    main()
