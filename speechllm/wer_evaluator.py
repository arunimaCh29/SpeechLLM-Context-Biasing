"""
WER Evaluator for SpeechLLM

This module provides functionality to calculate Word Error Rate (WER) by
transcribing audio samples using SpeechLLM and comparing them with ground truth text.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict

import numpy as np
import yaml
import jiwer

from speechllm_client import SpeechLLMClient

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Result of WER evaluation for a single sample"""
    sample_id: str
    ground_truth: str
    predicted: str
    wer: float
    reference_audio_path: Optional[str] = None
    audio_duration_ms: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


class WEREvaluator:
    """Evaluator for calculating WER on audio datasets"""
    
    def __init__(
        self,
        client: SpeechLLMClient,
        config_path: str = "config.yaml"
    ):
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
            'en': 'English', 'es': 'Spanish', 'fr': 'French',
            'de': 'German', 'it': 'Italian'
        }
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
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
        # and returns WER along with other metrics
        measures = jiwer.compute_measures(
            reference=reference,
            hypothesis=hypothesis,
            truth_transform=jiwer.Compose([
                jiwer.RemoveEmptyStrings(),
                jiwer.ToLowerCase(),
                jiwer.RemovePunctuation(),
                jiwer.Strip(),
                jiwer.SplitByWord()
            ]),
            hypothesis_transform=jiwer.Compose([
                jiwer.RemoveEmptyStrings(),
                jiwer.ToLowerCase(),
                jiwer.RemovePunctuation(),
                jiwer.Strip(),
                jiwer.SplitByWord()
            ])
        )
        return measures['wer']
    
    def evaluate_sample(
        self,
        sample: Dict[str, Any],
        audio_column: str = 'full_text_audio_path'
    ) -> EvaluationResult:
        """
        Evaluate a single sample.
        
        Args:
            sample: Sample dictionary from AudioDataset
            audio_column: Which audio path to use
            
        Returns:
            EvaluationResult with WER
        """
        ground_truth = sample.get('text', '')
        audio_path = sample.get(audio_column, '')
        sample_id = sample.get('sample_id', 'unknown')
   
        if not audio_path or not os.path.exists(audio_path):
            logger.warning(f"Audio file not found for sample {sample_id}: {audio_path}")
            return EvaluationResult(
                sample_id=sample_id,
                ground_truth=ground_truth,
                predicted="",
                wer=1.0,
                reference_audio_path=audio_path
            )
        
        # Get audio duration
        audio_duration = self.client.get_audio_duration(audio_path)
        
        # Determine language for prompt
        language_code = sample.get('language_1', 'en')
        language_name = self.language_names.get(language_code, 'English')
        
        # Transcribe audio
        prompt = f"Please transcribe the audio content in {language_name}."
        predicted = self.client.transcribe_audio(audio_path, prompt=prompt)
        
        # Calculate WER
        wer = self.calculate_wer(ground_truth, predicted)
        
        return EvaluationResult(
            sample_id=sample_id,
            ground_truth=ground_truth,
            predicted=predicted,
            wer=wer,
            reference_audio_path=audio_path,
            audio_duration_ms=audio_duration
        )
    
    def evaluate_dataset(
        self,
        dataset: Any,
        max_samples: Optional[int] = None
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
        
        # Handle both AudioDataset and HuggingFace Dataset
        if hasattr(dataset, '__len__') and hasattr(dataset, '__getitem__'):
            dataset_len = len(dataset)
            samples_to_eval = min(max_samples or dataset_len, dataset_len)
            
            for i in range(samples_to_eval):
                sample = dataset[i]
                result = self.evaluate_sample(sample)
                results.append(result)
                
                logger.info(f"Sample {i+1}/{samples_to_eval}: WER = {result.wer:.4f}")
        else:
            logger.error("Invalid dataset format")
        
        return results
    
    def calculate_average_wer(self, results: List[EvaluationResult]) -> Dict[str, float]:
        """
        Calculate average WER and statistics.
        
        Args:
            results: List of EvaluationResult objects
            
        Returns:
            Dictionary with WER statistics
        """
        if not results:
            return {
                'average_wer': 0.0,
                'median_wer': 0.0,
                'min_wer': 0.0,
                'max_wer': 0.0,
                'sample_count': 0
            }
        
        wers = [r.wer for r in results if r.predicted]
        
        return {
            'average_wer': float(np.mean(wers)),
            'median_wer': float(np.median(wers)),
            'min_wer': float(min(wers)),
            'max_wer': float(max(wers)),
            'sample_count': len(wers)
        }


def load_audio_dataset_from_json(
    json_file_path: str,
    config_path: str = "config.yaml",
    generate_audio: bool = False
):
    """
    Load an audio dataset from a JSON file.
    
    Args:
        json_file_path: Path to JSON file
        config_path: Path to config file
        generate_audio: Whether to generate audio
        
    Returns:
        AudioDataset instance
    """
    import sys
    from pathlib import Path
    
    # Add parent directory to path for imports
    script_dir = Path(__file__).parent
    sys.path.insert(0, str(script_dir))
    
    from audio_dataset import AudioDataset
    
    return AudioDataset(
        json_file_path=json_file_path,
        config_path=config_path,
        generate_audio=generate_audio
    )


def save_results_to_json(
    results: List[EvaluationResult],
    output_path: str,
    statistics: Optional[Dict[str, float]] = None,
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Save evaluation results to a JSON file.
    
    Args:
        results: List of EvaluationResult objects
        output_path: Path to output JSON file
        statistics: Optional statistics dictionary
        metadata: Optional metadata dictionary
    """
    output = {
        'results': [r.to_dict() for r in results],
        'statistics': statistics or {},
        'metadata': metadata or {}
    }
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Results saved to: {output_path}")
