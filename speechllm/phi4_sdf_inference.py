#!/usr/bin/env python3
"""
Script to run inference on SDF dataset using Microsoft Phi-4-multimodal-instruct model
Tasks: ASR (Word Error Rate) and Emotion Recognition (Similarity)
"""

import os
import torch
import torchaudio
import numpy as np
import pandas as pd
import soundfile as sf
import io
import requests
from typing import Dict, List, Tuple, Optional
from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForCausalLM, GenerationConfig
from transformers import pipeline
from huggingface_login import huggingface_login
import jiwer  # For Word Error Rate calculation


class Phi4SDFInference:
    def __init__(self, secrets_file: str = "secrets.txt"):
        """
        Initialize the Phi-4 multimodal inference class
        
        Args:
            secrets_file: Path to Hugging Face secrets file
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Login to Hugging Face
        huggingface_login(secrets_file)
        
        # Initialize models (shared Phi-4 model)
        self.phi4_model = None
        self.phi4_processor = None
        self.generation_config = None
        
        # Define model path
        self.model_path = "microsoft/Phi-4-multimodal-instruct"
        
        # Define prompt structure
        self.user_prompt = '<|user|>'
        self.assistant_prompt = '<|assistant|>'
        self.prompt_suffix = '<|end|>'
        
        # Load the SDF dataset
        self.dataset = None

    def initialize_model(self):
        """
        Initialize the Phi-4 multimodal model and processor
        """
        print("Loading Phi-4 multimodal model...")
        
        try:
            # Load processor
            self.phi4_processor = AutoProcessor.from_pretrained(
                self.model_path, 
                trust_remote_code=True
            )
            
            # Load model
            self.phi4_model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                device_map="cuda" if torch.cuda.is_available() else "cpu",
                dtype="auto",
                trust_remote_code=True,
                _attn_implementation='flash_attention_2' if torch.cuda.is_available() else 'eager',
            )
            
            # Load generation config
            self.generation_config = GenerationConfig.from_pretrained(self.model_path)
            
            print("Phi-4 model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading Phi-4 model: {str(e)}")
            raise

    def load_sdf_dataset(self):
        """
        Load the SDF dataset from Hugging Face
        """
        try:
            print("Loading SDF dataset...")
            self.dataset = load_dataset("minghanw/sdf_dataset_en")
            print("Dataset loaded successfully!")
            return self.dataset
            
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            raise

    def process_audio_utterance(self, audio_array: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, int]:
        """
        Process audio utterance for model input
        
        Args:
            audio_array: Audio data as numpy array
            sample_rate: Sample rate of the audio
            
        Returns:
            Tuple of (processed_audio, sample_rate)
        """
        # Ensure audio is in the correct format (16kHz mono)
        if sample_rate != 16000:
            # Resample to 16kHz if needed
            audio_array = torchaudio.functional.resample(
                torch.from_numpy(audio_array), 
                sample_rate, 
                16000
            ).numpy()
            sample_rate = 16000
            
        return audio_array, sample_rate

    def asr_inference(self, audio_data: np.ndarray, sample_rate: int) -> str:
        """
        Perform ASR inference using Phi-4 multimodal model
        
        Args:
            audio_data: Audio data as numpy array
            sample_rate: Sample rate of the audio
            
        Returns:
            Transcribed text
        """
        # Process audio
        processed_audio, processed_sr = self.process_audio_utterance(audio_data, sample_rate)
        
        # Define ASR prompt
        speech_prompt = "Transcribe the audio to text."
        prompt = f'{self.user_prompt}<|audio_1|>{speech_prompt}{self.prompt_suffix}{self.assistant_prompt}'
        
        # Process with the model
        inputs = self.phi4_processor(
            text=prompt, 
            audios=[(processed_audio, processed_sr)], 
            return_tensors='pt'
        ).to(self.device)
        
        # Generate response
        with torch.no_grad():
            generate_ids = self.phi4_model.generate(
                **inputs,
                max_new_tokens=500,
                generation_config=self.generation_config,
            )
            
        # Extract generated text
        generate_ids = generate_ids[:, inputs['input_ids'].shape[1]:]
        response = self.phi4_processor.batch_decode(
            generate_ids, 
            skip_special_tokens=True, 
            clean_up_tokenization_spaces=False
        )[0]
        
        return response.strip()

    def calculate_wer(self, reference: str, hypothesis: str) -> float:
        """
        Calculate Word Error Rate between reference and hypothesis text
        
        Args:
            reference: Ground truth text
            hypothesis: Predicted text
            
        Returns:
            Word Error Rate (WER)
        """
        try:
            wer = jiwer.wer(reference, hypothesis)
            return wer
        except Exception as e:
            print(f"Error calculating WER: {str(e)}")
            return float('inf')

    def run_inference_on_sample(self, sample_data: Dict) -> Dict:
        """
        Run ASR inference on a single sample from the SDF dataset
        
        Args:
            sample_data: A single sample from the SDF dataset
            
        Returns:
            Dictionary with inference results
        """
        results = {
            'dialogue_id': sample_data.get('dialogue_id', None),
            'utterance_results': []
        }
        
        # Get audio data
        audio = sample_data['dialogue_audio_file']
        audio_array = audio['array']
        sample_rate = audio['sampling_rate']
        turn_lengths = sample_data['dialogue_audio']['turn_lengths']
        
        # Process each utterance
        for i, turn_length in enumerate(turn_lengths):
            # Calculate start and end indices for this utterance
            start_idx = sum(turn_lengths[:i])
            end_idx = start_idx + turn_length
            
            # Extract utterance audio
            utterance_audio = audio_array[start_idx:end_idx]
            
            # Get ground truth text
            ground_truth = sample_data['conversation']['utterances'][i]['text']
            
            # Perform ASR inference
            try:
                transcribed_text = self.asr_inference(utterance_audio, sample_rate)
                
                # Calculate WER
                wer = self.calculate_wer(ground_truth, transcribed_text)
                
                utterance_result = {
                    'turn_id': i,
                    'ground_truth': ground_truth,
                    'transcribed_text': transcribed_text,
                    'wer': wer
                }
                
                results['utterance_results'].append(utterance_result)
                
            except Exception as e:
                print(f"Error processing utterance {i}: {str(e)}")
                utterance_result = {
                    'turn_id': i,
                    'ground_truth': ground_truth,
                    'transcribed_text': "",
                    'wer': float('inf'),
                    'error': str(e)
                }
                results['utterance_results'].append(utterance_result)
                
        return results

    def run_inference_on_dataset(self, split: str = 'train', max_samples: int = 10) -> List[Dict]:
        """
        Run ASR inference on multiple samples from the SDF dataset
        
        Args:
            split: Dataset split to use ('train', 'validation', 'test')
            max_samples: Maximum number of samples to process
            
        Returns:
            List of inference results
        """
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load_sdf_dataset() first.")
            
        if split not in self.dataset:
            raise ValueError(f"Split '{split}' not found in dataset.")
            
        results = []
        dataset_split = self.dataset[split]
        
        print(f"Running inference on {min(max_samples, len(dataset_split))} samples from {split} split...")
        
        for i in range(min(max_samples, len(dataset_split))):
            print(f"Processing sample {i+1}/{min(max_samples, len(dataset_split))}")
            
            try:
                sample_data = dataset_split[i]
                sample_result = self.run_inference_on_sample(sample_data)
                results.append(sample_result)
                
            except Exception as e:
                print(f"Error processing sample {i}: {str(e)}")
                continue
                
        return results

    def print_results_summary(self, results: List[Dict]):
        """
        Print a summary of inference results
        
        Args:
            results: List of inference results
        """
        total_utterances = 0
        total_wer = 0.0
        valid_utterances = 0
        
        for sample_result in results:
            for utterance_result in sample_result['utterance_results']:
                if 'wer' in utterance_result and utterance_result['wer'] != float('inf'):
                    total_wer += utterance_result['wer']
                    valid_utterances += 1
                total_utterances += 1
                
        avg_wer = total_wer / valid_utterances if valid_utterances > 0 else float('inf')
        
        print("\n=== Inference Results Summary ===")
        print(f"Total samples processed: {len(results)}")
        print(f"Total utterances processed: {total_utterances}")
        print(f"Valid utterances: {valid_utterances}")
        print(f"Average WER: {avg_wer:.4f}")


def main():
    """
    Main function to demonstrate usage of the Phi-4 SDF inference class
    """
    print("=== Phi-4 SDF Inference Demo ===")
    
    # Initialize inference class
    inference = Phi4SDFInference(secrets_file="secrets.txt")
    
    # Initialize model
    inference.initialize_model()
    
    # Load dataset
    dataset = inference.load_sdf_dataset()
    
    # Run inference on a few samples
    results = inference.run_inference_on_dataset(split='train', max_samples=2)
    
    # Print results summary
    inference.print_results_summary(results)


if __name__ == "__main__":
    main()
