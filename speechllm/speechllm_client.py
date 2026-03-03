"""
SpeechLLM Client using Transformers Library

This module provides a client for interacting with the AudioFlamingo-3 model
from NVIDIA via the Hugging Face transformers library.
"""

import os
import logging
from typing import Optional
import librosa

from transformers import AutoProcessor, AudioFlamingo3ForConditionalGeneration
import torch
from huggingface_login import huggingface_login
from logger import get_logger

# Initialize logger
logger = get_logger(__name__, 'speech_client.log')


class SpeechLLMClient:
    """Client for interacting with AudioFlamingo-3 model via Hugging Face transformers"""
    
    def __init__(
        self,
        model_name: str = "nvidia/audio-flamingo-3-hf",
        secret: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None
    ):
        """
        Initialize the SpeechLLM client with AudioFlamingo-3 model.
        
        Args:
            model_name: Model name to use for inference (default: nvidia/audio-flamingo-3-hf)
            device: Device to run the model on ('cuda' or 'cpu'). Defaults to CUDA if available.
            dtype: Data type for inference. Defaults to torch.bfloat16 for CUDA, torch.float32 for CPU.
        """
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype if dtype else (torch.bfloat16 if self.device == "cuda" else torch.float32)
        
        logger.info(f"Loading AudioFlamingo-3 model: {model_name}")
        logger.info(f"Using device: {self.device}, dtype: {self.dtype}")
        if secret:
            huggingface_login(secret)
        # Load processor
        self.processor = AutoProcessor.from_pretrained(model_name)
        
        # Load model
        self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
            model_name,
            device_map="auto" if self.device == "cuda" else None
        )
        
        self.model.eval()
        logger.info("AudioFlamingo-3 model loaded successfully")
    
    def transcribe_audio(
        self,
        audio_path: str,
        prompt: str = "Transcribe the audio content.",
        language: Optional[str] = None
    ) -> str:
        """
        Transcribe audio using AudioFlamingo-3.
        
        Args:
            audio_path: Path to the audio file
            prompt: Prompt for transcription
            language: Optional language code for the audio
            
        Returns:
            Transcribed text
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        
        inputs = self.processor.apply_transcription_request(audio=audio_path).to(self.model.device)
    
        
        # Generate output
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=1000
            )
        
        # Decode output
        transcribed_text = self.processor.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True, strip_prefix=True)

    
        return transcribed_text[0].strip()
    
    def transcribe_with_chat_template(
        self,
        audio_path: str,
        prompt: str = "Transcribe the input speech.",
        max_new_tokens: int = 1000
    ) -> str:
        """
        Transcribe audio using chat template approach with AudioFlamingo-3.
        
        This method uses the processor's apply_chat_template to format the
        input with both text and audio content, then generates the transcription.
        
        Args:
            audio_path: Path to the audio file
            prompt: Prompt for transcription (default: "Transcribe the input speech.")
            max_new_tokens: Maximum number of new tokens to generate (default: 500)
            
        Returns:
            Transcribed text
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Create conversation with chat template format
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "audio", "path": audio_path},
                ],
            }
        ]
        
        # Apply chat template
        inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        ).to(self.model.device)
        
        # Generate output
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        
        # Decode output - only decode the generated tokens, not the input tokens
        decoded_outputs = self.processor.batch_decode(
            generated_ids[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        
        return decoded_outputs[0].strip()
    
    def get_audio_duration(self, audio_path: str) -> float:
        """
        Get audio duration in milliseconds.
        
        Args:
            audio_path: Path to the audio file
            
        Returns:
            Duration in milliseconds, or 0.0 if error
        """
        if not os.path.exists(audio_path):
            return 0.0
        try:
            
            audio_array, sampling_rate = librosa.load(audio_path, sr=None)
            duration_ms = (len(audio_array) / sampling_rate) * 1000
            return duration_ms
        except Exception as e:
            logger.error(f"Error getting audio duration: {e}")
            return 0.0
