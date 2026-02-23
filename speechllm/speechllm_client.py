"""
SpeechLLM Client using Transformers Library

This module provides a client for interacting with the AudioFlamingo-3 model
from NVIDIA via the Hugging Face transformers library.
"""

import os
import logging
from typing import Optional

from transformers import AutoProcessor, AudioFlamingo3ForConditionalGeneration
import torch

logger = logging.getLogger(__name__)


class SpeechLLMClient:
    """Client for interacting with AudioFlamingo-3 model via Hugging Face transformers"""
    
    def __init__(
        self,
        model_name: str = "nvidia/audio-flamingo-3-hf",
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
        
        # Load audio using librosa
        try:
            import librosa
            audio_array, sampling_rate = librosa.load(audio_path, sr=16000)  # 16kHz for AudioFlamingo
        except ImportError:
            raise ImportError("librosa is required for audio loading. Install with: pip install librosa")
        
        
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
            import librosa
            audio_array, sampling_rate = librosa.load(audio_path, sr=None)
            duration_ms = (len(audio_array) / sampling_rate) * 1000
            return duration_ms
        except Exception as e:
            logger.error(f"Error getting audio duration: {e}")
            return 0.0
