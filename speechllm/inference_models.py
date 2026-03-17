"""
Inference Data Models for SpeechLLM

This module contains data models for SpeechLLM inference results,
separated from evaluation logic.
"""

from dataclasses import asdict
from typing import Dict, Optional
from pydantic import BaseModel, Field

from speechllm.speechllm_client import AudioTranscription


class InferenceResult(BaseModel):
    """Result from SpeechLLM inference for a single audio sample."""
    
    sample_id: str = Field(description="Unique identifier for the sample")
    audio_path: str = Field(description="Path to the audio file")
    ground_truth: str = Field(description="Ground truth transcription")
    language_code: str = Field(description="Language code (e.g., 'en', 'de')")
    named_entity: Optional[str] = Field(default=None, description="Named entity if present")
    audio_duration_ms: Optional[float] = Field(default=None, description="Audio duration in milliseconds")
    
    # Inference results
    transcription: AudioTranscription = Field(description="Transcription result from SpeechLLM")
    prompt_used: str = Field(description="Prompt used for inference")
    inference_timestamp: Optional[str] = Field(default=None, description="Timestamp of inference")
    
    # Model info
    model_name: str = Field(description="Model name used for inference")
    inference_time_ms: Optional[float] = Field(default=None, description="Time taken for inference in milliseconds")
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return asdict(self)


class InferenceBatch(BaseModel):
    """Batch of inference results."""
    
    results: list[InferenceResult] = Field(default_factory=list, description="List of inference results")
    model_name: str = Field(description="Model name used for all inferences")
    total_samples: int = Field(description="Total number of samples in batch")
    successful_inferences: int = Field(description="Number of successful inferences")
    failed_inferences: int = Field(description="Number of failed inferences")
    batch_timestamp: Optional[str] = Field(default=None, description="Timestamp when batch was created")
    
    def add_result(self, result: InferenceResult) -> None:
        """Add an inference result to the batch."""
        self.results.append(result)
        self.total_samples += 1
        if result.transcription.text:  # Consider successful if text is not empty
            self.successful_inferences += 1
        else:
            self.failed_inferences += 1
    
    def get_success_rate(self) -> float:
        """Get the success rate of inferences."""
        return self.successful_inferences / self.total_samples if self.total_samples > 0 else 0.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return asdict(self)