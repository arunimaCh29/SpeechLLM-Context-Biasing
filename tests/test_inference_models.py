"""Tests for inference_models.py module."""

import json
import pytest
from datetime import datetime
from pathlib import Path

from speechllm.inference_models import InferenceResult, InferenceBatch
from speechllm.speechllm_client import AudioTranscription


class TestInferenceResult:
    """Tests for InferenceResult Pydantic model."""

    def test_default_values(self):
        """Default values are correct."""
        transcription = AudioTranscription(text="hello world", language="en")
        result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello world",
            language_code="en",
            transcription=transcription,
            prompt_used="Transcribe the audio",
            model_name="test-model"
        )
        
        assert result.sample_id == "test_1"
        assert result.audio_path == "/path/to/audio.wav"
        assert result.ground_truth == "hello world"
        assert result.language_code == "en"
        assert result.transcription.text == "hello world"
        assert result.transcription.language == "en"
        assert result.prompt_used == "Transcribe the audio"
        assert result.model_name == "test-model"
        assert result.named_entity is None
        assert result.audio_duration_ms is None
        assert result.inference_timestamp is None
        assert result.inference_time_ms is None

    def test_with_all_fields(self):
        """All fields are set correctly."""
        transcription = AudioTranscription(text="hello world", language="en")
        result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello world",
            language_code="en",
            named_entity="John",
            audio_duration_ms=1500.0,
            transcription=transcription,
            prompt_used="Transcribe the audio",
            inference_timestamp="2023-01-01T00:00:00",
            model_name="test-model",
            inference_time_ms=500.0,
        )
        
        assert result.named_entity == "John"
        assert result.audio_duration_ms == 1500.0
        assert result.inference_timestamp == "2023-01-01T00:00:00"
        assert result.inference_time_ms == 500.0

    def test_to_dict(self):
        """Convert to dictionary for serialization."""
        transcription = AudioTranscription(text="hello world", language="en")
        result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello world",
            language_code="en",
            transcription=transcription,
            prompt_used="Transcribe the audio",
            model_name="test-model"
        )
        
        result_dict = result.to_dict()
        
        assert result_dict["sample_id"] == "test_1"
        assert result_dict["audio_path"] == "/path/to/audio.wav"
        assert result_dict["ground_truth"] == "hello world"
        assert result_dict["language_code"] == "en"
        assert result_dict["transcription"]["text"] == "hello world"
        assert result_dict["transcription"]["language"] == "en"
        assert result_dict["prompt_used"] == "Transcribe the audio"
        assert result_dict["model_name"] == "test-model"


class TestInferenceBatch:
    """Tests for InferenceBatch Pydantic model."""

    def test_default_values(self):
        """Default values are correct."""
        batch = InferenceBatch(
            model_name="test-model",
            total_samples=0,
            successful_inferences=0,
            failed_inferences=0,
        )
        
        assert batch.model_name == "test-model"
        assert batch.total_samples == 0
        assert batch.successful_inferences == 0
        assert batch.failed_inferences == 0
        assert batch.results == []
        assert batch.batch_timestamp is None

    def test_add_result_successful(self):
        """Add successful inference result."""
        batch = InferenceBatch(
            model_name="test-model",
            total_samples=0,
            successful_inferences=0,
            failed_inferences=0,
        )
        
        transcription = AudioTranscription(text="hello world", language="en")
        result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello world",
            language_code="en",
            transcription=transcription,
            prompt_used="Transcribe the audio",
            model_name="test-model"
        )
        
        batch.add_result(result)
        
        assert len(batch.results) == 1
        assert batch.total_samples == 1
        assert batch.successful_inferences == 1
        assert batch.failed_inferences == 0
        assert batch.get_success_rate() == 1.0

    def test_add_result_failed(self):
        """Add failed inference result (empty transcription)."""
        batch = InferenceBatch(
            model_name="test-model",
            total_samples=0,
            successful_inferences=0,
            failed_inferences=0,
        )
        
        transcription = AudioTranscription(text="", language="unknown")
        result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello world",
            language_code="en",
            transcription=transcription,
            prompt_used="Transcribe the audio",
            model_name="test-model"
        )
        
        batch.add_result(result)
        
        assert len(batch.results) == 1
        assert batch.total_samples == 1
        assert batch.successful_inferences == 0
        assert batch.failed_inferences == 1
        assert batch.get_success_rate() == 0.0

    def test_get_success_rate(self):
        """Calculate success rate correctly."""
        batch = InferenceBatch(
            model_name="test-model",
            total_samples=0,
            successful_inferences=0,
            failed_inferences=0,
        )
        
        # Empty batch
        assert batch.get_success_rate() == 0.0
        
        # Add some results
        transcription_success = AudioTranscription(text="hello", language="en")
        transcription_fail = AudioTranscription(text="", language="unknown")
        
        result_success = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio1.wav",
            ground_truth="hello",
            language_code="en",
            transcription=transcription_success,
            prompt_used="Transcribe",
            model_name="test-model"
        )
        
        result_fail = InferenceResult(
            sample_id="test_2",
            audio_path="/path/to/audio2.wav",
            ground_truth="world",
            language_code="en",
            transcription=transcription_fail,
            prompt_used="Transcribe",
            model_name="test-model"
        )
        
        batch.add_result(result_success)
        batch.add_result(result_fail)
        
        assert batch.get_success_rate() == 0.5

    def test_to_dict(self):
        """Convert to dictionary for serialization."""
        batch = InferenceBatch(
            model_name="test-model",
            total_samples=1,
            successful_inferences=1,
            failed_inferences=0,
            batch_timestamp="2023-01-01T00:00:00",
        )
        
        transcription = AudioTranscription(text="hello world", language="en")
        result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello world",
            language_code="en",
            transcription=transcription,
            prompt_used="Transcribe the audio",
            model_name="test-model"
        )
        
        batch.add_result(result)
        
        batch_dict = batch.to_dict()
        
        assert batch_dict["model_name"] == "test-model"
        assert batch_dict["total_samples"] == 1
        assert batch_dict["successful_inferences"] == 1
        assert batch_dict["failed_inferences"] == 0
        assert batch_dict["batch_timestamp"] == "2023-01-01T00:00:00"
        assert len(batch_dict["results"]) == 1
        assert batch_dict["results"][0]["sample_id"] == "test_1"


@pytest.fixture
def sample_inference_result():
    """Sample inference result for testing."""
    transcription = AudioTranscription(text="hello world", language="en")
    return InferenceResult(
        sample_id="test_1",
        audio_path="/path/to/audio.wav",
        ground_truth="hello world",
        language_code="en",
        named_entity="John",
        audio_duration_ms=1500.0,
        transcription=transcription,
        prompt_used="Transcribe the audio",
        inference_timestamp="2023-01-01T00:00:00",
        model_name="test-model",
        inference_time_ms=500.0,
    )


@pytest.fixture
def sample_inference_batch(sample_inference_result):
    """Sample inference batch for testing."""
    batch = InferenceBatch(
        model_name="test-model",
        total_samples=0,
        successful_inferences=0,
        failed_inferences=0,
        batch_timestamp="2023-01-01T00:00:00",
    )
    batch.add_result(sample_inference_result)
    return batch