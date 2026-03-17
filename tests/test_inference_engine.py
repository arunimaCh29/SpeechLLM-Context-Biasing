"""Tests for inference_engine.py module."""

import pytest
from unittest.mock import MagicMock, patch

from speechllm.inference_engine import SpeechLLMInferenceEngine
from speechllm.inference_models import InferenceResult, InferenceBatch
from speechllm.speechllm_client import AudioTranscription, SpeechLLMClient


class TestSpeechLLMInferenceEngine:
    """Tests for SpeechLLMInferenceEngine class."""

    def test_init(self):
        """Initialize inference engine correctly."""
        mock_client = MagicMock(spec=SpeechLLMClient)
        config = {"evaluation": {"prompts": {"default": "Transcribe {language} audio"}}}
        
        engine = SpeechLLMInferenceEngine(client=mock_client, config=config)
        
        assert engine.client == mock_client
        assert engine.config == config

    def test_build_prompt_no_context(self):
        """Build prompt without context."""
        mock_client = MagicMock(spec=SpeechLLMClient)
        config = {
            "evaluation": {
                "prompts": {"default": "Transcribe {language} audio"}
            }
        }
        
        engine = SpeechLLMInferenceEngine(client=mock_client, config=config)
        
        prompt = engine._build_prompt(language_code="en", use_context=False)
        
        assert prompt == "Transcribe English audio"

    def test_build_prompt_with_context(self):
        """Build prompt with context."""
        mock_client = MagicMock(spec=SpeechLLMClient)
        config = {
            "evaluation": {
                "context_prompts": {"default": "Transcribe {language} audio with entities: {named_entities}"}
            }
        }
        
        engine = SpeechLLMInferenceEngine(client=mock_client, config=config)
        
        prompt = engine._build_prompt(
            language_code="en", 
            use_context=True, 
            context_entities="John, Mary"
        )
        
        assert prompt == "Transcribe English audio with entities: John, Mary"

    def test_build_prompt_fallback(self):
        """Build prompt with fallback when no config."""
        mock_client = MagicMock(spec=SpeechLLMClient)
        config = {}
        
        engine = SpeechLLMInferenceEngine(client=mock_client, config=config)
        
        prompt = engine._build_prompt(language_code="en")
        
        assert prompt == ""

    @patch('speechllm.inference_engine.time.time')
    def test_infer_single_sample_success(self, mock_time):
        """Successful inference on single sample."""
        mock_time.side_effect = [1000.0, 1000.5]  # Start and end times
        
        mock_client = MagicMock(spec=SpeechLLMClient)
        mock_client.model_name = "test-model"
        mock_client.get_audio_duration.return_value = 1500.0
        mock_client.transcribe_with_chat_template.return_value = AudioTranscription(
            text="hello world", language="en"
        )
        
        config = {
            "evaluation": {
                "prompts": {"default": "Transcribe {language} audio"}
            }
        }
        
        engine = SpeechLLMInferenceEngine(client=mock_client, config=config)
        
        sample = {
            "sample_id": "test_1",
            "text": "hello world",
            "full_text_audio_path": "/path/to/audio.wav",
            "language_1": "en",
            "named_entity": "John"
        }
        
        result = engine.infer_single_sample(sample)
        
        assert isinstance(result, InferenceResult)
        assert result.sample_id == "test_1"
        assert result.audio_path == "/path/to/audio.wav"
        assert result.ground_truth == "hello world"
        assert result.language_code == "en"
        assert result.named_entity == "John"
        assert result.audio_duration_ms == 1500.0
        assert result.transcription.text == "hello world"
        assert result.transcription.language == "en"
        assert result.prompt_used == "Transcribe English audio"
        assert result.model_name == "test-model"
        assert result.inference_time_ms == 500.0

    @patch('speechllm.inference_engine.time.time')
    def test_infer_single_sample_error(self, mock_time):
        """Handle inference error gracefully."""
        mock_time.side_effect = [1000.0, 1000.5]
        
        mock_client = MagicMock(spec=SpeechLLMClient)
        mock_client.model_name = "test-model"
        mock_client.get_audio_duration.return_value = 1500.0
        mock_client.transcribe_with_chat_template.side_effect = Exception("Transcription failed")
        
        config = {
            "evaluation": {
                "prompts": {"default": "Transcribe {language} audio"}
            }
        }
        
        engine = SpeechLLMInferenceEngine(client=mock_client, config=config)
        
        sample = {
            "sample_id": "test_1",
            "text": "hello world",
            "full_text_audio_path": "/path/to/audio.wav",
            "language_1": "en"
        }
        
        result = engine.infer_single_sample(sample)
        
        assert isinstance(result, InferenceResult)
        assert result.sample_id == "test_1"
        assert result.transcription.text == ""
        assert result.transcription.language == "unknown"
        assert result.inference_time_ms == 500.0

    def test_infer_single_sample_no_audio(self):
        """Handle sample without audio path."""
        mock_client = MagicMock(spec=SpeechLLMClient)
        mock_client.model_name = "test-model"
        mock_client.get_audio_duration.return_value = 0.0
        
        config = {
            "evaluation": {
                "prompts": {"default": "Transcribe {language} audio"}
            }
        }
        
        engine = SpeechLLMInferenceEngine(client=mock_client, config=config)
        
        sample = {
            "sample_id": "test_1",
            "text": "hello world",
            "language_1": "en"
            # No audio path
        }
        
        result = engine.infer_single_sample(sample)
        
        assert isinstance(result, InferenceResult)
        assert result.sample_id == "test_1"
        assert result.audio_path == ""
        assert result.audio_duration_ms == 0.0

    @patch('speechllm.inference_engine.SpeechLLMInferenceEngine.infer_single_sample')
    def test_infer_dataset(self, mock_infer_single):
        """Inference on entire dataset."""
        # Setup mock results
        mock_results = [
            InferenceResult(
                sample_id="test_1",
                audio_path="/path/to/audio1.wav",
                ground_truth="hello",
                language_code="en",
                transcription=AudioTranscription(text="hello", language="en"),
                prompt_used="Transcribe",
                model_name="test-model"
            ),
            InferenceResult(
                sample_id="test_2",
                audio_path="/path/to/audio2.wav",
                ground_truth="world",
                language_code="en",
                transcription=AudioTranscription(text="world", language="en"),
                prompt_used="Transcribe",
                model_name="test-model"
            ),
        ]
        
        mock_infer_single.side_effect = mock_results
        
        mock_client = MagicMock(spec=SpeechLLMClient)
        mock_client.model_name = "test-model"
        
        config = {
            "evaluation": {
                "prompts": {"default": "Transcribe {language} audio"}
            }
        }
        
        engine = SpeechLLMInferenceEngine(client=mock_client, config=config)
        
        # Mock dataset
        dataset = [
            {
                "sample_id": "test_1",
                "text": "hello",
                "full_text_audio_path": "/path/to/audio1.wav",
                "language_1": "en"
            },
            {
                "sample_id": "test_2",
                "text": "world",
                "full_text_audio_path": "/path/to/audio2.wav",
                "language_1": "en"
            },
            {
                "sample_id": "test_3",
                "text": "no audio",
                "language_1": "en"
                # No audio path - should be skipped
            }
        ]
        
        batch = engine.infer_dataset(dataset)
        
        assert isinstance(batch, InferenceBatch)
        assert batch.model_name == "test-model"
        assert batch.total_samples == 2  # Only samples with audio
        assert batch.successful_inferences == 2
        assert batch.failed_inferences == 0
        assert len(batch.results) == 2
        assert batch.get_success_rate() == 1.0

    @patch('speechllm.inference_engine.SpeechLLMInferenceEngine.infer_single_sample')
    def test_infer_dataset_with_max_samples(self, mock_infer_single):
        """Inference with max_samples limit."""
        mock_result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello",
            language_code="en",
            transcription=AudioTranscription(text="hello", language="en"),
            prompt_used="Transcribe",
            model_name="test-model"
        )
        mock_infer_single.return_value = mock_result
        
        mock_client = MagicMock(spec=SpeechLLMClient)
        mock_client.model_name = "test-model"
        
        config = {
            "evaluation": {
                "prompts": {"default": "Transcribe {language} audio"}
            }
        }
        
        engine = SpeechLLMInferenceEngine(client=mock_client, config=config)
        
        # Mock dataset with more samples than max_samples
        dataset = [
            {
                "sample_id": f"test_{i}",
                "text": f"sample_{i}",
                "full_text_audio_path": f"/path/to/audio{i}.wav",
                "language_1": "en"
            }
            for i in range(10)
        ]
        
        batch = engine.infer_dataset(dataset, max_samples=5)
        
        assert batch.total_samples == 5
        assert len(batch.results) == 5
        assert mock_infer_single.call_count == 5

    @patch('speechllm.inference_engine.SpeechLLMInferenceEngine.infer_single_sample')
    def test_infer_dataset_with_context(self, mock_infer_single):
        """Inference with context entities."""
        mock_result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello",
            language_code="en",
            transcription=AudioTranscription(text="hello", language="en"),
            prompt_used="Transcribe English audio with entities: John, Mary",
            model_name="test-model"
        )
        mock_infer_single.return_value = mock_result
        
        mock_client = MagicMock(spec=SpeechLLMClient)
        mock_client.model_name = "test-model"
        
        config = {
            "evaluation": {
                "context_prompts": {"default": "Transcribe {language} audio with entities: {named_entities}"}
            }
        }
        
        engine = SpeechLLMInferenceEngine(client=mock_client, config=config)
        
        dataset = [
            {
                "sample_id": "test_1",
                "text": "hello",
                "full_text_audio_path": "/path/to/audio.wav",
                "language_1": "en"
            }
        ]
        
        batch = engine.infer_dataset(
            dataset, 
            use_context=True, 
            context_entities="John, Mary"
        )
        
        assert len(batch.results) == 1
        assert batch.results[0].prompt_used == "Transcribe English audio with entities: John, Mary"


@pytest.fixture
def mock_client():
    """Mock SpeechLLM client for testing."""
    client = MagicMock(spec=SpeechLLMClient)
    client.model_name = "test-model"
    return client


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        "evaluation": {
            "prompts": {"default": "Transcribe {language} audio"},
            "context_prompts": {"default": "Transcribe {language} audio with entities: {named_entities}"}
        }
    }


@pytest.fixture
def sample_dataset():
    """Sample dataset for testing."""
    return [
        {
            "sample_id": "test_1",
            "text": "hello world",
            "full_text_audio_path": "/path/to/audio1.wav",
            "language_1": "en",
            "named_entity": "John"
        },
        {
            "sample_id": "test_2",
            "text": "bonjour le monde",
            "full_text_audio_path": "/path/to/audio2.wav",
            "language_1": "fr",
            "named_entity": "Marie"
        }
    ]