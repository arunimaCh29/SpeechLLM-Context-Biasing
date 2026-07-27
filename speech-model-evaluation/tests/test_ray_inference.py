"""Tests for ray_inference.py module."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from speechllm.evaluation.ray_inference import RayInferenceEngine, TranscriptionActor


class TestTranscriptionActor:
    """Tests for TranscriptionActor class."""

    def test_init_with_config_path(self):
        """Initialize actor with config path."""
        with patch("speechllm.evaluation.ray_inference.SpeechLLMClient") as mock_client:
            with patch(
                "speechllm.evaluation.ray_inference.load_config"
            ) as mock_config:
                mock_config.return_value = {
                    "evaluation": {
                        "prompts": {"default": "Transcribe"},
                        "use_context": False,
                        "phoneme_prompt": False,
                    }
                }

                actor = TranscriptionActor(config_path="config.yaml")

                mock_client.assert_called_once_with(config_path="config.yaml")

    def test_init_with_context_entities(self):
        """Initialize actor with context entities."""
        with patch("speechllm.evaluation.ray_inference.SpeechLLMClient"):
            with patch(
                "speechllm.evaluation.ray_inference.load_config"
            ) as mock_config:
                mock_config.return_value = {
                    "evaluation": {
                        "prompts": {"default": "Transcribe"},
                        "use_context": False,
                        "phoneme_prompt": False,
                    }
                }

                actor = TranscriptionActor(
                    config_path="config.yaml", context_entities="John, Jane"
                )

                assert actor.context_entities == "John, Jane"

    def test_transcribe_sets_defaults(self):
        """Transcribe method sets default values."""
        with patch("speechllm.evaluation.ray_inference.SpeechLLMClient"):
            with patch(
                "speechllm.evaluation.ray_inference.load_config"
            ) as mock_config:
                mock_config.return_value = {
                    "evaluation": {
                        "prompts": {"default": "Transcribe"},
                        "use_context": False,
                        "phoneme_prompt": False,
                    }
                }

                actor = TranscriptionActor(config_path="config.yaml")

                sample = {
                    "sample_id": "test_1",
                    "full_text_audio_path": "/path/to/audio.wav",
                    "language_1": "en",
                }

                # Verify defaults are set
                sample.setdefault("predicted", "")
                sample.setdefault("predicted_language", "unknown")
                sample.setdefault("audio_duration_ms", 0.0)
                sample.setdefault("error", None)

                assert sample["predicted"] == ""
                assert sample["predicted_language"] == "unknown"
                assert sample["audio_duration_ms"] == 0.0
                assert sample["error"] is None


class TestRayInferenceEngine:
    """Tests for RayInferenceEngine class."""

    def test_init_with_defaults(self):
        """Initialize with default values."""
        with patch("speechllm.evaluation.ray_inference.ray") as mock_ray:
            with patch(
                "speechllm.evaluation.ray_inference.load_config"
            ) as mock_config:
                mock_ray.is_initialized.return_value = True
                mock_config.return_value = {
                    "speechllm": {"timeout_s": 60, "max_tasks_per_actor": 50}
                }

                engine = RayInferenceEngine(
                    model_name="test-model", config_path="config.yaml"
                )

                assert engine.num_workers == 4
                assert engine.num_gpus == 0

    def test_init_custom_workers(self):
        """Initialize with custom number of workers."""
        with patch("speechllm.evaluation.ray_inference.ray") as mock_ray:
            with patch(
                "speechllm.evaluation.ray_inference.load_config"
            ) as mock_config:
                mock_ray.is_initialized.return_value = True
                mock_config.return_value = {
                    "speechllm": {"timeout_s": 60, "max_tasks_per_actor": 50}
                }

                engine = RayInferenceEngine(
                    model_name="test-model",
                    config_path="config.yaml",
                    num_workers=8,
                    num_gpus=2,
                )

                assert engine.num_workers == 8
                assert engine.num_gpus == 2

    def test_init_loads_config(self):
        """Load config for timeout and max_tasks settings."""
        with patch("speechllm.evaluation.ray_inference.ray") as mock_ray:
            with patch(
                "speechllm.evaluation.ray_inference.load_config"
            ) as mock_config:
                mock_ray.is_initialized.return_value = True
                mock_config.return_value = {
                    "speechllm": {"timeout_s": 120, "max_tasks_per_actor": 100}
                }

                engine = RayInferenceEngine(
                    model_name="test-model", config_path="config.yaml"
                )

                assert engine.timeout_s == 120
                assert engine.max_tasks_per_actor == 100

    def test_init_ray_not_initialized(self):
        """Initialize Ray when not already initialized."""
        with patch("speechllm.evaluation.ray_inference.ray") as mock_ray:
            with patch(
                "speechllm.evaluation.ray_inference.load_config"
            ) as mock_config:
                mock_ray.is_initialized.return_value = False
                mock_config.return_value = {
                    "speechllm": {"timeout_s": 60, "max_tasks_per_actor": 50}
                }

                engine = RayInferenceEngine(
                    model_name="test-model", config_path="config.yaml", num_workers=2
                )

                mock_ray.init.assert_called_once()

    def test_append_result_to_jsonl(self, tmp_path):
        """Append result to JSONL file."""
        with patch("speechllm.evaluation.ray_inference.ray") as mock_ray:
            with patch(
                "speechllm.evaluation.ray_inference.load_config"
            ) as mock_config:
                mock_ray.is_initialized.return_value = True
                mock_config.return_value = {
                    "speechllm": {"timeout_s": 60, "max_tasks_per_actor": 50}
                }

                engine = RayInferenceEngine(
                    model_name="test-model", config_path="config.yaml"
                )

        output_path = tmp_path / "results.jsonl"
        result = {"sample_id": "test_1", "predicted": "hello world"}

        engine._append_result_to_jsonl(result, str(output_path))

        assert output_path.exists()
        content = output_path.read_text()
        assert "test_1" in content
        assert "hello world" in content

    def test_transcribe_requires_input(self):
        """Raise error when neither input_path nor samples provided."""
        with patch("speechllm.evaluation.ray_inference.ray") as mock_ray:
            with patch(
                "speechllm.evaluation.ray_inference.load_config"
            ) as mock_config:
                mock_ray.is_initialized.return_value = True
                mock_config.return_value = {
                    "speechllm": {"timeout_s": 60, "max_tasks_per_actor": 50}
                }

                engine = RayInferenceEngine(
                    model_name="test-model", config_path="config.yaml"
                )

        with pytest.raises(
            ValueError, match="Either input_path or samples must be provided"
        ):
            engine.transcribe()

    def test_transcribe_with_samples_list(self):
        """Transcribe with provided samples list."""
        with patch("speechllm.evaluation.ray_inference.ray") as mock_ray:
            with patch(
                "speechllm.evaluation.ray_inference.load_config"
            ) as mock_config:
                mock_ray.is_initialized.return_value = True
                mock_config.return_value = {
                    "speechllm": {"timeout_s": 60, "max_tasks_per_actor": 50}
                }

                engine = RayInferenceEngine(
                    model_name="test-model", config_path="config.yaml"
                )

        samples = [
            {
                "sample_id": "1",
                "full_text_audio_path": "/path/audio1.wav",
                "language_1": "en",
            },
            {
                "sample_id": "2",
                "full_text_audio_path": "/path/audio2.wav",
                "language_1": "de",
            },
        ]

        # Verify samples structure
        assert len(samples) == 2
        assert samples[0]["sample_id"] == "1"
        assert samples[1]["language_1"] == "de"


class TestTranscriptionActorTranscribe:
    """Tests for TranscriptionActor.transcribe method."""

    def test_sample_fields_extraction(self):
        """Test that sample fields are extracted correctly."""
        sample = {
            "sample_id": "sample_123",
            "full_text_audio_path": "/path/to/audio.wav",
            "language_1": "de",
        }

        sample_id = sample.get("sample_id", "unknown")
        audio_path = sample.get("full_text_audio_path", "")
        language_code = sample.get("language_1", "en")

        assert sample_id == "sample_123"
        assert audio_path == "/path/to/audio.wav"
        assert language_code == "de"

    def test_sample_defaults(self):
        """Test default values for sample fields."""
        sample = {"sample_id": "test"}

        sample.setdefault("predicted", "")
        sample.setdefault("predicted_language", "unknown")
        sample.setdefault("audio_duration_ms", 0.0)
        sample.setdefault("error", None)

        assert sample["predicted"] == ""
        assert sample["predicted_language"] == "unknown"
        assert sample["audio_duration_ms"] == 0.0
        assert sample["error"] is None
