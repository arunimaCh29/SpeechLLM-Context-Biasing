"""Tests for wer_evaluator.py module."""

import json
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

from speechllm.wer_evaluator import (
    NEWERResult,
    EvaluationResult,
    NEWERAggregator,
    WEREvaluator,
    WER_TRANSFORM,
    save_results_to_json,
    load_results_from_json,
    save_inference_batch_to_json,
    load_inference_batch_from_json,
)
from speechllm.inference_models import InferenceResult, InferenceBatch
from speechllm.speechllm_client import AudioTranscription


class TestWEREvaluator:
    """Tests for WEREvaluator class."""

    def test_init(self):
        """Initialize WEREvaluator correctly."""
        evaluator = WEREvaluator()
        
        assert evaluator.config == {}
        assert isinstance(evaluator.ne_aggregator, NEWERAggregator)

    @patch('speechllm.wer_evaluator.yaml.safe_load')
    @patch('builtins.open')
    def test_load_config_success(self, mock_open, mock_yaml_load):
        """Load configuration successfully."""
        mock_config = {"evaluation": {"prompts": {"default": "test"}}}
        mock_yaml_load.return_value = mock_config
        
        evaluator = WEREvaluator(config_path="test_config.yaml")
        
        assert evaluator.config == mock_config

    @patch('speechllm.wer_evaluator.yaml.safe_load')
    @patch('builtins.open', side_effect=FileNotFoundError)
    def test_load_config_file_not_found(self, mock_open, mock_yaml_load):
        """Handle missing config file."""
        evaluator = WEREvaluator(config_path="nonexistent.yaml")
        
        assert evaluator.config == {}

    def test_calculate_wer(self):
        """Calculate WER correctly."""
        evaluator = WEREvaluator()
        
        # Perfect match
        result = evaluator.calculate_wer("hello world", "hello world")
        assert result["wer"] == 0.0
        assert result["substitutions"] == 0
        assert result["insertions"] == 0
        assert result["deletions"] == 0
        
        # Substitution
        result = evaluator.calculate_wer("hello world", "hello earth")
        assert result["wer"] == 0.5  # 1 substitution / 2 words
        assert result["substitutions"] == 1
        assert result["insertions"] == 0
        assert result["deletions"] == 0

    def test_calculate_ne_wer_exact_match(self):
        """Calculate NE-WER for exact match."""
        evaluator = WEREvaluator()
        
        result = evaluator.calculate_ne_wer("John", "John Smith")
        
        assert result is not None
        assert result.word_wer == 0.0
        assert result.char_er == 0.0
        assert result.exact_match is True
        assert result.matched_span == "john"

    def test_calculate_ne_wer_empty_prediction(self):
        """Calculate NE-WER for empty prediction."""
        evaluator = WEREvaluator()
        
        result = evaluator.calculate_ne_wer("John", "")
        
        assert result is not None
        assert result.word_wer == 1.0
        assert result.char_er == 1.0
        assert result.exact_match is False
        assert result.matched_span == ""

    def test_calculate_ne_wer_empty_reference(self):
        """Calculate NE-WER for empty reference."""
        evaluator = WEREvaluator()
        
        result = evaluator.calculate_ne_wer("", "John")
        
        assert result is None

    def test_evaluate_inference_result(self):
        """Evaluate single inference result."""
        evaluator = WEREvaluator()
        
        inference_result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello world",
            language_code="en",
            named_entity="John",
            audio_duration_ms=1500.0,
            transcription=AudioTranscription(text="hello world", language="en"),
            prompt_used="Transcribe",
            inference_timestamp="2023-01-01T00:00:00",
            model_name="test-model",
            inference_time_ms=500.0,
        )
        
        result = evaluator.evaluate_inference_result(inference_result)
        
        assert isinstance(result, EvaluationResult)
        assert result.sample_id == "test_1"
        assert result.ground_truth == "hello world"
        assert result.predicted == "hello world"
        assert result.wer == 0.0
        assert result.language_code == "en"
        assert result.audio_path == "/path/to/audio.wav"
        assert result.audio_duration_ms == 1500.0
        assert result.named_entity == "John"
        assert result.inference_timestamp == "2023-01-01T00:00:00"
        assert result.model_name == "test-model"
        assert result.inference_time_ms == 500.0

    def test_evaluate_inference_result_with_ne_wer(self):
        """Evaluate inference result with NE-WER calculation."""
        evaluator = WEREvaluator()
        
        inference_result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello John",
            language_code="en",
            named_entity="John",
            transcription=AudioTranscription(text="hello Jon", language="en"),
            prompt_used="Transcribe",
            model_name="test-model",
        )
        
        result = evaluator.evaluate_inference_result(inference_result)
        
        assert isinstance(result, EvaluationResult)
        assert result.ne_wer is not None
        assert result.ne_wer.word_wer > 0.0  # Should have some error
        assert result.ne_wer.exact_match is False

    def test_evaluate_inference_batch(self):
        """Evaluate entire inference batch."""
        evaluator = WEREvaluator()
        
        # Create inference batch
        batch = InferenceBatch(
            model_name="test-model",
            total_samples=0,
            successful_inferences=0,
            failed_inferences=0,
        )
        
        # Add some results
        for i in range(3):
            inference_result = InferenceResult(
                sample_id=f"test_{i}",
                audio_path=f"/path/to/audio{i}.wav",
                ground_truth=f"sample {i}",
                language_code="en",
                transcription=AudioTranscription(text=f"sample {i}", language="en"),
                prompt_used="Transcribe",
                model_name="test-model",
            )
            batch.add_result(inference_result)
        
        results = evaluator.evaluate_inference_batch(batch)
        
        assert len(results) == 3
        for i, result in enumerate(results):
            assert isinstance(result, EvaluationResult)
            assert result.sample_id == f"test_{i}"
            assert result.wer == 0.0  # Perfect matches

    def test_get_statistics(self):
        """Calculate aggregate statistics."""
        evaluator = WEREvaluator()
        
        # Create sample results
        results = [
            EvaluationResult(
                sample_id="test_1",
                ground_truth="hello world",
                predicted="hello world",
                wer=0.0,
                wer_measure={"wer": 0.0, "substitutions": 0, "insertions": 0, "deletions": 0, "truth": [["hello", "world"]], "hypothesis": [["hello", "world"]], "hits": 2},
                language_code="en",
            ),
            EvaluationResult(
                sample_id="test_2",
                ground_truth="hello world",
                predicted="hello earth",
                wer=0.5,
                wer_measure={"wer": 0.5, "substitutions": 1, "insertions": 0, "deletions": 0, "truth": [["hello", "world"]], "hypothesis": [["hello", "earth"]], "hits": 1},
                language_code="en",
            ),
        ]
        
        stats = evaluator.get_statistics(results)
        
        assert stats["sample_count"] == 2
        assert stats["avg_wer"] == 0.25  # (0.0 + 0.5) / 2
        assert stats["agg_wer"] == 0.25  # (1 substitution) / (4 words)
        assert stats["median_wer"] == 0.25
        assert stats["min_wer"] == 0.0
        assert stats["max_wer"] == 0.5
        assert stats["total_sub"] == 1
        assert stats["total_ins"] == 0
        assert stats["total_del"] == 0
        assert stats["total_ref_words"] == 4

    def test_get_statistics_empty(self):
        """Handle empty results list."""
        evaluator = WEREvaluator()
        
        stats = evaluator.get_statistics([])
        
        assert stats == {}


class TestNEWERAggregator:
    """Tests for NEWERAggregator class."""

    def test_reset(self):
        """Reset aggregator correctly."""
        aggregator = NEWERAggregator()
        
        # Add some data
        aggregator.word_ins = 5
        aggregator.total = 10
        
        aggregator.reset()
        
        assert aggregator.word_ins == 0
        assert aggregator.total == 0
        assert aggregator.results == []

    def test_add_result(self):
        """Add result to aggregator."""
        aggregator = NEWERAggregator()
        
        result = NEWERResult(
            word_wer=0.5,
            word_ins=1,
            word_del=0,
            word_sub=1,
            word_hits=2,
            ref_words=4,
            exact_match=False
        )
        
        aggregator.add(result)
        
        assert aggregator.total == 1
        assert aggregator.word_ins == 1
        assert aggregator.word_del == 0
        assert aggregator.word_sub == 1
        assert aggregator.word_hits == 2
        assert aggregator.ref_words == 4
        assert len(aggregator.results) == 1

    def test_add_none(self):
        """Handle adding None result."""
        aggregator = NEWERAggregator()
        
        aggregator.add(None)
        
        assert aggregator.total == 0
        assert len(aggregator.results) == 0

    def test_summary(self):
        """Generate summary statistics."""
        aggregator = NEWERAggregator()
        
        # Add some results
        result1 = NEWERResult(
            word_wer=0.0,
            word_ins=0,
            word_del=0,
            word_sub=0,
            word_hits=2,
            ref_words=2,
            char_er=0.0,
            char_ins=0,
            char_del=0,
            char_sub=0,
            ref_chars=2,
            exact_match=True
        )
        
        result2 = NEWERResult(
            word_wer=0.5,
            word_ins=1,
            word_del=0,
            word_sub=1,
            word_hits=2,
            ref_words=4,
            char_er=0.25,
            char_ins=1,
            char_del=0,
            char_sub=1,
            ref_chars=4,
            exact_match=False
        )
        
        aggregator.add(result1)
        aggregator.add(result2)
        
        summary = aggregator.summary()
        
        assert summary["total_entities"] == 2
        assert summary["exact_matches"] == 1
        assert summary["exact_match_rate"] == 0.5
        assert summary["agg_word_wer"] == 0.25  # (0 + 2) / (2 + 4)
        assert summary["avg_word_wer"] == 0.25  # (0.0 + 0.5) / 2
        assert summary["agg_char_er"] == 0.167  # (0 + 2) / (2 + 4)
        assert summary["avg_char_er"] == 0.125  # (0.0 + 0.25) / 2


class TestFileOperations:
    """Tests for file I/O operations."""

    def test_save_and_load_results(self, tmp_path):
        """Save and load evaluation results."""
        results = [
            EvaluationResult(
                sample_id="test_1",
                ground_truth="hello world",
                predicted="hello world",
                wer=0.0,
                wer_measure={"wer": 0.0},
                language_code="en",
            )
        ]
        
        output_path = tmp_path / "results.jsonl"
        save_results_to_json(results, str(output_path))
        
        assert output_path.exists()
        
        loaded_results = load_results_from_json(str(output_path))
        assert len(loaded_results) == 1
        assert loaded_results[0].sample_id == "test_1"

    def test_save_and_load_inference_batch(self, tmp_path):
        """Save and load inference batch."""
        batch = InferenceBatch(
            model_name="test-model",
            total_samples=1,
            successful_inferences=1,
            failed_inferences=0,
            batch_timestamp="2023-01-01T00:00:00",
        )
        
        inference_result = InferenceResult(
            sample_id="test_1",
            audio_path="/path/to/audio.wav",
            ground_truth="hello world",
            language_code="en",
            transcription=AudioTranscription(text="hello world", language="en"),
            prompt_used="Transcribe",
            model_name="test-model",
        )
        
        batch.add_result(inference_result)
        
        output_path = tmp_path / "batch.json"
        save_inference_batch_to_json(batch, str(output_path))
        
        assert output_path.exists()
        
        loaded_batch = load_inference_batch_from_json(str(output_path))
        assert loaded_batch.model_name == "test-model"
        assert len(loaded_batch.results) == 1
        assert loaded_batch.results[0].sample_id == "test_1"

    def test_load_results_with_invalid_lines(self, tmp_path):
        """Handle invalid lines in results file."""
        output_path = tmp_path / "results.jsonl"
        
        with open(output_path, "w") as f:
            f.write('{"sample_id": "test_1", "ground_truth": "hello", "predicted": "hello", "wer": 0.0, "wer_measure": {}, "language_code": "en"}\n')
            f.write('invalid json line\n')
            f.write('{"sample_id": "test_2", "ground_truth": "world", "predicted": "world", "wer": 0.0, "wer_measure": {}, "language_code": "en"}\n')
        
        results = load_results_from_json(str(output_path))
        
        # Should load valid lines and skip invalid ones
        assert len(results) == 2
        assert results[0].sample_id == "test_1"
        assert results[1].sample_id == "test_2"


@pytest.fixture
def sample_inference_result():
    """Sample inference result for testing."""
    return InferenceResult(
        sample_id="test_1",
        audio_path="/path/to/audio.wav",
        ground_truth="hello world",
        language_code="en",
        named_entity="John",
        transcription=AudioTranscription(text="hello world", language="en"),
        prompt_used="Transcribe",
        model_name="test-model",
    )


@pytest.fixture
def sample_inference_batch(sample_inference_result):
    """Sample inference batch for testing."""
    batch = InferenceBatch(
        model_name="test-model",
        total_samples=0,
        successful_inferences=0,
        failed_inferences=0,
    )
    batch.add_result(sample_inference_result)
    return batch