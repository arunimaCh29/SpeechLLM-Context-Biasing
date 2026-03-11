"""Tests for WER evaluation module."""

import json
import pytest
import numpy as np
from pathlib import Path

from speechllm.wer_ne import (
    NEWERResult, EvaluationResult, NEWERAggregator,
    WEREvaluator, WER_TRANSFORM, save_results_to_json
)


class TestNEWERResult:
    """Tests for NEWERResult dataclass."""
    
    def test_defaults(self):
        """Default values are correct."""
        r = NEWERResult()
        assert r.word_wer == 1.0
        assert r.char_er == 1.0
        assert r.exact_match is False
        assert r.matched_span == ""
    
    def test_from_dict(self):
        """Create from dictionary."""
        data = {"word_wer": 0.5, "char_er": 0.3, "exact_match": True}
        r = NEWERResult.from_dict(data)
        assert r.word_wer == 0.5
        assert r.char_er == 0.3
        assert r.exact_match is True
    
    def test_from_dict_none(self):
        """Handle None input."""
        assert NEWERResult.from_dict(None) is None



class TestEvaluationResult:
    """Tests for EvaluationResult dataclass."""
    
    def test_required_fields(self):
        """Required fields work."""
        r = EvaluationResult(
            sample_id="test", ground_truth="ref", predicted="hyp",
            wer=0.5, wer_measure={}, language_code="en"
        )
        assert r.sample_id == "test"
        assert r.audio_path is None  # Optional
    
    def test_to_dict(self, sample_eval_result):
        """Serialization to dict."""
        d = sample_eval_result.to_dict()
        assert d["sample_id"] == "test_001"
        assert "ne_wer" in d
        assert d["ne_wer"]["exact_match"] is True
    
    def test_from_dict_roundtrip(self, sample_eval_result):
        """Roundtrip serialization."""
        d = sample_eval_result.to_dict()
        restored = EvaluationResult.from_dict(d)
        assert restored.sample_id == sample_eval_result.sample_id
        assert restored.wer == sample_eval_result.wer


class TestNEWERAggregator:
    """Tests for NEWERAggregator."""
    
    def test_empty_aggregator(self):
        """Empty aggregator has zero values."""
        agg = NEWERAggregator()
        summary = agg.summary()
        assert summary["total_entities"] == 0
        assert summary["exact_match_rate"] == 0.0
    
    def test_add_single(self, sample_ne_wer_perfect):
        """Add single result."""
        agg = NEWERAggregator()
        agg.add(sample_ne_wer_perfect)
        assert agg.total == 1
        assert agg.exact_matches == 1
    
    def test_add_none_ignored(self):
        """None values are ignored."""
        agg = NEWERAggregator()
        agg.add(None)
        assert agg.total == 0
    
    def test_aggregation(self, sample_ne_wer_perfect, sample_ne_wer_partial):
        """Aggregate multiple results."""
        agg = NEWERAggregator()
        agg.add(sample_ne_wer_perfect)
        agg.add(sample_ne_wer_partial)
        
        summary = agg.summary()
        assert summary["total_entities"] == 2
        assert summary["exact_matches"] == 1
        assert summary["exact_match_rate"] == 0.5
    
    def test_from_results(self, sample_eval_results):
        """Create from EvaluationResult list."""
        agg = NEWERAggregator.from_results(sample_eval_results)
        assert agg.total == 3
    
    def test_reset(self, sample_ne_wer_perfect):
        """Reset clears all values."""
        agg = NEWERAggregator()
        agg.add(sample_ne_wer_perfect)
        agg.reset()
        assert agg.total == 0
        assert agg.results == []


class TestCalculateWER:
    """Tests for WER calculation."""
    
    @pytest.fixture
    def evaluator(self, sample_config, mock_client):
        return WEREvaluator(client=mock_client, config_path=str(sample_config))
    
    @pytest.mark.parametrize("ref,hyp,expected_wer", [
        ("hello world", "hello world", 0.0),
        ("hello world", "hello", 0.5),  # 1 deletion
        ("hello", "hello world", 0.5),  # 1 insertion  
        ("hello world", "hi world", 0.5),  # 1 substitution
        ("a b c d", "w x y z", 1.0),  # All different
    ])
    def test_wer_values(self, evaluator, ref, hyp, expected_wer):
        """WER calculation for various cases."""
        result = evaluator.calculate_wer(ref, hyp)
        assert result["wer"] == pytest.approx(expected_wer, abs=0.01)
    
    def test_case_insensitive(self, evaluator):
        """WER ignores case."""
        result = evaluator.calculate_wer("HELLO WORLD", "hello world")
        assert result["wer"] == 0.0
    
    def test_punctuation_insensitive(self, evaluator):
        """WER ignores punctuation."""
        result = evaluator.calculate_wer("Hello, world!", "hello world")
        assert result["wer"] == 0.0
    
    def test_empty_reference(self, evaluator):
        """Empty reference handling."""
        result = evaluator.calculate_wer("", "hello world")
        assert result["insertions"] == 2
    
    def test_empty_hypothesis(self, evaluator):
        """Empty hypothesis handling."""
        result = evaluator.calculate_wer("hello world", "")
        assert result["deletions"] == 2



class TestCalculateNEWER:
    """Tests for Named Entity WER calculation."""
    
    @pytest.fixture
    def evaluator(self, sample_config, mock_client):
        return WEREvaluator(client=mock_client, config_path=str(sample_config))
    
    def test_exact_match(self, evaluator):
        """Exact entity match."""
        result = evaluator.calculate_ne_wer("John Smith", "I met John Smith today")
        assert result.exact_match is True
        assert result.word_wer == 0.0
        assert result.char_er == 0.0
    
    def test_partial_match(self, evaluator):
        """Partial entity match."""
        result = evaluator.calculate_ne_wer("John Smith", "I met John Smit today")
        assert result.exact_match is False
        assert result.word_wer > 0.0
        assert "john smit" in result.matched_span.lower()
    
    def test_no_match(self, evaluator):
        """No entity match."""
        result = evaluator.calculate_ne_wer("John Smith", "hello world")
        assert result.exact_match is False
        assert result.word_wer == 1.0
    
    def test_empty_entity(self, evaluator):
        """Empty entity returns None."""
        result = evaluator.calculate_ne_wer("", "hello world")
        assert result is None
    
    def test_empty_prediction(self, evaluator):
        """Empty prediction."""
        result = evaluator.calculate_ne_wer("John Smith", "")
        assert result.word_wer == 1.0
        assert result.word_del == 2
    
    def test_case_insensitive(self, evaluator):
        """NE-WER is case insensitive."""
        result = evaluator.calculate_ne_wer("JOHN SMITH", "john smith is here")
        assert result.exact_match is True


class TestEvaluateSample:
    """Tests for single sample evaluation."""
    
    @pytest.fixture
    def evaluator(self, sample_config, mock_client):
        return WEREvaluator(client=mock_client, config_path=str(sample_config))
    
    def test_successful_evaluation(self, evaluator, sample_audio_file):
        """Successful sample evaluation."""
        sample = {
            "sample_id": "test_001",
            "text": "expected text",
            "language_1": "en",
            "named_entity": "John",
            "full_text_audio_path": str(sample_audio_file),
        }
        result = evaluator.evaluate_sample(sample)
        
        assert result.sample_id == "test_001"
        assert result.ground_truth == "expected text"
        assert result.predicted != ""
        assert result.wer >= 0
    
    def test_missing_audio(self, evaluator):
        """Missing audio file."""
        sample = {
            "sample_id": "test_001",
            "text": "expected text",
            "language_1": "en",
            "full_text_audio_path": "/nonexistent/path.wav",
        }
        result = evaluator.evaluate_sample(sample)
        
        assert result.predicted == ""
        assert result.wer == 1.0
    
    def test_no_named_entity(self, evaluator, sample_audio_file):
        """Sample without named entity."""
        sample = {
            "sample_id": "test_001",
            "text": "expected text",
            "language_1": "en",
            "full_text_audio_path": str(sample_audio_file),
        }
        result = evaluator.evaluate_sample(sample)
        
        assert result.ne_wer is None



class TestEvaluateDataset:
    """Tests for dataset evaluation."""
    
    @pytest.fixture
    def evaluator(self, sample_config, mock_client):
        return WEREvaluator(client=mock_client, config_path=str(sample_config))
    
    def test_full_dataset(self, evaluator, mock_dataset):
        """Evaluate full dataset."""
        results = evaluator.evaluate_dataset(mock_dataset)
        assert len(results) == 3
        assert all(isinstance(r, EvaluationResult) for r in results)
    
    def test_max_samples(self, evaluator, mock_dataset):
        """Limit samples with max_samples."""
        results = evaluator.evaluate_dataset(mock_dataset, max_samples=2)
        assert len(results) == 2
    
    def test_with_context(self, evaluator, mock_dataset):
        """Evaluate with context entities."""
        results = evaluator.evaluate_dataset(
            mock_dataset, use_context=True, context_entities="John, Jane"
        )
        assert len(results) == 3



class TestGetStatistics:
    """Tests for statistics calculation."""
    
    @pytest.fixture
    def evaluator(self, sample_config, mock_client):
        return WEREvaluator(client=mock_client, config_path=str(sample_config))
    
    def test_empty_results(self, evaluator):
        """Empty results return empty dict."""
        stats = evaluator.get_statistics([])
        assert stats == {}
    
    def test_stats_keys(self, evaluator, sample_eval_results):
        """All expected keys present."""
        stats = evaluator.get_statistics(sample_eval_results)
        
        expected_keys = [
            "avg_wer", "agg_wer", "median_wer", "min_wer", "max_wer",
            "sample_count", "total_sub", "total_ins", "total_del",
            "ne_total_entities", "ne_exact_matches", "ne_exact_match_rate",
        ]
        for key in expected_keys:
            assert key in stats, f"Missing key: {key}"
    
    def test_stats_values(self, evaluator, sample_eval_results):
        """Statistics values are correct."""
        stats = evaluator.get_statistics(sample_eval_results)
        
        assert stats["sample_count"] == 3
        assert stats["ne_total_entities"] == 3
        assert stats["ne_exact_matches"] == 2
        assert stats["min_wer"] == 0.0

