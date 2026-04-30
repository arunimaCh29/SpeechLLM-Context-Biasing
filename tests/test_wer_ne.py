"""Tests for wer_ne.py module."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from speechllm.speechllm_client.speechllm_client import AudioTranscription
from speechllm.evaluation.wer_ne import (
    WER_TRANSFORM,
    EvaluationResult,
    NEWERAggregator,
    NEWERResult,
    WEREvaluator,
    get_statistics,
    load_results_from_json,
    save_results_to_json,
)


class TestNEWERResult:
    """Tests for NEWERResult Pydantic model."""

    def test_default_values(self):
        """Default values are correct."""
        r = NEWERResult()
        assert r.word_wer == 1.0
        assert r.char_er == 1.0
        assert r.exact_match is False
        assert r.matched_span == ""
        assert r.ref_words == 0

    def test_custom_values(self):
        """Custom values are set correctly."""
        r = NEWERResult(
            word_wer=0.25,
            char_er=0.1,
            exact_match=True,
            matched_span="test",
            ref_words=4,
        )
        assert r.word_wer == 0.25
        assert r.char_er == 0.1
        assert r.exact_match is True
        assert r.matched_span == "test"

    def test_model_dump(self):
        """Serialize to dictionary."""
        r = NEWERResult(word_wer=0.5, exact_match=True)
        d = r.model_dump()
        assert d["word_wer"] == 0.5
        assert d["exact_match"] is True
        assert "char_er" in d

    def test_model_validate(self):
        """Create from dictionary."""
        data = {"word_wer": 0.25, "char_er": 0.1, "exact_match": True}
        r = NEWERResult.model_validate(data)
        assert r.word_wer == 0.25
        assert r.exact_match is True

    def test_model_dump_json(self):
        """Serialize to JSON string."""
        r = NEWERResult(word_wer=0.5)
        json_str = r.model_dump_json()
        assert '"word_wer":0.5' in json_str

    def test_model_validate_json(self):
        """Create from JSON string."""
        json_str = '{"word_wer": 0.25, "exact_match": true}'
        r = NEWERResult.model_validate_json(json_str)
        assert r.word_wer == 0.25
        assert r.exact_match is True


class TestEvaluationResult:
    """Tests for EvaluationResult Pydantic model."""

    def test_required_fields_only(self):
        """Create with required fields only."""
        r = EvaluationResult(
            sample_id="test",
            ground_truth="reference",
            predicted="hypothesis",
            wer=0.5,
            wer_measure={},
            language_code="en",
        )
        assert r.sample_id == "test"
        assert r.audio_path is None
        assert r.ne_wer is None

    def test_all_fields(self, ne_wer_perfect):
        """Create with all fields."""
        r = EvaluationResult(
            sample_id="test",
            ground_truth="ref",
            predicted="hyp",
            wer=0.0,
            wer_measure={"wer": 0.0},
            language_code="en",
            predicted_op=AudioTranscription(text="hyp", language="en"),
            audio_path="/path/audio.wav",
            audio_duration_ms=1500.0,
            named_entity="John Smith",
            ne_wer=ne_wer_perfect,
        )
        assert r.audio_path == "/path/audio.wav"
        assert r.ne_wer.exact_match is True
        assert r.predicted_op.text == "hyp"

    def test_model_dump(self, eval_result_perfect):
        """Serialize to dictionary."""
        d = eval_result_perfect.model_dump()
        assert d["sample_id"] == "test_001"
        assert d["ne_wer"]["exact_match"] is True

    def test_model_dump_json(self):
        """Serialize to JSON string."""
        r = EvaluationResult(
            sample_id="test",
            ground_truth="ref",
            predicted="hyp",
            wer=0.0,
            wer_measure={},
            language_code="en",
        )
        json_str = r.model_dump_json()
        assert '"sample_id":"test"' in json_str

    def test_model_validate_json(self):
        """Create from JSON string."""
        json_str = """{
            "sample_id": "test",
            "ground_truth": "ref",
            "predicted": "hyp",
            "wer": 0.5,
            "wer_measure": {},
            "language_code": "en"
        }"""
        r = EvaluationResult.model_validate_json(json_str)
        assert r.sample_id == "test"
        assert r.wer == 0.5

    def test_roundtrip_serialization(self, eval_result_perfect):
        """to_json -> from_json roundtrip."""
        json_str = eval_result_perfect.model_dump_json()
        restored = EvaluationResult.model_validate_json(json_str)
        assert restored.sample_id == eval_result_perfect.sample_id
        assert restored.wer == eval_result_perfect.wer
        assert restored.ne_wer.word_wer == eval_result_perfect.ne_wer.word_wer

    def test_with_nested_ne_wer_from_json(self):
        """Create from JSON with nested ne_wer."""
        json_str = """{
            "sample_id": "test",
            "ground_truth": "ref",
            "predicted": "hyp",
            "wer": 0.0,
            "wer_measure": {},
            "language_code": "en",
            "ne_wer": {"word_wer": 0.0, "exact_match": true, "matched_span": "test"}
        }"""
        r = EvaluationResult.model_validate_json(json_str)
        assert r.ne_wer is not None
        assert r.ne_wer.exact_match is True
        assert r.ne_wer.matched_span == "test"


class TestNEWERAggregator:
    """Tests for NEWERAggregator."""

    def test_empty_aggregator(self):
        """Empty aggregator has zero values."""
        agg = NEWERAggregator()
        assert agg.total == 0
        assert agg.exact_matches == 0
        assert agg.results == []

    def test_add_single_result(self, ne_wer_perfect):
        """Add single result."""
        agg = NEWERAggregator()
        agg.add(ne_wer_perfect)
        assert agg.total == 1
        assert agg.exact_matches == 1
        assert agg.ref_words == 2

    def test_add_none_ignored(self):
        """None values are ignored."""
        agg = NEWERAggregator()
        agg.add(None)
        assert agg.total == 0

    def test_add_multiple_results(self, ne_wer_perfect, ne_wer_partial):
        """Add multiple results."""
        agg = NEWERAggregator()
        agg.add(ne_wer_perfect)
        agg.add(ne_wer_partial)
        assert agg.total == 2
        assert agg.exact_matches == 1
        assert agg.ref_words == 4  # 2 + 2

    def test_reset(self, ne_wer_perfect):
        """Reset clears all values."""
        agg = NEWERAggregator()
        agg.add(ne_wer_perfect)
        agg.reset()
        assert agg.total == 0
        assert agg.results == []
        assert agg.ref_words == 0

    def test_from_results(self, eval_results_list):
        """Create from EvaluationResult list."""
        agg = NEWERAggregator.from_results(eval_results_list)
        assert agg.total == 3
        assert agg.exact_matches == 2

    def test_from_results_empty(self):
        """Create from empty list."""
        agg = NEWERAggregator.from_results([])
        assert agg.total == 0

    def test_summary(self, ne_wer_perfect, ne_wer_partial):
        """Generate summary statistics."""
        agg = NEWERAggregator()
        agg.add(ne_wer_perfect)
        agg.add(ne_wer_partial)

        summary = agg.summary()

        assert summary["total_entities"] == 2
        assert summary["exact_matches"] == 1
        assert summary["exact_match_rate"] == 0.5
        assert "agg_word_wer" in summary
        assert "avg_word_wer" in summary
        assert "agg_char_er" in summary

    def test_summary_empty(self):
        """Summary of empty aggregator."""
        agg = NEWERAggregator()
        summary = agg.summary()
        assert summary["total_entities"] == 0
        assert summary["exact_match_rate"] == 0.0
        assert summary["agg_word_wer"] == 0.0


class TestWERTransform:
    """Tests for WER_TRANSFORM."""

    @pytest.mark.parametrize(
        "input_text,expected",
        [
            ("Hello, World!", "hello world"),
            ("  MULTIPLE   SPACES  ", "multiple spaces"),
            ("Test123!", "test123"),
            ("Über café", "über café"),
            ("", ""),
        ],
    )
    def test_transform(self, input_text, expected):
        """Transform normalizes text correctly."""
        assert WER_TRANSFORM(input_text) == expected


class TestCalculateWER:
    """Tests for WEREvaluator.calculate_wer."""

    @pytest.fixture
    def evaluator(self, sample_config, mock_client):
        return WEREvaluator(client=mock_client, config_path=str(sample_config))

    @pytest.mark.parametrize(
        "ref,hyp,expected_wer",
        [
            ("hello world", "hello world", 0.0),
            ("hello world", "hello", 0.5),
            ("hello", "hello world", 1),
            ("hello world", "hi world", 0.5),
            ("a b c d", "w x y z", 1.0),
        ],
    )
    def test_wer_calculation(self, evaluator, ref, hyp, expected_wer):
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

    def test_returns_all_metrics(self, evaluator):
        """Returns all expected metrics."""
        result = evaluator.calculate_wer("hello world", "hello word")
        assert "wer" in result
        assert "substitutions" in result
        assert "insertions" in result
        assert "deletions" in result
        assert "hits" in result


class TestCalculateNEWER:
    """Tests for WEREvaluator.calculate_ne_wer."""

    @pytest.fixture
    def evaluator(self, sample_config, mock_client):
        return WEREvaluator(client=mock_client, config_path=str(sample_config))

    def test_exact_match(self, evaluator):
        """Exact entity match."""
        result = evaluator.calculate_ne_wer(
            "John Smith", "I met John Smith today"
        )
        assert result.exact_match is True
        assert result.word_wer == 0.0
        assert result.char_er == 0.0

    def test_partial_match(self, evaluator):
        """Partial entity match."""
        result = evaluator.calculate_ne_wer(
            "John Smith", "I met John Smit today"
        )
        assert result.exact_match is False
        assert result.word_wer > 0.0
        assert "john smit" in result.matched_span.lower()  # correct it

    def test_no_match(self, evaluator):
        """No entity match in prediction."""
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
    """Tests for WEREvaluator.evaluate_sample."""

    @pytest.fixture
    def evaluator(self, sample_config, mock_client):
        return WEREvaluator(client=mock_client, config_path=str(sample_config))

    def test_successful_evaluation(
        self, evaluator, sample_audio_file, mock_client
    ):
        """Successful sample evaluation."""
        sample = {
            "sample_id": "test_001",
            "text": "expected transcription",
            "language_1": "en",
            "named_entity": "John Smith",
            "full_text_audio_path": str(sample_audio_file),
        }

        result = evaluator.evaluate_sample(sample)

        assert result.sample_id == "test_001"
        assert result.ground_truth == "expected transcription"
        assert result.predicted == "mock transcription output"
        assert result.audio_duration_ms == 1500.0
        mock_client.transcribe_with_chat_template.assert_called_once()

    def test_missing_audio_file(self, evaluator):
        """Missing audio file returns WER=1.0."""
        sample = {
            "sample_id": "test_001",
            "text": "expected text",
            "language_1": "en",
            "full_text_audio_path": "/nonexistent/path.wav",
        }

        result = evaluator.evaluate_sample(sample)

        assert result.predicted == ""
        assert result.wer == 1.0

    def test_empty_audio_path(self, evaluator):
        """Empty audio path returns WER=1.0."""
        sample = {
            "sample_id": "test_001",
            "text": "expected text",
            "language_1": "en",
            "full_text_audio_path": "",
        }

        result = evaluator.evaluate_sample(sample)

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

        assert result.named_entity == ""
        assert result.ne_wer is None

    def test_client_exception(self, sample_config, sample_audio_file):
        """Handle client exceptions."""
        failing_client = MagicMock()
        failing_client.get_audio_duration.return_value = 1000.0
        failing_client.transcribe_with_chat_template.side_effect = Exception(
            "API Error"
        )

        evaluator = WEREvaluator(
            client=failing_client, config_path=str(sample_config)
        )

        sample = {
            "sample_id": "test_001",
            "text": "expected text",
            "language_1": "en",
            "full_text_audio_path": str(sample_audio_file),
        }

        result = evaluator.evaluate_sample(sample)

        assert result.wer == -1
        assert result.predicted == ""


class TestEvaluateDataset:
    """Tests for WEREvaluator.evaluate_dataset."""

    @pytest.fixture
    def evaluator(self, sample_config, mock_client):
        return WEREvaluator(client=mock_client, config_path=str(sample_config))

    def test_evaluate_full_dataset(self, evaluator, mock_dataset, mock_client):
        """Evaluate all samples."""
        results = evaluator.evaluate_dataset(mock_dataset)

        assert len(results) == 3
        assert all(isinstance(r, EvaluationResult) for r in results)
        assert mock_client.transcribe_with_chat_template.call_count == 3

    def test_max_samples_limit(self, evaluator, mock_dataset, mock_client):
        """Limit samples with max_samples."""
        results = evaluator.evaluate_dataset(mock_dataset, max_samples=2)

        assert len(results) == 2
        assert mock_client.transcribe_with_chat_template.call_count == 2

    def test_max_samples_exceeds_dataset(self, evaluator, mock_dataset):
        """max_samples larger than dataset."""
        results = evaluator.evaluate_dataset(mock_dataset, max_samples=100)

        assert len(results) == 3

    def test_with_context(self, evaluator, mock_dataset):
        """Evaluate with context entities."""
        results = evaluator.evaluate_dataset(
            mock_dataset,
            use_context=True,
            context_entities="John Smith, Jane Doe",
        )

        assert len(results) == 3

    def test_resets_aggregator(self, evaluator, mock_dataset):
        """Aggregator resets between calls."""
        evaluator.evaluate_dataset(mock_dataset)
        evaluator.evaluate_dataset(mock_dataset)

        assert evaluator.ne_aggregator.total == 3

    def test_empty_dataset(self, evaluator):
        """Handle empty dataset."""

        class EmptyDataset:
            def __len__(self):
                return 0

            def __getitem__(self, idx):
                raise IndexError

        results = evaluator.evaluate_dataset(EmptyDataset())

        assert results == []


class TestGetStatistics:
    """Tests for get_statistics function."""

    def test_empty_results(self):
        """Empty results return empty dict."""
        stats = get_statistics([])
        assert stats == {}

    def test_stats_keys(self, eval_results_list):
        """All expected keys present."""
        stats = get_statistics(eval_results_list)

        expected_keys = [
            "avg_wer",
            "agg_wer",
            "median_wer",
            "min_wer",
            "max_wer",
            "total_sub",
            "total_ins",
            "total_del",
            "total_ref_words",
            "sample_count",
            "ne_total_entities",
            "ne_exact_matches",
            "ne_exact_match_rate",
        ]
        for key in expected_keys:
            assert key in stats, f"Missing key: {key}"

    def test_stats_values(self, eval_results_list):
        """Statistics values are correct."""
        stats = get_statistics(eval_results_list)

        assert stats["sample_count"] == 3
        assert stats["min_wer"] == 0.0
        assert stats["ne_total_entities"] == 3
        assert stats["ne_exact_matches"] == 2

    def test_wer_aggregation(self, eval_results_list):
        """WER values are aggregated correctly."""
        stats = get_statistics(eval_results_list)

        wers = [r.wer for r in eval_results_list if r.predicted and r.wer >= 0]
        assert stats["avg_wer"] == pytest.approx(np.mean(wers))
        assert stats["median_wer"] == pytest.approx(np.median(wers))


class TestSaveLoadResults:
    """Tests for save/load functions."""

    def test_save_creates_file(self, tmp_path, eval_results_list):
        """Save creates file."""
        output = tmp_path / "results.jsonl"
        save_results_to_json(eval_results_list, str(output))
        assert output.exists()

    def test_save_creates_parent_dirs(self, tmp_path, eval_results_list):
        """Save creates parent directories."""
        output = tmp_path / "nested" / "dir" / "results.jsonl"
        save_results_to_json(eval_results_list, str(output))
        assert output.exists()

    def test_load_results(self, tmp_path, eval_results_list):
        """Load results from file."""
        output = tmp_path / "results.jsonl"
        save_results_to_json(eval_results_list, str(output))

        loaded = load_results_from_json(str(output))

        assert len(loaded) == 3
        assert loaded[0].sample_id == "test_001"

    def test_roundtrip(self, tmp_path, eval_results_list):
        """Save -> load roundtrip preserves data."""
        output = tmp_path / "results.jsonl"
        save_results_to_json(eval_results_list, str(output))
        loaded = load_results_from_json(str(output))

        for original, restored in zip(eval_results_list, loaded):
            assert restored.sample_id == original.sample_id
            assert restored.wer == original.wer
            if original.ne_wer:
                assert restored.ne_wer.word_wer == original.ne_wer.word_wer

    def test_load_skips_invalid_lines(self, tmp_path):
        """Load skips invalid JSON lines."""
        file = tmp_path / "mixed.jsonl"
        file.write_text(
            '{"sample_id":"test","ground_truth":"a","predicted":"b","wer":0.0,"wer_measure":{},"language_code":"en"}\n'
            "invalid json\n"
            '{"sample_id":"test2","ground_truth":"a","predicted":"b","wer":0.5,"wer_measure":{},"language_code":"de"}\n'
        )

        loaded = load_results_from_json(str(file))

        assert len(loaded) == 2

    def test_load_skips_empty_lines(self, tmp_path):
        """Load skips empty lines."""
        file = tmp_path / "with_empty.jsonl"
        file.write_text(
            '{"sample_id":"test","ground_truth":"a","predicted":"b","wer":0.0,"wer_measure":{},"language_code":"en"}\n'
            "\n"
            '{"sample_id":"test2","ground_truth":"a","predicted":"b","wer":0.5,"wer_measure":{},"language_code":"de"}\n'
        )

        loaded = load_results_from_json(str(file))

        assert len(loaded) == 2
