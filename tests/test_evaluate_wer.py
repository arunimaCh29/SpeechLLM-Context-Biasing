"""Tests for evaluate_wer.py script."""

import json
import pytest
from pathlib import Path

from speechllm.evaluate_wer import get_high_nwer_entities
from speechllm.wer_ne import  save_results_to_json, load_results_from_json, get_statistics
from speechllm.run_evaluation import get_high_nwer_entities as new_get_high_nwer_entities



class TestGetHighNWEREntities:
    """Tests for get_high_nwer_entities function."""

    def test_filters_by_threshold(self, sample_results_jsonl):
        """Filter entities above threshold."""
        result = get_high_nwer_entities(str(sample_results_jsonl), threshold=0.1)

        assert "Jane" in result  # char_er=0.15 > 0.1
        assert "Bob" in result  # char_er=0.25 > 0.1
        assert "John" not in result  # char_er=0.05 < 0.1

    def test_custom_threshold(self, sample_results_jsonl):
        """Custom threshold value."""
        result = get_high_nwer_entities(str(sample_results_jsonl), threshold=0.2)

        assert "Bob" in result
        assert "Jane" not in result
        assert "John" not in result

    def test_default_threshold(self, sample_results_jsonl):
        """Default threshold is 0.1."""
        result = get_high_nwer_entities(str(sample_results_jsonl))

        assert "Jane" in result
        assert "Bob" in result

    def test_file_not_found(self):
        """Handle missing file."""
        result = get_high_nwer_entities("/nonexistent/file.jsonl")
        assert result == set()

    def test_empty_file(self, tmp_path):
        """Handle empty file."""
        empty_file = tmp_path / "empty.jsonl"
        empty_file.touch()

        result = get_high_nwer_entities(str(empty_file))

        assert result == set()

    def test_invalid_json_lines(self, tmp_path):
        """Skip invalid JSON lines."""
        file = tmp_path / "mixed.jsonl"
        file.write_text(
            '{"named_entity": "Valid", "ne_wer": {"char_er": 0.2}}\n'
            "invalid json\n"
            '{"named_entity": "Also Valid", "ne_wer": {"char_er": 0.3}}\n'
        )

        result = get_high_nwer_entities(str(file), threshold=0.1)

        assert "Valid" in result
        assert "Also Valid" in result

    def test_missing_named_entity(self, tmp_path):
        """Handle missing named_entity field."""
        file = tmp_path / "missing.jsonl"
        file.write_text(
            '{"sample_id": "001"}\n'
            '{"named_entity": "Bob", "ne_wer": {"char_er": 0.2}}\n'
        )

        result = get_high_nwer_entities(str(file), threshold=0.1)

        assert result == {"Bob"}

    def test_missing_ne_wer(self, tmp_path):
        """Handle missing ne_wer field."""
        file = tmp_path / "missing_wer.jsonl"
        file.write_text(
            '{"named_entity": "Jane"}\n'
            '{"named_entity": "Bob", "ne_wer": {"char_er": 0.2}}\n'
        )

        result = get_high_nwer_entities(str(file), threshold=0.1)

        assert result == {"Bob"}

    def test_null_values(self, tmp_path):
        """Handle null values."""
        file = tmp_path / "nulls.jsonl"
        file.write_text(
            '{"named_entity": null, "ne_wer": {"char_er": 0.2}}\n'
            '{"named_entity": "Jane", "ne_wer": null}\n'
            '{"named_entity": "Bob", "ne_wer": {"char_er": 0.2}}\n'
        )

        result = get_high_nwer_entities(str(file), threshold=0.1)

        assert result == {"Bob"}

    def test_returns_unique_entities(self, tmp_path):
        """Returns unique entities only."""
        file = tmp_path / "duplicates.jsonl"
        file.write_text(
            '{"named_entity": "Bob", "ne_wer": {"char_er": 0.2}}\n'
            '{"named_entity": "Bob", "ne_wer": {"char_er": 0.3}}\n'
            '{"named_entity": "Bob", "ne_wer": {"char_er": 0.4}}\n'
        )

        result = get_high_nwer_entities(str(file), threshold=0.1)

        assert result == {"Bob"}
        assert len(result) == 1



class TestEvaluationWorkflow:
    """Integration tests for evaluation workflow."""

    def test_filter_and_format_entities(self, sample_results_jsonl):
        """Filter entities and format as string."""
        high_nwer = get_high_nwer_entities(str(sample_results_jsonl), threshold=0.1)
        entity_string = ", ".join(sorted(high_nwer))

        assert "Bob" in entity_string
        assert "Jane" in entity_string
        assert "John" not in entity_string
        assert ", " in entity_string

    def test_full_stats_workflow(self, tmp_path, eval_results_list):
        """Full workflow: save -> load -> stats."""

        # Save results
        output = tmp_path / "results.jsonl"
        save_results_to_json(eval_results_list, str(output))

        # Load results
        loaded = load_results_from_json(str(output))
        assert len(loaded) == 3

        # Calculate statistics
        stats = get_statistics(loaded)
        assert stats["sample_count"] == 3
        assert "ne_total_entities" in stats