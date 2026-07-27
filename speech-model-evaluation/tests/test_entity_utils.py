"""Tests for entity_utils.py module."""

import json
import pytest

from speechllm.evaluation.entity_utils import (
    format_context_entities,
    format_context_entities_with_phoneme,
    get_entity_phoneme_dict_from_results,
    get_high_nwer_entities,
)


class TestGetHighNWEREntities:
    """Tests for get_high_nwer_entities function."""

    def test_filters_by_threshold(self, tmp_path):
        """Filter entities above threshold."""
        result_file = tmp_path / "results.jsonl"
        result_file.write_text(
            json.dumps({"named_entity": "John", "ne_wer": {"char_er": 0.05}})
            + "\n"
            + json.dumps({"named_entity": "Jane", "ne_wer": {"char_er": 0.15}})
            + "\n"
            + json.dumps({"named_entity": "Bob", "ne_wer": {"char_er": 0.25}})
            + "\n"
        )

        result = get_high_nwer_entities(str(result_file), threshold=0.1)

        assert "Jane" in result  # char_er=0.15 > 0.1
        assert "Bob" in result  # char_er=0.25 > 0.1
        assert "John" not in result  # char_er=0.05 < 0.1

    def test_custom_threshold(self, tmp_path):
        """Custom threshold value."""
        result_file = tmp_path / "results.jsonl"
        result_file.write_text(
            json.dumps({"named_entity": "John", "ne_wer": {"char_er": 0.05}})
            + "\n"
            + json.dumps({"named_entity": "Jane", "ne_wer": {"char_er": 0.15}})
            + "\n"
            + json.dumps({"named_entity": "Bob", "ne_wer": {"char_er": 0.25}})
            + "\n"
        )

        result = get_high_nwer_entities(str(result_file), threshold=0.2)

        assert "Bob" in result
        assert "Jane" not in result
        assert "John" not in result

    def test_default_threshold(self, tmp_path):
        """Default threshold is 0.1."""
        result_file = tmp_path / "results.jsonl"
        result_file.write_text(
            json.dumps({"named_entity": "John", "ne_wer": {"char_er": 0.05}})
            + "\n"
            + json.dumps({"named_entity": "Jane", "ne_wer": {"char_er": 0.15}})
            + "\n"
        )

        result = get_high_nwer_entities(str(result_file))

        assert "Jane" in result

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


class TestFormatContextEntities:
    """Tests for format_context_entities function."""

    def test_format_single_entity(self):
        """Format single entity."""
        result = format_context_entities({"John"})
        assert result == "John"

    def test_format_multiple_entities(self):
        """Format multiple entities sorted alphabetically."""
        result = format_context_entities({"John", "Alice", "Bob"})
        assert result == "Alice, Bob, John"

    def test_format_empty_set(self):
        """Format empty set."""
        result = format_context_entities(set())
        assert result == ""


class TestGetEntityPhonemeDictFromResults:
    """Tests for get_entity_phoneme_dict_from_results function."""

    def test_extract_phonemes(self, tmp_path):
        """Extract phonemes for high NE-WER entities."""
        result_file = tmp_path / "results.jsonl"
        result_file.write_text(
            json.dumps(
                {
                    "named_entity": "John",
                    "ne_wer": {"char_er": 0.05},
                    "phoneme": {"ipa": "dʒɒn"},
                }
            )
            + "\n"
            + json.dumps(
                {
                    "named_entity": "Jane",
                    "ne_wer": {"char_er": 0.15},
                    "phoneme": {"ipa": "dʒeɪn"},
                }
            )
            + "\n"
        )

        result = get_entity_phoneme_dict_from_results(str(result_file), threshold=0.1)

        assert "Jane" in result
        assert result["Jane"] == "dʒeɪn"
        assert "John" not in result

    def test_empty_phoneme(self, tmp_path):
        """Handle entities without phoneme data."""
        result_file = tmp_path / "results.jsonl"
        result_file.write_text(
            json.dumps(
                {
                    "named_entity": "John",
                    "ne_wer": {"char_er": 0.15},
                    "phoneme": {},
                }
            )
            + "\n"
        )

        result = get_entity_phoneme_dict_from_results(str(result_file), threshold=0.1)

        assert "John" not in result

    def test_file_not_found(self):
        """Handle missing file."""
        result = get_entity_phoneme_dict_from_results("/nonexistent/file.jsonl")
        assert result == {}


class TestFormatContextEntitiesWithPhoneme:
    """Tests for format_context_entities_with_phoneme function."""

    def test_format_with_phonemes(self):
        """Format entities with phonemes."""
        entity_phoneme_dict = {"John": "dʒɒn", "Jane": "dʒeɪn"}
        result = format_context_entities_with_phoneme(entity_phoneme_dict)

        assert "John:dʒɒn" in result
        assert "Jane:dʒeɪn" in result

    def test_format_empty_dict(self):
        """Format empty dictionary."""
        result = format_context_entities_with_phoneme({})
        assert result == ""

    def test_format_entity_without_phoneme(self):
        """Handle entity without phoneme value."""
        entity_phoneme_dict = {"John": "", "Jane": "dʒeɪn"}
        result = format_context_entities_with_phoneme(entity_phoneme_dict)

        assert "Jane:dʒeɪn" in result
        # Entity without phoneme should just be the entity name
        assert "John" in result
