"""Tests for calculate_folder_stats.py module."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from speechllm.evaluation.calculate_folder_stats import (
    EVAL_FILE_PATTERN,
    calculate_file_statistics,
    calculate_folder_statistics,
    find_jsonl_files,
    parse_eval_filename,
    save_statistics,
)


class TestParseEvalFilename:
    """Tests for parse_eval_filename function."""

    def test_parse_valid_filename(self):
        """Parse valid evaluation filename."""
        result = parse_eval_filename("evaluation_results_data_700_llama3_1_8b.jsonl")
        assert result == ("data_700", "llama3_1_8b")

    def test_parse_another_valid_filename(self):
        """Parse another valid filename."""
        result = parse_eval_filename("evaluation_results_gpt_test_model.jsonl")
        assert result == ("gpt", "test_model")

    def test_parse_invalid_filename(self):
        """Return None for invalid filename."""
        result = parse_eval_filename("invalid_file.jsonl")
        assert result is None

    def test_parse_filename_no_prefix(self):
        """Return None for filename without evaluation_results prefix."""
        result = parse_eval_filename("results_data.jsonl")
        assert result is None


class TestFindJsonlFiles:
    """Tests for find_jsonl_files function."""

    def test_find_evaluation_files(self, tmp_path):
        """Find evaluation JSONL files."""
        # Create test files
        (tmp_path / "evaluation_results_data_700_model1.jsonl").touch()
        (tmp_path / "evaluation_results_data_700_model2.jsonl").touch()
        (tmp_path / "other_file.jsonl").touch()
        (tmp_path / "readme.md").touch()

        files = find_jsonl_files(tmp_path)

        assert len(files) == 2
        file_names = [f.name for f in files]
        assert "evaluation_results_data_700_model1.jsonl" in file_names
        assert "evaluation_results_data_700_model2.jsonl" in file_names

    def test_no_matching_files(self, tmp_path):
        """Return empty list when no matching files."""
        (tmp_path / "other_file.jsonl").touch()
        (tmp_path / "readme.md").touch()

        files = find_jsonl_files(tmp_path)

        assert len(files) == 0

    def test_empty_folder(self, tmp_path):
        """Return empty list for empty folder."""
        files = find_jsonl_files(tmp_path)
        assert len(files) == 0


class TestCalculateFileStatistics:
    """Tests for calculate_file_statistics function."""

    def test_calculate_statistics(self, tmp_path):
        """Calculate statistics for a single file."""
        # Create a test JSONL file with evaluation results
        result_file = tmp_path / "evaluation_results_test_model.jsonl"
        result_file.write_text(
            json.dumps(
                {
                    "sample_id": "1",
                    "ground_truth": "hello world",
                    "predicted": "hello world",
                    "wer": 0.0,
                    "wer_measure": {"wer": 0.0},
                    "language_code": "en",
                }
            )
            + "\n"
            + json.dumps(
                {
                    "sample_id": "2",
                    "ground_truth": "hello world",
                    "predicted": "hello",
                    "wer": 0.5,
                    "wer_measure": {"wer": 0.5},
                    "language_code": "en",
                }
            )
            + "\n"
        )

        stats = calculate_file_statistics(result_file)

        assert stats["base_name"] == "test"
        assert stats["model_name"] == "model"
        assert stats["sample_count"] == 2
        assert "statistics" in stats

    def test_empty_file(self, tmp_path):
        """Handle empty JSONL file."""
        result_file = tmp_path / "evaluation_results_test.jsonl"
        result_file.write_text("")

        stats = calculate_file_statistics(result_file)

        assert "error" in stats
        assert stats["sample_count"] == 0


class TestCalculateFolderStatistics:
    """Tests for calculate_folder_statistics function."""

    def test_calculate_folder_stats(self, tmp_path):
        """Calculate statistics for folder with multiple files."""
        # Create test files
        file1 = tmp_path / "evaluation_results_data_700_model1.jsonl"
        file1.write_text(
            json.dumps(
                {
                    "sample_id": "1",
                    "ground_truth": "hello",
                    "predicted": "hello",
                    "wer": 0.0,
                    "wer_measure": {"wer": 0.0},
                    "language_code": "en",
                }
            )
            + "\n"
        )

        file2 = tmp_path / "evaluation_results_data_700_model2.jsonl"
        file2.write_text(
            json.dumps(
                {
                    "sample_id": "2",
                    "ground_truth": "world",
                    "predicted": "world",
                    "wer": 0.0,
                    "wer_measure": {"wer": 0.0},
                    "language_code": "en",
                }
            )
            + "\n"
        )

        stats = calculate_folder_statistics(tmp_path)

        assert stats["total_files"] == 2
        assert stats["total_samples"] == 2
        assert len(stats["files"]) == 2
        assert stats["overall"] is not None

    def test_no_files_in_folder(self, tmp_path):
        """Handle folder with no evaluation files."""
        (tmp_path / "other.txt").touch()

        stats = calculate_folder_statistics(tmp_path)

        assert "error" in stats
        assert stats["total_files"] == 0


class TestSaveStatistics:
    """Tests for save_statistics function."""

    def test_save_to_json(self, tmp_path):
        """Save statistics to JSON file."""
        stats = {
            "total_files": 2,
            "total_samples": 10,
            "files": [],
            "overall": {"sample_count": 10},
        }

        output_path = tmp_path / "stats.json"
        save_statistics(stats, output_path)

        assert output_path.exists()

        # Verify content
        with open(output_path) as f:
            loaded = json.load(f)
            assert loaded["total_files"] == 2


class TestEvalFilePattern:
    """Tests for EVAL_FILE_PATTERN regex."""

    def test_pattern_matches(self):
        """Pattern should match valid filenames."""
        assert EVAL_FILE_PATTERN.match("evaluation_results_data_model.jsonl")
        assert EVAL_FILE_PATTERN.match("evaluation_results_test_123.jsonl")

    def test_pattern_no_match(self):
        """Pattern should not match invalid filenames."""
        assert not EVAL_FILE_PATTERN.match("results.jsonl")
        assert not EVAL_FILE_PATTERN.match("evaluation_results.jsonl")
        assert not EVAL_FILE_PATTERN.match("eval_results_model.jsonl")
