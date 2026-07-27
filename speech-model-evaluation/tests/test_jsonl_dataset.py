"""Tests for jsonl_dataset.py module."""

import json
import pytest

from speechllm.evaluation.jsonl_dataset import (
    JSONLDataset,
    group_samples_by_language,
    load_jsonl_samples,
)


class TestJSONLDataset:
    """Tests for JSONLDataset class."""

    def test_init_with_language_codes(self):
        """Initialize with custom language codes."""
        dataset = JSONLDataset(
            jsonl_path="/fake/path.jsonl",
            language_codes=["en", "de"],
        )
        assert dataset.jsonl_path == "/fake/path.jsonl"
        assert dataset.language_codes == ["en", "de"]
        assert dataset.streaming is True

    def test_init_without_language_codes(self):
        """Initialize without language codes uses defaults."""
        dataset = JSONLDataset(jsonl_path="/fake/path.jsonl")
        assert dataset.jsonl_path == "/fake/path.jsonl"
        # Should use default language codes
        assert isinstance(dataset.language_codes, list)

    def test_iter_with_valid_file(self, tmp_path):
        """Iterate over valid JSONL file."""
        jsonl_file = tmp_path / "test.jsonl"
        jsonl_file.write_text(
            '{"sample_id": "1", "language_1": "en", "text": "hello"}\n'
            '{"sample_id": "2", "language_1": "de", "text": "hallo"}\n'
            '{"sample_id": "3", "language_1": "en", "text": "world"}\n'
        )

        dataset = JSONLDataset(jsonl_path=str(jsonl_file), language_codes=["en"])
        samples = list(dataset)

        assert len(samples) == 2
        assert samples[0]["sample_id"] == "1"
        assert samples[1]["sample_id"] == "3"

    def test_iter_with_invalid_json(self, tmp_path):
        """Handle invalid JSON lines gracefully."""
        jsonl_file = tmp_path / "test.jsonl"
        jsonl_file.write_text(
            '{"sample_id": "1", "language_1": "en"}\n'
            'invalid json\n'
            '{"sample_id": "2", "language_1": "en"}\n'
        )

        dataset = JSONLDataset(jsonl_path=str(jsonl_file), language_codes=["en"])
        samples = list(dataset)

        # Should skip invalid line and continue
        assert len(samples) == 2

    def test_iter_file_not_found(self):
        """Raise error for missing file."""
        dataset = JSONLDataset(jsonl_path="/nonexistent/file.jsonl")

        with pytest.raises(FileNotFoundError):
            list(dataset)

    def test_len(self, tmp_path):
        """Get count of lines in file."""
        jsonl_file = tmp_path / "test.jsonl"
        jsonl_file.write_text(
            '{"sample_id": "1"}\n'
            '{"sample_id": "2"}\n'
            '{"sample_id": "3"}\n'
        )

        dataset = JSONLDataset(jsonl_path=str(jsonl_file))
        assert len(dataset) == 3

    def test_len_empty_file(self, tmp_path):
        """Handle empty file."""
        jsonl_file = tmp_path / "empty.jsonl"
        jsonl_file.write_text("")

        dataset = JSONLDataset(jsonl_path=str(jsonl_file))
        assert len(dataset) == 0

    def test_get_samples_by_language(self, tmp_path):
        """Group samples by language."""
        jsonl_file = tmp_path / "test.jsonl"
        jsonl_file.write_text(
            '{"sample_id": "1", "language_1": "en"}\n'
            '{"sample_id": "2", "language_1": "de"}\n'
            '{"sample_id": "3", "language_1": "en"}\n'
            '{"sample_id": "4", "language_1": "fr"}\n'
        )

        dataset = JSONLDataset(jsonl_path=str(jsonl_file))
        samples_by_lang = dataset.get_samples_by_language()

        assert "en" in samples_by_lang
        assert "de" in samples_by_lang
        assert "fr" in samples_by_lang
        assert len(samples_by_lang["en"]) == 2
        assert len(samples_by_lang["de"]) == 1
        assert len(samples_by_lang["fr"]) == 1

    def test_validate_audio_paths_all_exist(self, tmp_path):
        """Validate audio paths when all exist."""
        jsonl_file = tmp_path / "test.jsonl"
        # Create a dummy audio file
        audio_dir = tmp_path / "audio"
        audio_dir.mkdir()
        audio_file = audio_dir / "test.wav"
        audio_file.write_bytes(b"dummy")

        jsonl_file.write_text(
            json.dumps(
                {
                    "sample_id": "1",
                    "full_text_audio_path": str(audio_file),
                    "language_1": "en",
                }
            )
            + "\n"
        )

        dataset = JSONLDataset(jsonl_path=str(jsonl_file))
        missing = dataset.validate_audio_paths(base_dir=str(tmp_path))

        assert len(missing) == 0

    def test_validate_audio_paths_missing_files(self, tmp_path):
        """Detect missing audio files."""
        jsonl_file = tmp_path / "test.jsonl"
        jsonl_file.write_text(
            '{"sample_id": "1", "full_text_audio_path": "/nonexistent/audio.wav", "language_1": "en"}\n'
        )

        dataset = JSONLDataset(jsonl_path=str(jsonl_file))
        missing = dataset.validate_audio_paths()

        assert len(missing) == 1
        assert missing[0]["sample_id"] == "1"


class TestLoadJsonlSamples:
    """Tests for load_jsonl_samples function."""

    def test_load_with_max_samples(self, tmp_path):
        """Limit number of samples loaded."""
        jsonl_file = tmp_path / "test.jsonl"
        jsonl_file.write_text(
            '{"sample_id": "1", "language_1": "en"}\n'
            '{"sample_id": "2", "language_1": "en"}\n'
            '{"sample_id": "3", "language_1": "en"}\n'
        )

        # Pass empty list to disable filtering
        samples = load_jsonl_samples(str(jsonl_file), language_codes=[], max_samples=2)

        assert len(samples) == 2

    def test_load_with_language_filter(self, tmp_path):
        """Filter by language codes."""
        jsonl_file = tmp_path / "test.jsonl"
        jsonl_file.write_text(
            '{"sample_id": "1", "language_1": "en"}\n'
            '{"sample_id": "2", "language_1": "de"}\n'
            '{"sample_id": "3", "language_1": "en"}\n'
        )

        samples = load_jsonl_samples(str(jsonl_file), language_codes=["de"])

        assert len(samples) == 1
        assert samples[0]["sample_id"] == "2"


class TestGroupSamplesByLanguage:
    """Tests for group_samples_by_language function."""

    def test_group_samples(self):
        """Group samples by language."""
        samples = [
            {"sample_id": "1", "language_1": "en"},
            {"sample_id": "2", "language_1": "de"},
            {"sample_id": "3", "language_1": "en"},
        ]

        grouped = group_samples_by_language(samples)

        assert grouped is not None
        assert "en" in grouped
        assert "de" in grouped
        assert len(grouped["en"]) == 2
        assert len(grouped["de"]) == 1

    def test_group_samples_unknown_language(self):
        """Handle samples without language field."""
        samples = [
            {"sample_id": "1"},
            {"sample_id": "2", "language_1": "en"},
        ]

        grouped = group_samples_by_language(samples)

        assert grouped is not None
        assert "unknown" in grouped
        assert grouped["unknown"][0]["sample_id"] == "1"
