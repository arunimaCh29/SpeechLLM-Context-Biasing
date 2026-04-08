"""
JSONL Dataset Loader for WER Evaluation

This module provides a streaming dataset loader that reads from the metadata
JSONL file without loading all data into memory. It supports filtering by
language codes and grouping samples by language.
"""

import json
import os
from typing import Any, Dict, Iterator, List, Optional

from speechllm.config.config_loader import load_config
from speechllm.logger import get_logger

logger = get_logger(__name__, "jsonl_dataset.log")


class JSONLDataset:
    """Streaming JSONL dataset that doesn't load all data into memory."""

    def __init__(
        self,
        jsonl_path: str,
        language_codes: Optional[List[str]] = None,
        streaming: bool = True,
        config_path: str = "config.yaml",
    ):
        """
        Initialize the JSONL dataset loader.

        Args:
            jsonl_path: Path to the JSONL metadata file
            language_codes: List of language codes to filter (e.g., ['en', 'fr', 'de'])
            streaming: Whether to use streaming mode (memory efficient)
            config_path: Path to config.yaml for loading language codes
        """
        self.jsonl_path = jsonl_path
        self.streaming = streaming
        self._num_lines = None

        # Load language codes from config if not provided
        if language_codes is None:
            self.language_codes = self._load_language_codes(config_path)
        else:
            self.language_codes = language_codes

        logger.info(
            f"Initialized JSONLDataset with {len(self.language_codes)} language codes: {self.language_codes}"
        )

    def _load_language_codes(self, config_path: str) -> List[str]:
        """Load language codes from config.yaml using Config class."""
        try:
            config = load_config(config_path)
            # Get language codes from languages.targets
            languages = config.languages
            targets = languages.get("targets", [])
            if targets:
                return targets

            # Default language codes if not found
            logger.warning(
                "Using default language codes: ['en', 'fr', 'de', 'es', 'it']"
            )
            return ["en", "fr", "de", "es", "it"]

        except Exception as e:
            logger.warning(f"Error loading config: {e}. Using default language codes.")
            return ["en", "fr", "de", "es", "it"]

    def __iter__(self) -> Iterator[Dict]:
        """Iterate over JSONL file without loading all into memory."""
        if not os.path.exists(self.jsonl_path):
            raise FileNotFoundError(f"JSONL file not found: {self.jsonl_path}")

        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        sample = json.loads(line)
                        # Filter by language if specified
                        if self.language_codes:
                            if sample.get("language_1") in self.language_codes:
                                yield sample
                        else:
                            yield sample
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse JSON line: {e}")
                        continue

    def __len__(self):
        """Get total count (requires reading file)."""
        if self._num_lines is None:
            with open(self.jsonl_path, "r", encoding="utf-8") as f:
                self._num_lines = sum(1 for _ in f if _.strip())
        return self._num_lines

    def get_samples_by_language(self) -> Dict[str, List[Dict]]:
        """
        Group samples by language_1 field.

        Returns:
            Dictionary mapping language code to list of samples
        """
        samples_by_lang: Dict[str, List[Dict]] = {}

        for sample in self:
            lang = sample.get("language_1", "unknown")
            if lang not in samples_by_lang:
                samples_by_lang[lang] = []
            samples_by_lang[lang].append(sample)

        return samples_by_lang

    def validate_audio_paths(self, base_dir: str = ".") -> List[Dict]:
        """
        Validate that audio paths exist for all samples.

        Args:
            base_dir: Base directory for resolving relative paths

        Returns:
            List of samples with missing audio files (for logging/warning)
        """
        missing = []

        for sample in self:
            audio_path = sample.get("full_text_audio_path")
            if audio_path:
                full_path = (
                    os.path.join(base_dir, audio_path)
                    if not os.path.isabs(audio_path)
                    else audio_path
                )
                if not os.path.exists(full_path):
                    missing.append(
                        {
                            "sample_id": sample.get("sample_id"),
                            "audio_path": full_path,
                            "language": sample.get("language_1"),
                        }
                    )

        if missing:
            logger.warning(f"Found {len(missing)} samples with missing audio files")

        return missing


def load_jsonl_samples(
    jsonl_path: str,
    language_codes: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
) -> List[Dict]:
    """
    Load samples from JSONL file with optional filtering.

    Args:
        jsonl_path: Path to the JSONL file
        language_codes: Filter by these language codes
        max_samples: Maximum number of samples to load

    Returns:
        List of sample dictionaries
    """
    dataset = JSONLDataset(jsonl_path=jsonl_path, language_codes=language_codes)
    samples = []

    for i, sample in enumerate(dataset):
        if max_samples and i >= max_samples:
            break
        samples.append(sample)

    logger.info(f"Loaded {len(samples)} samples from {jsonl_path}")
    return samples


def group_samples_by_language(samples: List[Dict]) -> Dict[str, List[Dict]]:
    """
    Group samples by language_1 field.

    Args:
        samples: List of sample dictionaries

    Returns:
        Dictionary mapping language code to list of samples
    """
    samples_by_lang: Dict[str, List[Dict]] = {}

    for sample in samples:
        lang = sample.get("language_1", "unknown")
        if lang not in samples_by_lang:
            samples_by_lang[lang] = []
        samples_by_lang[lang].append(sample)


# =============================================================================
# Generic JSONL Utility Functions
# =============================================================================


def load_samples_from_jsonl(
    jsonl_path: str,
    language_codes: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load samples from a JSONL file with optional filtering.

    Args:
        jsonl_path: Path to JSONL file
        language_codes: Optional list of language codes to filter
        max_samples: Maximum number of samples to load

    Returns:
        List of sample dictionaries
    """
    samples = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    sample = json.loads(line)

                    # Filter by language if specified
                    if language_codes:
                        lang = sample.get("language_code") or sample.get("language_1")
                        if lang not in language_codes:
                            continue

                    samples.append(sample)

                    if max_samples and len(samples) >= max_samples:
                        break
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse JSON line: {e}")
                    continue

    logger.info(f"Loaded {len(samples)} samples from {jsonl_path}")
    return samples


def write_to_jsonl(
    results: List[Dict[str, Any]],
    output_path: str,
) -> int:
    """
    Write results to a JSONL file.

    Args:
        results: List of result dictionaries
        output_path: Path to output JSONL file

    Returns:
        Number of records written
    """
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    logger.info(f"Wrote {len(results)} records to {output_path}")
    return len(results)

    return samples_by_lang
