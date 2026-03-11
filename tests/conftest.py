"""Test fixtures for SpeechLLM evaluation tests."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from speechllm.wer_ne import EvaluationResult, NEWERResult
from speechllm.speechllm_client import AudioTranscription


# Sample Data Fixtures


@pytest.fixture
def sample_ne_wer_perfect() -> NEWERResult:
    """Perfect NE-WER match."""
    return NEWERResult(
        word_wer=0.0, word_ins=0, word_del=0, word_sub=0,
        word_hits=2, ref_words=2,
        char_er=0.0, char_ins=0, char_del=0, char_sub=0,
        ref_chars=10, exact_match=True, matched_span="john smith"
    )


@pytest.fixture
def sample_ne_wer_partial() -> NEWERResult:
    """Partial NE-WER match with errors."""
    return NEWERResult(
        word_wer=0.5, word_ins=0, word_del=0, word_sub=1,
        word_hits=1, ref_words=2,
        char_er=0.3, char_ins=0, char_del=0, char_sub=3,
        ref_chars=10, exact_match=False, matched_span="john smit"
    )


@pytest.fixture
def sample_eval_result(sample_ne_wer_perfect) -> EvaluationResult:
    """Single evaluation result."""
    return EvaluationResult(
        sample_id="test_001",
        ground_truth="hello world this is John Smith",
        predicted="hello world this is John Smith",
        wer=0.0,
        wer_measure={"wer": 0.0, "substitutions": 0, "insertions": 0, 
                     "deletions": 0, "hits": 2,
                     "truth": [["hello", "world"]]},
        language_code="en",
        audio_path="/tmp/audio.wav",
        audio_duration_ms=1000.0,
        named_entity="John Smith",
        ne_wer=sample_ne_wer_perfect
    )


@pytest.fixture
def sample_eval_results() -> List[EvaluationResult]:
    """Multiple evaluation results for statistics testing."""
    return [
        EvaluationResult(
            sample_id="test_001",
            ground_truth="hello world test",
            predicted="hello world test",
            wer=0.0,
            wer_measure={"wer": 0.0, "substitutions": 0, "insertions": 0,
                        "deletions": 0, "hits": 3, "truth": [["hello", "world", "test"]]},
            language_code="en",
            named_entity="John",
            ne_wer=NEWERResult(word_wer=0.0, exact_match=True, ref_words=1, ref_chars=4)
        ),
        EvaluationResult(
            sample_id="test_002",
            ground_truth="another test",
            predicted="another test",
            wer=0.0,
            wer_measure={"wer": 0.0, "substitutions": 0, "insertions": 0,
                        "deletions": 0, "hits": 2, "truth": [["another", "test"]]},
            language_code="de",
            named_entity="Jane",
            ne_wer=NEWERResult(word_wer=0.0, exact_match=True, ref_words=1, ref_chars=4)
        ),
        EvaluationResult(
            sample_id="test_003",
            ground_truth="with errors here",
            predicted="with error here",
            wer=0.33,
            wer_measure={"wer": 0.33, "substitutions": 1, "insertions": 0,
                        "deletions": 0, "hits": 2, "truth": [["with", "errors", "here"]]},
            language_code="en",
            named_entity="Bob",
            ne_wer=NEWERResult(word_wer=1.0, exact_match=False, word_sub=1, 
                              ref_words=1, char_er=0.5, ref_chars=3)
        ),
    ]


# Mock Fixtures


@pytest.fixture
def mock_client():
    """Mock SpeechLLM client."""
    client = MagicMock()
    client.transcribe_with_chat_template.return_value = AudioTranscription(
        text="mock transcription", language="en"
    )
    client.get_audio_duration.return_value = 1000.0
    return client


@pytest.fixture
def sample_config(tmp_path) -> Path:
    """Create temporary config file."""
    config = tmp_path / "config.yaml"
    config.write_text("""
evaluation:
  prompts:
    default: "Transcribe this {language} audio"
  context_prompts:
    default: "Names: {named_entities}. Transcribe {language_name} audio"
""")
    return config


@pytest.fixture
def sample_audio_file(tmp_path) -> Path:
    """Create a dummy audio file."""
    audio = tmp_path / "test_audio.wav"
    audio.write_bytes(b"RIFF" + b"\x00" * 100)  # Minimal WAV header
    return audio



@pytest.fixture
def mock_dataset(sample_audio_file):
    """Mock audio dataset."""
    samples = [
        {
            "sample_id": f"sample_{i:03d}",
            "text": f"Test sentence number {i}",
            "named_entity": ["John", "Jane", "Bob"][i % 3],
            "language_1": ["en", "de", "es"][i % 3],
            "full_text_audio_path": str(sample_audio_file),
        }
        for i in range(3)
    ]
    
    class MockDataset:
        def __init__(self, data):
            self._data = data
        def __len__(self):
            return len(self._data)
        def __getitem__(self, idx):
            return self._data[idx]
    
    return MockDataset(samples)


@pytest.fixture
def sample_results_jsonl(tmp_path) -> Path:
    """Create sample results JSONL file."""
    results_file = tmp_path / "results.jsonl"
    results = [
        {"sample_id": "001", "named_entity": "John", "ne_wer": {"char_er": 0.05}},
        {"sample_id": "002", "named_entity": "Jane", "ne_wer": {"char_er": 0.15}},
        {"sample_id": "003", "named_entity": "Bob", "ne_wer": {"char_er": 0.25}},
    ]
    with open(results_file, 'w') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')
    return results_file