"""Test fixtures for SpeechLLM evaluation tests."""

import json
from pathlib import Path
from typing import List
from unittest.mock import MagicMock

import pytest

from speechllm.speechllm_client import AudioTranscription
from speechllm.evaluation.wer_ne import EvaluationResult, NEWERResult


@pytest.fixture
def ne_wer_perfect() -> NEWERResult:
    """Perfect NE-WER match."""
    return NEWERResult(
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
        ref_chars=10,
        exact_match=True,
        matched_span="john smith",
    )


@pytest.fixture
def ne_wer_partial() -> NEWERResult:
    """Partial NE-WER match with errors."""
    return NEWERResult(
        word_wer=0.5,
        word_ins=0,
        word_del=0,
        word_sub=1,
        word_hits=1,
        ref_words=2,
        char_er=0.3,
        char_ins=0,
        char_del=0,
        char_sub=3,
        ref_chars=10,
        exact_match=False,
        matched_span="john smit",
    )


@pytest.fixture
def eval_result_perfect(ne_wer_perfect) -> EvaluationResult:
    """Perfect evaluation result."""
    return EvaluationResult(
        sample_id="test_001",
        ground_truth="hello world this is John Smith",
        predicted="hello world this is john smith",
        wer=0.0,
        wer_measure={
            "wer": 0.0,
            "substitutions": 0,
            "insertions": 0,
            "deletions": 0,
            "hits": 2,
            "truth": [["hello", "world", "john", "smith"]],
        },
        language_code="en",
        audio_path="/tmp/audio.wav",
        audio_duration_ms=1000.0,
        named_entity="John Smith",
        ne_wer=ne_wer_perfect,
    )


@pytest.fixture
def eval_result_with_errors() -> EvaluationResult:
    """Evaluation result with WER errors."""
    return EvaluationResult(
        sample_id="test_002",
        ground_truth="hello world test, this is jane doe",
        predicted="hello word test, this is jane do",
        wer=0.33,
        wer_measure={
            "wer": 0.33,
            "substitutions": 1,
            "insertions": 0,
            "deletions": 0,
            "hits": 2,
            "truth": [["hello", "world", "test", "jane", "doe"]],
        },
        language_code="de",
        named_entity="Jane Doe",
        ne_wer=NEWERResult(
            word_wer=0.5,
            word_sub=1,
            ref_words=2,
            char_er=0.25,
            ref_chars=8,
            exact_match=False,
            matched_span="jane do",
        ),
    )


@pytest.fixture
def eval_results_list() -> List[EvaluationResult]:
    """List of evaluation results for statistics testing."""
    return [
        EvaluationResult(
            sample_id="test_001",
            ground_truth="hello world,John",
            predicted="hello world, john",
            wer=0.0,
            wer_measure={
                "wer": 0.0,
                "substitutions": 0,
                "insertions": 0,
                "deletions": 0,
                "hits": 2,
                "truth": [["hello", "world", "john"]],
            },
            language_code="en",
            named_entity="John",
            ne_wer=NEWERResult(
                word_wer=0.0, exact_match=True, ref_words=1, ref_chars=4
            ),
        ),
        EvaluationResult(
            sample_id="test_002",
            ground_truth="another test, Jane",
            predicted="another test, jane",
            wer=0.0,
            wer_measure={
                "wer": 0.0,
                "substitutions": 0,
                "insertions": 0,
                "deletions": 0,
                "hits": 2,
                "truth": [["another", "test", "jane"]],
            },
            language_code="de",
            named_entity="Jane",
            ne_wer=NEWERResult(
                word_wer=0.0, exact_match=True, ref_words=1, ref_chars=4
            ),
        ),
        EvaluationResult(
            sample_id="test_003",
            ground_truth="with errors here, Bob",
            predicted="with error here, Bod",
            wer=0.33,
            wer_measure={
                "wer": 0.5,
                "substitutions": 2,
                "insertions": 0,
                "deletions": 0,
                "hits": 2,
                "truth": [["with", "errors", "here", "Bob"]],
            },
            language_code="en",
            named_entity="Bob",
            ne_wer=NEWERResult(
                word_wer=1.0,
                exact_match=False,
                word_sub=1,
                ref_words=1,
                char_er=0.33,
                ref_chars=3,
            ),
        ),
    ]


@pytest.fixture
def mock_client():
    """Mock SpeechLLM client."""
    client = MagicMock()
    client.transcribe_with_chat_template.return_value = AudioTranscription(
        text="mock transcription output",
        language="en",
    )
    client.get_audio_duration.return_value = 1500.0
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
    audio.write_bytes(b"RIFF" + b"\x00" * 100)
    return audio


@pytest.fixture
def mock_dataset(sample_audio_file):
    """Mock audio dataset."""
    samples = [
        {
            "sample_id": "sample_001",
            "text": "hello world test",
            "named_entity": "John Smith",
            "language_1": "en",
            "full_text_audio_path": str(sample_audio_file),
        },
        {
            "sample_id": "sample_002",
            "text": "another test sentence",
            "named_entity": "Jane Doe",
            "language_1": "de",
            "full_text_audio_path": str(sample_audio_file),
        },
        {
            "sample_id": "sample_003",
            "text": "third sample here",
            "named_entity": "Bob Wilson",
            "language_1": "es",
            "full_text_audio_path": str(sample_audio_file),
        },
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
    """Create sample results JSONL file for get_high_nwer_entities tests."""
    results_file = tmp_path / "results.jsonl"
    results = [
        {
            "sample_id": "001",
            "named_entity": "John",
            "ne_wer": {"char_er": 0.05},
        },
        {
            "sample_id": "002",
            "named_entity": "Jane",
            "ne_wer": {"char_er": 0.15},
        },
        {
            "sample_id": "003",
            "named_entity": "Bob",
            "ne_wer": {"char_er": 0.25},
        },
    ]
    with open(results_file, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    return results_file
