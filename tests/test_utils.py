"""Tests for speech_data_gen.data_gen.utils — JSONL IO and result helpers."""

import re

from speech_data_gen.data_gen.text_sample import TextSample
from speech_data_gen.data_gen.utils import (
    generate_run_id,
    read_jsonl,
    split_results_by_language,
    write_jsonl,
)


def test_write_read_jsonl_dicts_roundtrip(tmp_path):
    rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
    p = tmp_path / "out.jsonl"
    write_jsonl(rows, str(p))
    assert read_jsonl(str(p)) == rows


def test_write_jsonl_creates_parent_dirs(tmp_path):
    p = tmp_path / "nested" / "deep" / "out.jsonl"
    write_jsonl([{"k": "v"}], str(p))
    assert p.exists()


def test_write_jsonl_serializes_pydantic_models(tmp_path):
    sample = TextSample(
        language_1="de",
        language_2="en",
        text="Hallo Berlin",
        named_entity="Berlin",
        entity_category="LOC",
    )
    p = tmp_path / "models.jsonl"
    write_jsonl([sample], str(p))
    assert read_jsonl(str(p)) == [sample.model_dump()]


def test_write_jsonl_preserves_non_ascii(tmp_path):
    p = tmp_path / "u.jsonl"
    write_jsonl([{"text": "Müller café señor"}], str(p))
    # ensure_ascii=False → characters are stored raw, not \uXXXX-escaped.
    assert "Müller café señor" in p.read_text(encoding="utf-8")
    assert read_jsonl(str(p))[0]["text"] == "Müller café señor"


def test_read_jsonl_skips_blank_lines(tmp_path):
    p = tmp_path / "blanks.jsonl"
    p.write_text('{"a": 1}\n\n   \n{"a": 2}\n', encoding="utf-8")
    assert read_jsonl(str(p)) == [{"a": 1}, {"a": 2}]


def test_generate_run_id_format():
    assert re.fullmatch(r"run_\d{8}_\d{6}", generate_run_id())


def test_split_results_by_language_groups_by_language_1():
    results = [
        {"language_1": "de", "x": 1},
        {"language_1": "fr", "x": 2},
        {"language_1": "de", "x": 3},
    ]
    grouped = split_results_by_language(results)
    assert set(grouped) == {"de", "fr"}
    assert [r["x"] for r in grouped["de"]] == [1, 3]
    assert [r["x"] for r in grouped["fr"]] == [2]


def test_split_results_by_language_defaults_to_unknown():
    grouped = split_results_by_language([{"x": 1}])
    assert list(grouped) == ["unknown"]
