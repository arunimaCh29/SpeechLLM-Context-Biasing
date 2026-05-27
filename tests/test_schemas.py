"""Tests for speech_data_gen.schema.schemas — pydantic validation & defaults."""

import pytest
from pydantic import ValidationError

from speech_data_gen.schema.schemas import (
    CleanedEntity,
    EntityAnalysis,
    EntityType,
    GeneratedSentence,
    GrammarAnalysis,
    JudgeEvaluation,
    PersonaInfo,
    PhonemeData,
    RefinedSentence,
    SampleMetadata,
    SentenceAnalysis,
    TargetLanguage,
)


def test_entity_type_values():
    assert EntityType.GENE.value == "GENE"
    assert {e.value for e in EntityType} == {"GENE", "DISEASE", "LOC", "ORG", "PERSON"}


def test_target_language_values():
    assert {t.value for t in TargetLanguage} == {"de", "it", "fr", "es"}


def test_cleaned_entity_defaults_and_coercion():
    e = CleanedEntity(entity="BRCA1", entity_type="GENE")
    assert e.entity_type is EntityType.GENE
    assert e.corpus == ""
    assert e.original_entity == ""


def test_cleaned_entity_invalid_type_raises():
    with pytest.raises(ValidationError):
        CleanedEntity(entity="x", entity_type="NOT_A_TYPE")


def test_generated_sentence_requires_all_fields():
    with pytest.raises(ValidationError):
        GeneratedSentence(sentence="hi")


def test_sentence_analysis_accepts_valid_scores():
    s = SentenceAnalysis(
        fluency_score=10, naturalness_score=1, complexity_score=5, word_count=12
    )
    assert s.fluency_score == 10


@pytest.mark.parametrize("bad", [0, 11])
def test_sentence_analysis_rejects_out_of_range_scores(bad):
    with pytest.raises(ValidationError):
        SentenceAnalysis(
            fluency_score=bad, naturalness_score=5, complexity_score=5, word_count=12
        )


def _judge_kwargs(**overrides):
    kwargs = dict(
        chain_of_thought="reasoning",
        grammar_analysis=GrammarAnalysis(is_correct=True),
        entity_analysis=EntityAnalysis(
            entity_is_english=True,
            entity_present_in_text=True,
            entity_preserved_exactly=True,
            entity_context_appropriate=True,
        ),
        sentence_analysis=SentenceAnalysis(
            fluency_score=8, naturalness_score=8, complexity_score=6, word_count=20
        ),
        relevance_score=9,
        relevance_notes="good",
        improvement_suggestions="none",
        overall_score=9,
    )
    kwargs.update(overrides)
    return kwargs


def test_judge_evaluation_valid_and_list_defaults():
    j = JudgeEvaluation(**_judge_kwargs())
    assert j.overall_score == 9
    assert j.grammar_analysis.errors_found == []  # default_factory list


def test_judge_evaluation_rejects_out_of_range_overall_score():
    with pytest.raises(ValidationError):
        JudgeEvaluation(**_judge_kwargs(overall_score=99))


def test_refined_sentence_defaults():
    r = RefinedSentence(
        original_sentence="a", refined_sentence="b", refinement_reasoning="why"
    )
    assert r.changes_made == []


def test_phoneme_data_defaults():
    p = PhonemeData()
    assert p.ipa == ""
    assert p.backend == "espeak"
    assert p.language == "en-us"


def test_sample_metadata_defaults_and_nested_factories():
    m = SampleMetadata(
        sample_id="de_en_LOC_0001",
        text="Hallo Berlin",
        named_entity="berlin",
        entity_category="LOC",
        language_1="de",
    )
    assert m.language_2 == "en"
    assert isinstance(m.phoneme, PhonemeData)
    assert isinstance(m.persona, PersonaInfo)
    assert m.intermediate.total_attempts == 0
    assert m.judge_evaluation is None


def test_sample_metadata_json_roundtrip():
    m = SampleMetadata(
        sample_id="s1",
        text="t",
        named_entity="e",
        entity_category="ORG",
        language_1="fr",
    )
    restored = SampleMetadata.model_validate_json(m.model_dump_json())
    assert restored == m
