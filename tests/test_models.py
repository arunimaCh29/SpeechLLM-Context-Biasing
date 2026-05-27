"""Tests for the small data-gen models: LanguagePair and TextSample."""

import pytest
from pydantic import ValidationError

from speech_data_gen.data_gen.language_pair import LanguagePair
from speech_data_gen.data_gen.text_sample import TextSample


def test_language_pair_construction():
    lp = LanguagePair(
        main_lang="de",
        entity_lang="en",
        main_lang_name="German",
        entity_lang_name="English",
    )
    assert lp.main_lang == "de"
    assert lp.entity_lang_name == "English"


def test_language_pair_requires_all_fields():
    with pytest.raises(ValidationError):
        LanguagePair(main_lang="de")


def test_text_sample_construction():
    s = TextSample(
        language_1="fr",
        language_2="en",
        text="Bonjour Paris",
        named_entity="Paris",
        entity_category="LOC",
    )
    assert s.text == "Bonjour Paris"
    assert s.entity_category == "LOC"


def test_text_sample_requires_all_fields():
    with pytest.raises(ValidationError):
        TextSample(language_1="fr", text="x")
