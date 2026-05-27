"""
Phoneme / pronunciation generation using phonemizer.
Returns PhonemeData Pydantic models.
"""

import logging
import re
from typing import List

from speech_data_gen.schema.schemas import PhonemeData

from phonemizer.backend import EspeakBackend
from phonemizer import phonemize
from phonemizer.separator import Separator

from speech_data_gen.logger import get_logger
logger = get_logger(__name__, "phoneme_generator.log")

_BACKEND = None
_INITIALIZED = False


def _init():
    global _BACKEND, _INITIALIZED
    if _INITIALIZED:
        return
    try:
        _BACKEND = "espeak" if EspeakBackend.is_available() else "segments"
        logger.debug(EspeakBackend.is_available())
        logger.debug(EspeakBackend.is_supported_language('fr-fr'))
    except Exception:
        _BACKEND = "segments"
    _INITIALIZED = True
    logger.info("Phonemizer backend: %s", _BACKEND)


def generate_phoneme(entity: str, language: str = "en-us") -> PhonemeData:
    """Generate IPA for a single entity. Returns a PhonemeData model."""
    _init()
    entity_clean = entity.strip()
    if not entity_clean:
        return PhonemeData(ipa="", backend="none", language=language, original=entity)

    ipa = ""
    backend_used = _BACKEND or "none"
    if language == 'fr':
        language = "fr-fr"

    try:

        sep = Separator(phone=" ", word=" | ", syllable=".")
        backend = EspeakBackend(language)
        ipa = backend.phonemize(
            [entity_clean],
            separator=sep,
            strip=True,
            njobs=8,
        )[0]
        ipa = re.sub(r"\s+", " ", ipa).strip()
    except Exception as exc:
        logger.warning("Phonemizer failed for '%s': %s", entity_clean, exc)
        backend_used = "failed"

    return PhonemeData(
        ipa=ipa, backend=backend_used, language=language, original=entity_clean
    )


