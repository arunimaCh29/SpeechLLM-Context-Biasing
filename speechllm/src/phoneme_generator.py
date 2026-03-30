"""
Phoneme / pronunciation generation using phonemizer.
Returns PhonemeData Pydantic models.
"""

import logging
import re
from typing import List

from speechllm.src.schemas import PhonemeData

from phonemizer.backend import EspeakBackend
from phonemizer import phonemize
from phonemizer.separator import Separator

from speechllm.logger import get_logger
logger = get_logger(__name__, "phoneme_generator.log")

_BACKEND = None
_INITIALIZED = False


def _init():
    global _BACKEND, _INITIALIZED
    if _INITIALIZED:
        return
    try:
        _BACKEND = "espeak" if EspeakBackend.is_available() else "segments"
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

    try:

        sep = Separator(phone=" ", word=" | ", syllable=".")
        ipa = phonemize(
            entity_clean,
            language=language,
            backend="espeak",
            separator=sep,
            strip=True,
            preserve_punctuation=False,
        )
        ipa = re.sub(r"\s+", " ", ipa).strip()
    except Exception as exc:
        logger.warning("Phonemizer failed for '%s': %s", entity_clean, exc)
        backend_used = "failed"

    return PhonemeData(
        ipa=ipa, backend=backend_used, language=language, original=entity_clean
    )


def generate_phonemes_batch(entities: List[str], language: str = "en-us") -> List[PhonemeData]:
    """Batch phoneme generation."""
    _init()
    try:

        sep = Separator(phone=" ", word=" | ", syllable=".")
        cleaned = [e.strip() for e in entities]
        ipa_list = phonemize(
            cleaned, language=language, backend="espeak",
            separator=sep, strip=True, preserve_punctuation=False,
        )
        return [
            PhonemeData(
                ipa=re.sub(r"\s+", " ", ip).strip(),
                backend=_BACKEND or "espeak",
                language=language,
                original=orig.strip(),
            )
            for orig, ip in zip(entities, ipa_list)
        ]
    except Exception:
        return [generate_phoneme(e, language) for e in entities]