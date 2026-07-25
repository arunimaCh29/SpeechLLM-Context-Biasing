"""
Phoneme / pronunciation generation using phonemizer.
Returns PhonemeData Pydantic models.
"""

import re
from typing import List

from phonemizer.backend import EspeakBackend
from phonemizer.separator import Separator

from speech_data_gen.logger import get_logger
from speech_data_gen.schema.schemas import PhonemeData

logger = get_logger(__name__, "phoneme_generator.log")

_BACKEND = None
_INITIALIZED = False

# Shared across single and batch generation so their IPA is byte-identical.
_SEPARATOR = Separator(phone=" ", word=" | ", syllable=".")


def _init():
    global _BACKEND, _INITIALIZED
    if _INITIALIZED:
        return
    try:
        _BACKEND = "espeak" if EspeakBackend.is_available() else "segments"
        logger.debug(EspeakBackend.is_available())
        logger.debug(EspeakBackend.is_supported_language("fr-fr"))
    except Exception:
        _BACKEND = "segments"
    _INITIALIZED = True
    logger.info("Phonemizer backend: %s", _BACKEND)


def _clean_ipa(ipa: str) -> str:
    return re.sub(r"\s+", " ", ipa).strip()


def generate_phonemes(
    entities: List[str], language: str = "en-us", njobs: int = 8
) -> List[PhonemeData]:
    """Generate IPA for many entities in one espeak call. Returns PhonemeData list.
    """
    _init()
    if language == "fr":
        language = "fr-fr"

    cleaned = [e.strip() for e in entities]
    non_blank = [e for e in cleaned if e]

    ipa_by_entity = {}
    backend_used = _BACKEND or "none"
    if non_blank:
        try:
            out = EspeakBackend(language).phonemize(
                non_blank, separator=_SEPARATOR, strip=True, njobs=njobs
            )
            ipa_by_entity = {e: _clean_ipa(ipa) for e, ipa in zip(non_blank, out)}
        except Exception as exc:
            logger.warning("Phonemizer failed for batch (%d entities): %s", len(non_blank), exc)
            backend_used = "failed"

    results = []
    for original, entity_clean in zip(entities, cleaned):
        if not entity_clean:
            results.append(
                PhonemeData(ipa="", backend="none", language=language, original=original)
            )
        else:
            results.append(
                PhonemeData(
                    ipa=ipa_by_entity.get(entity_clean, ""),
                    backend=backend_used,
                    language=language,
                    original=entity_clean,
                )
            )
    return results


def generate_phoneme(entity: str, language: str = "en-us") -> PhonemeData:
    """Generate IPA for a single entity. Returns a PhonemeData model."""
    return generate_phonemes([entity], language)[0]
