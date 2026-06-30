"""
Entity cleaning & English-language filtering.

"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from lingua import Language, LanguageDetectorBuilder

from speech_data_gen.config.config_loader import Config
from speech_data_gen.logger import get_logger
from speech_data_gen.schema.schemas import CleanedEntity, EntityType

logger = get_logger(__name__, "entity_cleaner.log")

_CANONICAL_TYPES = {e.value for e in EntityType}

_TYPE_ALIASES: Dict[str, str] = {
    "GEE": "GENE",
    "GENES": "GENE",
    "DISEASES": "DISEASE",
    "LOCATION": "LOC",
    "ORGANIZATION": "ORG",
    "ORGANISATION": "ORG",
    "PER": "PERSON",
    "PERSONS": "PERSON",
}


def _build_detector():
    return (
        LanguageDetectorBuilder.from_all_languages()
        .with_preloaded_language_models()
        .with_minimum_relative_distance(0.1)
        .build()
    )


def _clean_text(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r'^[\'"`]+|[\'"`]+$', "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text


def _normalise_type(raw_type: str) -> Optional[str]:
    upper = raw_type.strip().upper()
    if upper in _CANONICAL_TYPES:
        return upper
    return _TYPE_ALIASES.get(upper)


def _is_english(detector, text: str) -> bool:
    if not text:
        return False
    # Short ASCII alphabetic text is likely English
    if len(text) <= 2:
        return text.isascii() and text.isalpha()
    # Use more lenient detection - accept if English is the primary language
    # or if text is ASCII-only (likely English technical terms like gene names)
    detection = detector.detect_language_of(text)
    if detection == Language.ENGLISH:
        return True
    # Also accept ASCII-only text (gene names, technical terms are usually ASCII)
    if text.isascii():
        return True
    return False


def _is_valid_entity(text: str) -> bool:
    return bool(text) and any(c.isalpha() for c in text)


def clean_entities(config: Config) -> List[Dict[str, Any]]:
    """
    Full cleaning pipeline.

    Returns list of CleanedEntity dicts and writes to disk.
    """
    raw_path = Path(config.paths["raw_entities"])
    out_path = Path(config.paths["cleaned_entities"])

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw entity file not found: {raw_path}")

    logger.info("Building lingua language detector …")
    detector = _build_detector()

    seen: set = set()
    cleaned: List[Dict[str, Any]] = []
    stats = {
        "total": 0,
        "bad_type": 0,
        "empty": 0,
        "duplicate": 0,
        "not_english": 0,
        "accepted": 0,
    }

    with open(raw_path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Malformed JSON line %d — skipped", line_no)
                continue

            stats["total"] += 1

            raw_type = record.get("entity_type", "")
            canon_type = _normalise_type(raw_type)
            if canon_type is None:
                stats["bad_type"] += 1
                continue

            entity_text = _clean_text(record.get("entity", ""))
            if not _is_valid_entity(entity_text):
                stats["empty"] += 1
                continue

            dedup_key = entity_text.lower()
            if dedup_key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(dedup_key)

            if not _is_english(detector, entity_text):
                stats["not_english"] += 1
                continue

            stats["accepted"] += 1

            # Validate via Pydantic
            item = CleanedEntity(
                entity=entity_text,
                entity_type=EntityType(canon_type),
                corpus=record.get("corpus", ""),
                original_entity=record.get("entity", ""),
            )
            cleaned.append(item.model_dump())

    # Write output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for item in cleaned:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info(
        "Entity cleaning complete — %s",
        " | ".join(f"{k}: {v}" for k, v in stats.items()),
    )
    return cleaned
