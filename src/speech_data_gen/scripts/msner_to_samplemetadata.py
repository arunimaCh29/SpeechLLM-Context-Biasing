#!/usr/bin/env python3
"""
Convert the MSNER splits into SampleMetadata JSONL for the evaluation pipeline.

MSNER (https://huggingface.co/datasets/qmeeus/MSNER) pairs VoxPopuli parliamentary
audio with gold, token-level NER annotations. The dataset has one split per language
(the split name *is* the language code, e.g. "de") and no train/test division; we load
each language split in full.

Mapping notes
-------------
``SampleMetadata`` describes a *single* entity, whereas an MSNER sentence may contain
several. We therefore explode each sentence into one record per entity occurrence,
sharing the same audio clip and transcript. The gold ``raw_entities`` field (OntoNotes
tagset, BIO-encoded, aligned to a punctuation-aware tokenisation of ``sentence`` -- word
runs and single punctuation marks) is decoded into spans and each span's fine type is
mapped to the paper's coarse category:

    date, time                                  -> WHEN
    cardinal number, ordinal number, quantity,
        money, percent                          -> QUANT
    geopolitical area, location                 -> PLACE
    group                                       -> NORP
    organization                                -> ORG
    law                                         -> LAW
    person                                      -> PERSON

Fine types the paper leaves uncategorised (facility, event, work of art, product,
language) are skipped, and a sentence left with no mappable
entity produces no records (and its audio is not written). Every field that cannot be
derived from MSNER (persona, phoneme, judge/generation/refinement outputs, entity-only
audio) is left at its schema default / ``None``.

Output
------
  {output_dir}/{lang}_en_dataset_msner.jsonl   # one SampleMetadata per line, per language
  {output_dir}/msner_dataset.jsonl             # combined across languages
  {output_dir}/audio/{lang}/{audio_id}.wav     # decoded 24 kHz mono PCM_16 WAV

Usage
-----
  poetry run python -m speech_data_gen.scripts.msner_to_samplemetadata
  poetry run python -m speech_data_gen.scripts.msner_to_samplemetadata --languages de es
  poetry run python -m speech_data_gen.scripts.msner_to_samplemetadata --max-samples 50
"""

import argparse
import io
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import librosa
import soundfile as sf
from datasets import Audio, load_dataset
from tqdm import tqdm

from speech_data_gen.logger import get_logger
from speech_data_gen.schema.schemas import EntityType, SampleMetadata

logger = get_logger(__name__, "msner_to_samplemetadata.log")

DATASET = "qmeeus/MSNER"
# MSNER exposes one split per language; the split name is the language code.
LANGUAGES = ("de", "es", "fr","it")

# Gold OntoNotes annotation column (BIO, token-aligned with sentence.split()).
ANNOTATION_FIELD = "raw_entities"

# Output WAV sample rate (MSNER/VoxPopuli source audio is 16 kHz).
TARGET_SR = 24000

# MSNER fine raw_entities label (BIO prefix stripped) -> the paper's coarse category.
# Fine types the paper leaves uncategorised ("-": facility, event, work of art,
# product, language) have no coarse label and are skipped.
ENTITY_TYPE_MAP = {
    "date": EntityType.WHEN,
    "time": EntityType.WHEN,
    "cardinal number": EntityType.QUANT,
    "ordinal number": EntityType.QUANT,
    "quantity": EntityType.QUANT,
    "money": EntityType.QUANT,
    "percent": EntityType.QUANT,
    "geopolitical area": EntityType.PLACE,
    "location": EntityType.PLACE,
    "group": EntityType.NORP,
    "organization": EntityType.ORG,
    "law": EntityType.LAW,
    "person": EntityType.PERSON,
}

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "msner"


def _sanitize(audio_id: str) -> str:
    """Make an audio_id safe to use as a filename / sample_id fragment."""
    return re.sub(r"[^0-9A-Za-z._-]", "_", audio_id)


# Strip a leading and/or trailing run of non-word characters (quotes, commas, ...).
# ``\w`` is Unicode-aware for str patterns, so accented letters are preserved.
_EDGE_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")

# Token boundaries used by MSNER's NER tags: word runs and single punctuation marks
# (a plain whitespace split under-counts because punctuation is tokenised separately).
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _normalize_entity(text: str) -> str:
    """Normalise an entity surface form for storage and deduplication.

    Lowercases, collapses internal whitespace, and trims surrounding punctuation.
    Returns "" if nothing meaningful remains.
    """
    text = re.sub(r"\s+", " ", text.strip().lower())
    return _EDGE_PUNCT.sub("", text)


def _extract_entities(tokens: List[str], tags: List[str]) -> List[Tuple[str, str]]:
    """Decode BIO tags into (entity_text, label) spans.

    ``label`` is the raw MSNER type with the B-/I- prefix stripped (e.g. "person").
    """
    spans: List[Tuple[str, str]] = []
    cur_tokens: List[str] = []
    cur_label: Optional[str] = None

    def _flush() -> None:
        nonlocal cur_tokens, cur_label
        if cur_label is not None and cur_tokens:
            spans.append((" ".join(cur_tokens), cur_label))
        cur_tokens = []
        cur_label = None

    for tok, tag in zip(tokens, tags):
        if tag == "O":
            _flush()
            continue
        prefix, _, label = tag.partition("-")
        if prefix == "B":
            _flush()
            cur_tokens = [tok]
            cur_label = label
        elif prefix == "I" and cur_label == label:
            cur_tokens.append(tok)
        else:
            # I- tag without a matching open span: treat as a fresh span start.
            _flush()
            cur_tokens = [tok]
            cur_label = label

    _flush()
    return spans


def _save_audio(audio: dict, dest: Path, max_duration: Optional[float]) -> bool:
    """Decode an (undecoded) audio field and write it as 24 kHz mono PCM_16 WAV.

    ``audio`` is the raw ``Audio(decode=False)`` payload ({"bytes", "path"}); we decode
    with soundfile to avoid the datasets/torchcodec audio backend. Returns success.
    """
    raw = audio.get("bytes")
    path = audio.get("path")
    try:
        if raw:
            data, sr = sf.read(io.BytesIO(raw), dtype="float32")
        elif path and Path(path).exists():
            data, sr = sf.read(path, dtype="float32")
        else:
            return False
    except Exception as exc:  # noqa: BLE001 - log and skip a bad clip
        logger.warning("Decode failed %s: %s", dest.name, exc)
        return False

    duration = len(data) / sr if sr else 0.0
    if max_duration is not None and duration > max_duration:
        logger.debug("Skipping %s: %.1fs > max %.1fs", dest.name, duration, max_duration)
        return False

    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        data = librosa.resample(data, orig_sr=sr, target_sr=TARGET_SR)

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), data, TARGET_SR, subtype="PCM_16")
        return True
    except Exception as exc:  # noqa: BLE001 - log and skip a bad clip
        logger.warning("Write failed %s: %s", dest.name, exc)
        return False


def process_language(
    lang: str,
    audio_dir: Path,
    max_samples: Optional[int],
    max_duration: Optional[float],
) -> List[SampleMetadata]:
    """Build SampleMetadata records for one MSNER language split."""
    logger.info("=== %s: loading %s[%s] ===", lang.upper(), DATASET, lang)
    ds = load_dataset(DATASET, split=lang)
    # Keep audio as raw bytes; we decode with soundfile to avoid the datasets
    # torchcodec backend (incompatible with the installed torch build).
    ds = ds.cast_column("audio", Audio(decode=False))
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    # ClassLabel decoder for the annotation column (int id -> "B-person" etc.).
    tag_feature = ds.features[ANNOTATION_FIELD].feature

    records: List[SampleMetadata] = []
    seen_entities: set = set()  # normalised entities already emitted for this language
    mismatched = 0
    no_entity = 0
    duplicates = 0

    for row in tqdm(ds, desc=f"[{lang}] rows", unit=" rows", mininterval=1.0):
        sentence = (row.get("sentence") or "").strip()
        if not sentence:
            continue

        tags = [tag_feature.int2str(t) for t in row[ANNOTATION_FIELD]]
        tokens = _TOKEN_RE.findall(sentence)
        if len(tokens) != len(tags):
            mismatched += 1
            logger.debug(
                "[%s] token/tag mismatch (%d vs %d) for %s",
                lang,
                len(tokens),
                len(tags),
                row.get("audio_id"),
            )
            continue

        spans = _extract_entities(tokens, tags)
        mapped = [
            (text, ENTITY_TYPE_MAP[label])
            for text, label in spans
            if label in ENTITY_TYPE_MAP
        ]
        if not mapped:
            no_entity += 1
            continue

        # Normalise, then keep only entities not already emitted (across clips or
        # repeated within this one). Commit to ``seen_entities`` only after the audio
        # is written, so a failed clip doesn't permanently suppress an entity.
        new_entities: List[Tuple[str, EntityType]] = []
        clip_seen: set = set()
        for text, entity_type in mapped:
            norm = _normalize_entity(text)
            if not norm:
                continue
            if norm in seen_entities or norm in clip_seen:
                duplicates += 1
                continue
            clip_seen.add(norm)
            new_entities.append((norm, entity_type))
        if not new_entities:
            continue

        audio_id = row["audio_id"]
        wav_path = audio_dir / lang / f"{_sanitize(audio_id)}.wav"
        if not wav_path.exists():
            if not _save_audio(row["audio"], wav_path, max_duration):
                continue
        audio_path_str = str(wav_path.resolve())

        for idx, (entity_text, entity_type) in enumerate(new_entities):
            seen_entities.add(entity_text)
            records.append(
                SampleMetadata(
                    sample_id=f"{lang}_{_sanitize(audio_id)}_{idx:03d}",
                    text=sentence,
                    named_entity=entity_text,
                    entity_category=entity_type,
                    language_1=lang,
                    # MSNER entities are in the spoken language, not English.
                    language_2=lang,
                    full_text_audio_path=audio_path_str,
                    named_entity_audio_path="",
                    source_file=f"MSNER_{lang}.jsonl",
                )
            )

    logger.info(
        "[%s] %d records / %d unique entities from %d clips "
        "(%d duplicate, %d no-mappable-entity, %d token/tag mismatch)",
        lang,
        len(records),
        len(seen_entities),
        len({r.full_text_audio_path for r in records}),
        duplicates,
        no_entity,
        mismatched,
    )
    return records


def _write_jsonl(records: List[SampleMetadata], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")


def main(
    languages: Tuple[str, ...],
    output_dir: Path,
    max_samples: Optional[int],
    max_duration: Optional[float],
) -> None:
    audio_dir = output_dir / "audio"
    combined: List[SampleMetadata] = []
    category_counts: dict = {}

    for lang in languages:
        try:
            records = process_language(lang, audio_dir, max_samples, max_duration)
        except Exception as exc:  # noqa: BLE001 - one bad language shouldn't abort the rest
            logger.error("[%s] Failed: %s", lang, exc)
            continue

        _write_jsonl(records, output_dir / f"{lang}_en_dataset_msner.jsonl")
        combined.extend(records)
        for rec in records:
            category_counts[rec.entity_category.value] = (
                category_counts.get(rec.entity_category.value, 0) + 1
            )

    if not combined:
        logger.warning("No records produced; nothing written.")
        return

    _write_jsonl(combined, output_dir / "msner_dataset.jsonl")
    logger.info(
        "Wrote %d records to %s (per-category: %s)",
        len(combined),
        output_dir / "msner_dataset.jsonl",
        ", ".join(f"{k}={v}" for k, v in sorted(category_counts.items())),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert MSNER language splits to SampleMetadata JSONL."
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=list(LANGUAGES),
        choices=list(LANGUAGES),
        help=f"MSNER languages to process (default: {' '.join(LANGUAGES)})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for JSONL + audio (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit rows per language (for quick testing).",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="Skip clips longer than this many seconds (default: no limit).",
    )
    args = parser.parse_args()

    try:
        main(
            languages=tuple(args.languages),
            output_dir=args.output_dir,
            max_samples=args.max_samples,
            max_duration=args.max_duration,
        )
    except KeyboardInterrupt:
        logger.info("Interrupted.")
        sys.exit(0)
