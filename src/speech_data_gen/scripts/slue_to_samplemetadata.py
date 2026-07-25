#!/usr/bin/env python3
"""
Convert SLUE-VoxPopuli (asapp/slue) into SampleMetadata JSONL.

Output
------
  data/split/train/en_en.jsonl                    # SLUE train -> contrastive train split
  data/split/val/en_en.jsonl                      # SLUE validation -> contrastive val split
  data/audio_slue/{train|val}/{id}.wav            # decoded mono PCM_16 WAV @ 24 kHz
  data/audio_slue/{train|val}/ne/{id}_{idx}_ne.wav  # entity span cut from the utterance

Audio paths in the records are relative to the project root, matching the other
split files.

Usage
-----
  poetry run python -m speech_data_gen.scripts.slue_to_samplemetadata
  poetry run python -m speech_data_gen.scripts.slue_to_samplemetadata --splits train
  poetry run python -m speech_data_gen.scripts.slue_to_samplemetadata --max-samples 50
"""

import argparse
import io
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from datasets import Audio, load_dataset
from tqdm import tqdm

from speech_data_gen.logger import get_logger
from speech_data_gen.schema.schemas import EntityType, SampleMetadata
from speech_data_gen.scripts.msner_to_samplemetadata import (
    _normalize_entity,
    _sanitize,
)

logger = get_logger(__name__, "slue_to_samplemetadata.log")

DATASET = "asapp/slue"
CONFIG = "voxpopuli"
# SLUE's NER labels on the blind test split may be absent; default to the labelled splits.
SPLITS = ("train", "validation")
DEFAULT_SPLITS = ("train", "validation")

TEXT_FIELD = "normalized_text"
ANNOTATION_FIELD = "normalized_combined_ner"

# SLUE combined NER categories map 1:1 onto the coarse EntityType values; types
# outside this set (e.g. DISCARD) are skipped.
ENTITY_TYPE_MAP = {
    t.value: t
    for t in (EntityType.PLACE, EntityType.QUANT, EntityType.WHEN,
              EntityType.NORP, EntityType.ORG, EntityType.PERSON, EntityType.LAW)
}

PROJECT_ROOT = Path("/home/vscode/speech-data-gen")
DEFAULT_AUDIO_DIR = PROJECT_ROOT / "data" / "audio_slue"


ALIGN_SR = 16000
CLIP_MARGIN_S = 0.08

TARGET_SR = 24000


SPLIT_DEST = {
    "train": PROJECT_ROOT / "data" / "split" / "train" / "en_en.jsonl",
    "validation": PROJECT_ROOT / "data" / "split" / "val" / "en_en.jsonl",
}
SPLIT_DIRNAME = {"train": "train", "validation": "val"}


def _extract_entities(text: str, ner: Optional[dict]) -> List[Tuple[str, EntityType]]:
    """Decode {type, start, length} char spans into (entity_text, category) pairs."""
    if not ner:
        return []
    out = []
    for label, start, length in zip(ner.get("type") or [], ner.get("start") or [],
                                    ner.get("length") or []):
        if label not in ENTITY_TYPE_MAP:
            continue
        out.append((text[start:start + length], ENTITY_TYPE_MAP[label]))
    return out


def _save_audio(audio: dict, dest: Path, max_duration: Optional[float]) -> bool:
    """Decode an ``Audio(decode=False)`` payload and write mono PCM_16 WAV at TARGET_SR.

    Same contract as the MSNER converter's helper, plus resampling to 24 kHz.
    """
    raw, path = audio.get("bytes"), audio.get("path")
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

    if max_duration is not None and sr and len(data) / sr > max_duration:
        return False
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        data = torchaudio.functional.resample(
            torch.from_numpy(np.ascontiguousarray(data)), sr, TARGET_SR
        ).numpy()

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), data, TARGET_SR, subtype="PCM_16")
        return True
    except Exception as exc:  # noqa: BLE001 - log and skip a bad clip
        logger.warning("Write failed %s: %s", dest.name, exc)
        return False


def _clean_words(text: str) -> List[str]:
    """Reduce tokens to the MMS alignment charset ([a-z']); drop empty tokens."""
    return [w for w in (re.sub(r"[^a-z']", "", t.lower()) for t in text.split()) if w]


def _locate_entity(words: List[str], entity_words: List[str]) -> Optional[Tuple[int, int]]:
    """(start, end) inclusive word span of the entity: exact token subsequence first,
    then a boundary-free substring match on the concatenated tokens (as in
    mel_pause_segmenter, for entities fused into or split across tokens)."""
    if not entity_words:
        return None
    n, m = len(words), len(entity_words)
    for i in range(n - m + 1):
        if words[i:i + m] == entity_words:
            return i, i + m - 1
    joined, char_word = "", []
    for i, w in enumerate(words):
        joined += w
        char_word.extend([i] * len(w))
    needle = "".join(entity_words)
    pos = joined.find(needle)
    if pos < 0:
        return None
    return char_word[pos], char_word[pos + len(needle) - 1]


class EntityClipper:
    """Cuts each named entity's span out of the utterance audio via MMS_FA
    forced alignment (mirrors speechllm's mel_pause_segmenter, minus uroman)."""

    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        bundle = torchaudio.pipelines.MMS_FA
        self.model = bundle.get_model().to(self.device).eval()
        self.tokenizer = bundle.get_tokenizer()
        self.aligner = bundle.get_aligner()
        logger.info("Loaded MMS_FA forced aligner on %s", self.device)

    def cut_entities(
        self,
        wav_path: Path,
        text: str,
        entities: List[str],
        dest_dir: Path,
        stem: str,
    ) -> List[Optional[Path]]:
        """One alignment pass over the clip, then one cut per entity.

        Returns a destination path per entity, None where it could not be
        located in the transcript or the alignment failed.
        """
        out: List[Optional[Path]] = [None] * len(entities)
        words = _clean_words(text)
        if not words:
            return out
        try:
            data, sr = sf.read(str(wav_path), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            wave = torch.from_numpy(np.ascontiguousarray(data)).unsqueeze(0)
            wave16 = (
                torchaudio.functional.resample(wave, sr, ALIGN_SR)
                if sr != ALIGN_SR else wave
            )
            with torch.inference_mode():
                emission, _ = self.model(wave16.to(self.device))
                spans = self.aligner(emission[0], self.tokenizer(words))
        except Exception as exc:  # noqa: BLE001 - skip the clip, keep converting
            logger.warning("Alignment failed for %s: %s", wav_path.name, exc)
            return out

        ratio = wave16.size(1) / emission.size(1) / ALIGN_SR  # frames -> seconds
        total_s = len(data) / sr
        dest_dir.mkdir(parents=True, exist_ok=True)
        for i, entity in enumerate(entities):
            span = _locate_entity(words, _clean_words(entity))
            if span is None:
                logger.warning("Entity '%s' not in transcript of %s", entity, wav_path.name)
                continue
            start = max(0.0, spans[span[0]][0].start * ratio - CLIP_MARGIN_S)
            end = min(total_s, spans[span[1]][-1].end * ratio + CLIP_MARGIN_S)
            dest = dest_dir / f"{stem}_{i:03d}_ne.wav"
            # Cut from the source-rate samples, so the clip keeps the file's rate
            # (24 kHz after _save_audio) rather than the 16 kHz alignment copy.
            sf.write(str(dest), data[int(start * sr):int(end * sr)], sr, subtype="PCM_16")
            out[i] = dest
        return out


def process_split(
    split: str,
    audio_dir: Path,
    max_samples: Optional[int],
    max_duration: Optional[float],
    keep_duplicates: bool,
    clipper: Optional[EntityClipper],
) -> List[SampleMetadata]:
    """Build SampleMetadata records for one SLUE-VoxPopuli split."""
    logger.info("=== %s: loading %s/%s[%s] ===", split, DATASET, CONFIG, split)
    ds = load_dataset(DATASET, CONFIG, split=split)
    # Keep audio as raw bytes; decode with soundfile (see msner_to_samplemetadata).
    ds = ds.cast_column("audio", Audio(decode=False))
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    records: List[SampleMetadata] = []
    seen_entities: set = set()
    no_entity = 0
    duplicates = 0
    align_failed = 0

    for row in tqdm(ds, desc=f"[{split}] rows", unit=" rows", mininterval=1.0):
        text = (row.get(TEXT_FIELD) or "").strip()
        if not text:
            continue

        mapped = _extract_entities(text, row.get(ANNOTATION_FIELD))
        if not mapped:
            no_entity += 1
            continue

        new_entities: List[Tuple[str, EntityType]] = []
        clip_seen: set = set()
        for entity_text, entity_type in mapped:
            norm = _normalize_entity(entity_text)
            if not norm:
                continue
            if norm in clip_seen or (not keep_duplicates and norm in seen_entities):
                duplicates += 1
                continue
            clip_seen.add(norm)
            new_entities.append((norm, entity_type))
        if not new_entities:
            continue

        safe_id = _sanitize(row["id"])
        wav_path = audio_dir / SPLIT_DIRNAME[split] / f"{safe_id}.wav"
        if not wav_path.exists():
            if not _save_audio(row["audio"], wav_path, max_duration):
                continue
        audio_path_str = str(wav_path.resolve().relative_to(PROJECT_ROOT))

        ne_clips: List[Optional[Path]] = [None] * len(new_entities)
        if clipper is not None:
            ne_clips = clipper.cut_entities(
                wav_path, text, [e for e, _ in new_entities],
                audio_dir / SPLIT_DIRNAME[split] / "ne", safe_id,
            )

        for idx, (entity_text, entity_type) in enumerate(new_entities):
            if clipper is not None and ne_clips[idx] is None:
                # Not added to seen_entities, so a later clip can retry it.
                align_failed += 1
                continue
            ne_audio_path = (
                str(ne_clips[idx].resolve().relative_to(PROJECT_ROOT))
                if ne_clips[idx] is not None else ""
            )
            seen_entities.add(entity_text)
            records.append(
                SampleMetadata(
                    sample_id=f"en_{safe_id}_{idx:03d}",
                    text=text,
                    named_entity=entity_text,
                    entity_category=entity_type,
                    language_1="en",
                    language_2="en",
                    full_text_audio_path=audio_path_str,
                    named_entity_audio_path=ne_audio_path,
                    source_file=f"slue_voxpopuli_{split}.jsonl",
                )
            )

    logger.info(
        "[%s] %d records / %d unique entities from %d clips "
        "(%d duplicate, %d no-entity, %d entity-alignment failed)",
        split, len(records), len(seen_entities),
        len({r.full_text_audio_path for r in records}), duplicates, no_entity, align_failed,
    )
    return records


def _write_jsonl(records: List[SampleMetadata], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")


def main(
    splits: Tuple[str, ...],
    audio_dir: Path,
    max_samples: Optional[int],
    max_duration: Optional[float],
    keep_duplicates: bool,
    entity_audio: bool,
    device: str,
) -> None:
    clipper = EntityClipper(device) if entity_audio else None
    total = 0
    category_counts: dict = {}

    for split in splits:
        try:
            records = process_split(split, audio_dir, max_samples, max_duration,
                                    keep_duplicates, clipper)
        except Exception as exc:  # noqa: BLE001 - one bad split shouldn't abort the rest
            logger.error("[%s] Failed: %s", split, exc)
            continue

        dest = SPLIT_DEST[split]
        _write_jsonl(records, dest)
        logger.info("[%s] wrote %d records to %s", split, len(records), dest)
        total += len(records)
        for rec in records:
            category_counts[rec.entity_category.value] = (
                category_counts.get(rec.entity_category.value, 0) + 1
            )

    if not total:
        logger.warning("No records produced; nothing written.")
        return

    logger.info(
        "Wrote %d records total (per-category: %s)",
        total, ", ".join(f"{k}={v}" for k, v in sorted(category_counts.items())),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert SLUE-VoxPopuli splits to SampleMetadata JSONL."
    )
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS),
                        choices=list(SPLITS),
                        help=f"SLUE splits to process (default: {' '.join(DEFAULT_SPLITS)})")
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR,
                        help=f"Directory for decoded WAVs (default: {DEFAULT_AUDIO_DIR})")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit rows per split (for quick testing).")
    parser.add_argument("--max-duration", type=float, default=82,
                        help="Skip clips longer than this many seconds (default: no limit).")
    parser.add_argument("--keep-duplicates", action="store_true",
                        help="Emit every (utterance, entity) pair instead of one record "
                             "per unique entity (more contrastive positives).")
    parser.add_argument("--no-entity-audio", action="store_true",
                        help="Skip forced-alignment entity clipping "
                             "(leaves named_entity_audio_path empty).")
    parser.add_argument("--device", default="cuda",
                        help="Device for the MMS_FA aligner (default: cuda).")
    args = parser.parse_args()

    try:
        main(
            splits=tuple(args.splits),
            audio_dir=args.audio_dir,
            max_samples=args.max_samples,
            max_duration=args.max_duration,
            keep_duplicates=args.keep_duplicates,
            entity_audio=not args.no_entity_audio,
            device=args.device,
        )
    except KeyboardInterrupt:
        logger.info("Interrupted.")
        sys.exit(0)
