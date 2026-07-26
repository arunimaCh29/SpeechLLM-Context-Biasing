#!/usr/bin/env python3
"""
Download distinct speaker audio samples per language from VoxPopuli.

Strategy (two-pass per language):
  Pass 1 — stream metadata columns only to discover unique speaker IDs.
  Pass 2 — stream with audio, match only selected audio_ids, save as WAV.

Output:
  voice_clone_samples/{lang}/voxpopuli_{lang}_{gender}_{idx:02d}.wav
  ref_text.yaml

Usage:
  python src/speech_data_gen/scripts/download_voxpopuli_samples.py
  python src/speech_data_gen/scripts/download_voxpopuli_samples.py --target 10
  python src/speech_data_gen/scripts/download_voxpopuli_samples.py --workers 4
"""

import argparse
import io
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import soundfile as sf
import yaml
from datasets import Audio, load_dataset
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

LANGUAGES = ("de", "es", "it", "fr")
TARGET_PER_GENDER = 50
CANDIDATE_BUFFER = 50  # extra candidates collected to absorb duration-check failures
GENDERS = ("male", "female")
MIN_DURATION_SEC = 6.0
MAX_DURATION_SEC = 29.0

PROJECT_ROOT = Path(__file__).resolve().parents[3]
VOICE_SAMPLES_DIR = PROJECT_ROOT / "voice_clone_samples"
REF_TEXT_PATH = PROJECT_ROOT / "ref_text.yaml"

METADATA_COLS = (
    "audio_id",
    "speaker_id",
    "gender",
    "normalized_text",
    "is_gold_transcript",
)


# ---------------------------------------------------------------------------
# Audio utilities
# ---------------------------------------------------------------------------


def _decode_and_save(audio_field: dict, dest: Path) -> bool:
    """Decode audio and save as WAV in one pass. Returns True on success."""
    raw = audio_field.get("bytes")
    path = audio_field.get("path")
    try:
        if raw:
            data, sr = sf.read(io.BytesIO(raw), dtype="float32")
        elif path:
            p = Path(path)
            if not p.exists():
                return False
            data, sr = sf.read(p, dtype="float32")
        else:
            return False
    except Exception:
        return False

    duration_sec = data.shape[0] / sr
    if duration_sec < MIN_DURATION_SEC or duration_sec > MAX_DURATION_SEC:
        return False

    if data.ndim > 1:
        data = data.mean(axis=1)

    try:
        sf.write(str(dest), data, sr, subtype="PCM_16")
        return True
    except Exception as exc:
        logger.warning("Write failed %s: %s", dest.name, exc)
        return False


def _collect_speaker_metadata(lang: str, target: int) -> dict[str, dict]:
    """
    Single-pass metadata collection with gold-transcript priority.
    Returns {audio_id: {speaker_id, gender, text}}.
    """
    # Track speakers per gender; gold speakers get priority
    gold_speakers: dict[str, dict[str, dict]] = {"male": {}, "female": {}}
    fallback_speakers: dict[str, dict[str, dict]] = {"male": {}, "female": {}}

    ds = load_dataset(
        "facebook/voxpopuli",
        lang,
        split="train",
        streaming=True,
        trust_remote_code=True,
    ).select_columns(list(METADATA_COLS))

    total_full = {g: False for g in GENDERS}

    with tqdm(ds, desc=f"[{lang}] metadata", unit=" rows", mininterval=1.0) as pbar:
        for sample in pbar:
            gender = sample.get("gender", "")
            if gender not in GENDERS or total_full.get(gender):
                if all(total_full.values()):
                    break
                continue

            sid = sample.get("speaker_id", "")
            if not sid:
                continue

            text = (sample.get("normalized_text") or "").strip()
            if not text:
                continue

            is_gold = sample.get("is_gold_transcript", False)
            bucket = gold_speakers if is_gold else fallback_speakers

            if sid in gold_speakers[gender] or sid in fallback_speakers[gender]:
                continue

            bucket[gender][sid] = {
                "audio_id": sample["audio_id"],
                "text": text,
                "gender": gender,
            }

            # Check if this gender is fully satisfied
            combined = len(gold_speakers[gender]) + len(fallback_speakers[gender])
            if combined >= target:
                total_full[gender] = True

            if all(total_full.values()):
                break

            pbar.set_postfix(
                m=len(gold_speakers["male"]) + len(fallback_speakers["male"]),
                f=len(gold_speakers["female"]) + len(fallback_speakers["female"]),
            )

    # Merge: gold first, then fallback up to target
    result: dict[str, dict] = {}
    for gender in GENDERS:
        count = 0
        for sid, info in gold_speakers[gender].items():
            if count >= target:
                break
            result[info["audio_id"]] = {"speaker_id": sid, **info}
            count += 1
        for sid, info in fallback_speakers[gender].items():
            if count >= target:
                break
            result[info["audio_id"]] = {"speaker_id": sid, **info}
            count += 1

        if count < target:
            logger.warning(
                "[%s] %s: only found %d/%d speakers", lang, gender, count, target
            )

    return result


def _download_audio(lang: str, target_ids: set[str]) -> dict[str, dict]:
    """Stream with audio; collect raw audio fields for target IDs."""
    if not target_ids:
        return {}

    ds = load_dataset(
        "facebook/voxpopuli",
        lang,
        split="train",
        streaming=True,
        trust_remote_code=True,
    ).cast_column("audio", Audio(decode=False))

    found: dict[str, dict] = {}
    remaining = len(target_ids)

    with tqdm(ds, desc=f"[{lang}] audio", unit=" rows", mininterval=1.0) as pbar:
        for sample in pbar:
            aid = sample.get("audio_id", "")
            if aid in target_ids and aid not in found:
                found[aid] = sample["audio"]
                remaining -= 1
                pbar.set_postfix(found=len(found), left=remaining)
                if remaining <= 0:
                    break

    if remaining > 0:
        logger.warning("[%s] %d audio_ids not found in stream", lang, remaining)

    return found


# ---------------------------------------------------------------------------
# Per-language orchestration
# ---------------------------------------------------------------------------


def process_language(lang: str, target: int) -> list[dict]:
    """Returns list of {id, text} dicts for ref_text.yaml."""
    lang_dir = VOICE_SAMPLES_DIR / lang
    lang_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: collect target + buffer candidates per gender so duration failures
    # don't leave us short of the target.
    logger.info("=== %s: Pass 1 — collect speaker metadata ===", lang.upper())
    speaker_meta = _collect_speaker_metadata(lang, target + CANDIDATE_BUFFER)
    logger.info("[%s] Found %d candidate speakers", lang, len(speaker_meta))

    if not speaker_meta:
        return []

    # Sort per gender by speaker_id for deterministic, resumable ordering.
    by_gender: dict[str, list[tuple[str, dict]]] = {"male": [], "female": []}
    for aid, meta in speaker_meta.items():
        by_gender[meta["gender"]].append((aid, meta))
    for g in GENDERS:
        by_gender[g].sort(key=lambda x: x[1]["speaker_id"])

    # Pass 2: download audio for every candidate; we'll discard short ones later.
    all_aids = {aid for candidates in by_gender.values() for aid, _ in candidates}
    logger.info(
        "=== %s: Pass 2 — download %d audio candidates ===", lang.upper(), len(all_aids)
    )
    audio_fields = _download_audio(lang, all_aids)

    entries: list[dict] = []
    saved = {"male": 0, "female": 0}

    for gender in GENDERS:
        for aid, meta in by_gender[gender]:
            if saved[gender] >= target:
                break

            filename = f"voxpopuli_{lang}_{gender}_{saved[gender] + 1:02d}.wav"
            dest = lang_dir / filename

            if dest.exists():
                entries.append({"id": filename, "text": meta["text"]})
                saved[gender] += 1
                continue

            audio_field = audio_fields.get(aid)
            if audio_field and _decode_and_save(audio_field, dest):
                entries.append({"id": filename, "text": meta["text"]})
                saved[gender] += 1
            else:
                logger.debug("[%s] Discarded %s — too short or unavailable", lang, aid)

    for gender in GENDERS:
        if saved[gender] < target:
            logger.warning(
                "[%s] %s: only saved %d/%d (increase CANDIDATE_BUFFER?)",
                lang,
                gender,
                saved[gender],
                target,
            )

    logger.info("[%s] Saved %d male + %d female", lang, saved["male"], saved["female"])
    return entries


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(target: int = TARGET_PER_GENDER, workers: int = 1) -> None:
    all_entries: list[dict] = []

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_language, lang, target): lang
                for lang in LANGUAGES
            }
            for future in as_completed(futures):
                lang = futures[future]
                try:
                    entries = future.result()
                    all_entries.extend(entries)
                except Exception as exc:
                    logger.error("[%s] Failed: %s", lang, exc)
    else:
        for lang in LANGUAGES:
            entries = process_language(lang, target)
            all_entries.extend(entries)

    # Update ref_text.yaml atomically
    if not all_entries:
        logger.info("No new entries to write.")
        return

    if REF_TEXT_PATH.exists():
        with open(REF_TEXT_PATH, "r", encoding="utf-8") as fh:
            ref_data: dict = yaml.safe_load(fh) or {}
    else:
        ref_data = {}

    existing_ids = {e["id"] for e in ref_data.get("voice_clone", [])}
    new_entries = [e for e in all_entries if e["id"] not in existing_ids]

    if new_entries:
        ref_data.setdefault("voice_clone", []).extend(new_entries)
        # Write to temp file then rename for atomicity
        tmp_path = REF_TEXT_PATH.with_suffix(".yaml.tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            yaml.dump(
                ref_data,
                fh,
                allow_unicode=True,
                sort_keys=False,
                default_flow_style=False,
                width=10**9,
            )
        tmp_path.replace(REF_TEXT_PATH)

    logger.info("Appended %d new entries to %s", len(new_entries), REF_TEXT_PATH.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download VoxPopuli voice-cloning samples."
    )
    parser.add_argument(
        "--target",
        type=int,
        default=TARGET_PER_GENDER,
        help=f"Samples per gender per language (default: {TARGET_PER_GENDER})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel languages to process (default: 1)",
    )
    args = parser.parse_args()

    try:
        main(target=args.target, workers=args.workers)
    except KeyboardInterrupt:
        logger.info("Interrupted.")
        sys.exit(0)
