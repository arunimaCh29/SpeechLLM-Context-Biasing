#!/usr/bin/env python3
"""Copy the MSNER dataset to a 24 kHz version, leaving the original untouched.

Reads data/msner/audio/{lang}/*.wav, resamples to 24 kHz, and writes the copies to
data/msner_24k/audio/{lang}/*.wav. The per-language JSONLs are copied alongside with
``full_text_audio_path`` rewritten to the new audio folder.

Usage
-----
  poetry run python -m speech_data_gen.scripts.resample_msner_24k
"""

import json
import sys
from pathlib import Path

import librosa
import soundfile as sf
from tqdm import tqdm

from speech_data_gen.logger import get_logger

logger = get_logger(__name__, "resample_msner_24k.log")

TARGET_SR = 24000
PROJECT_ROOT = Path("/home/vscode/speech-data-gen")
SRC_ROOT = PROJECT_ROOT / "data" / "msner"
DST_ROOT = PROJECT_ROOT / "data" / "msner_24k"


def resample_audio() -> None:
    wavs = sorted((SRC_ROOT / "audio").rglob("*.wav"))
    if not wavs:
        logger.error("No WAVs found under %s", SRC_ROOT / "audio")
        sys.exit(1)
    resampled = copied = 0
    for src in tqdm(wavs, desc="wavs", unit=" files"):
        dest = DST_ROOT / src.relative_to(SRC_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        data, sr = sf.read(src, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != TARGET_SR:
            data = librosa.resample(data, orig_sr=sr, target_sr=TARGET_SR)
            resampled += 1
        else:
            copied += 1
        sf.write(str(dest), data, TARGET_SR, subtype="PCM_16")
    logger.info("Audio: %d resampled, %d already 24 kHz", resampled, copied)


def rewrite_jsonls() -> None:
    old_prefix = "data/msner/audio/"
    new_prefix = "data/msner_24k/audio/"
    for src in sorted(SRC_ROOT.glob("*_en_dataset_msner.jsonl")):
        records = []
        for line in src.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            rec["full_text_audio_path"] = rec["full_text_audio_path"].replace(
                old_prefix, new_prefix, 1
            )
            records.append(json.dumps(rec, ensure_ascii=False))
        dest = DST_ROOT / src.name
        dest.write_text("\n".join(records) + "\n", encoding="utf-8")
        logger.info("Wrote %d records to %s", len(records), dest)


if __name__ == "__main__":
    resample_audio()
    rewrite_jsonls()
