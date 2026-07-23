#!/usr/bin/env python3
"""
Per-split embedding cache for contrastive bias-retrieval training.

The cache is built **one split at a time** straight from the ``speech-data-gen``
split root (``--splits-dir`` with ``train/`` ``val/`` ``test/`` subfolders of
per-language-pair ``*.jsonl``). Only ``train`` and ``val`` are cached -- the
``test`` split is never pre-encoded; it is consumed live at retrieval-eval time
(FAISS index over its entity names + live speech queries).

For each split it writes ``<out_dir>/<split>/``:
    - ``utt.npy``       (N_samples,  1024)  SONAR speech enc on the full-utterance clip
    - ``ent_text.npy``  (N_entities, 1024)  SONAR text  enc on the entity name (eng_Latn)
    - ``ent_audio.npy`` (N_entities, 1024)  SONAR speech enc on the entity anchor clip
    - ``meta.json``     {"entities": [...], "samples": [{sample_id, entity_idx, audio_group}...]}

``audio_group`` is the resolved ``full_text_audio_path`` for the row's utterance clip:
rows from a multi-entity sentence share the same audio and therefore the same
``audio_group``, even though they have different ``entity_idx``. Training uses this to
stop treating a same-audio row as an in-batch negative of another (see train_contrastive.py).

Entities are de-duplicated **within the split** and ``entity_idx`` is **local** to
the split. Because dataset splits are entity-disjoint this is exact, and every
array shares one ``0..N`` index space -- so training needs no global/local mapping.

Usage:
    poetry run python speechllm/retrieval/embedding_cache.py \
        --splits-dir ../speech-data-gen/data/split \
        --audio-base-dir ../speech-data-gen \
        --out-dir ../speech-data-gen/data/split/embedding_cache
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

from speechllm.evaluation.jsonl_dataset import load_samples_from_jsonl
from speechllm.logger import get_logger
from speechllm.retrieval.sonar_model import SONAR_DIM, SonarBiasModel

logger = get_logger(__name__, "embedding_cache.log")

SONAR_MAX_SECONDS = 100.0


def _resolve(path: str, base_dir: Optional[str]) -> Optional[str]:
    """Resolve an audio path against ``base_dir``; return None if it cannot be found."""
    if not path:
        return None
    if os.path.isabs(path) and os.path.exists(path):
        return path
    if base_dir:
        candidate = os.path.join(base_dir, path)
        if os.path.exists(candidate):
            return candidate
    if os.path.exists(path):
        return path
    return None


def _audio_duration(path: str) -> Optional[float]:
    """Return clip duration in seconds via soundfile (header read only), or None on error."""
    try:
        info = sf.info(path)
        return info.frames / info.samplerate if info.samplerate else None
    except Exception:
        return None


def _split_jsonl_files(split_dir: Path) -> List[str]:
    """Sorted per-language-pair ``*.jsonl`` files inside one split subfolder."""
    return sorted(str(p) for p in split_dir.glob("*.jsonl"))


def _collect_rows(
    records: List[Dict],
    audio_base_dir: Optional[str],
    named_entity_column: str,
    max_audio_seconds: float,
) -> tuple:
    """Filter a split's records into (entities, sample_rows) with split-local entity ids.

    Drops samples missing the utterance or entity-anchor clip, or whose audio exceeds the
    SONAR cap. ``entity_idx`` indexes the returned ``entities`` list (local to the split).
    """
    entity_index: Dict[str, int] = {}
    entities: List[Dict] = []      # unique within split, row-aligned to ent_*.npy
    sample_rows: List[Dict] = []   # row-aligned to utt.npy
    skipped_missing = skipped_long = 0

    for s in records:
        name = s.get(named_entity_column, "")
        utt_path = _resolve(s.get("full_text_audio_path", ""), audio_base_dir)
        ent_audio_path = _resolve(s.get("named_entity_audio_path", ""), audio_base_dir)
        lang = s.get("language_1") or s.get("language_code") or s.get("language") or "de"

        if not name or utt_path is None or ent_audio_path is None:
            skipped_missing += 1
            continue

        utt_dur = _audio_duration(utt_path)
        ent_dur = _audio_duration(ent_audio_path)
        if (utt_dur is not None and utt_dur > max_audio_seconds) or (
            ent_dur is not None and ent_dur > max_audio_seconds
        ):
            logger.warning(
                f"Skipping sample {s.get('sample_id', '')} '{name}' over "
                f"{max_audio_seconds:g}s (utt={utt_dur}, ent={ent_dur})"
            )
            skipped_long += 1
            continue

        if name not in entity_index:
            entity_index[name] = len(entities)
            phoneme = s.get("phoneme", {}) or {}
            entities.append(
                {
                    "name": name,
                    "phonemes": phoneme.get("ipa", "") if isinstance(phoneme, dict) else "",
                    "type": s.get("entity_category", "UNKNOWN"),
                    "audio_path": ent_audio_path,
                    "language": lang,
                }
            )

        sample_rows.append(
            {
                "sample_id": s.get("sample_id", ""),
                "entity_idx": entity_index[name],
                "utt_audio_path": utt_path,
                "audio_group": utt_path,  # rows sharing this audio must not be in-batch negatives of each other
                "language_1": lang,
            }
        )

    logger.info(
        f"{len(sample_rows)} usable samples, {len(entities)} unique entities "
        f"(skipped {skipped_missing} missing-audio, {skipped_long} over-{max_audio_seconds:g}s)"
    )
    return entities, sample_rows


def _encode_audio_into(
    out_array: np.ndarray,
    model: SonarBiasModel,
    paths: List[str],
    langs: List[str],
    batch_size: int,
) -> None:
    """Encode ``paths`` (grouped per language, batched) straight into ``out_array``.

    ``out_array`` may be a disk-backed ``np.memmap``; each batch is written and flushed
    before the next, so the full embedding matrix is never held in RAM.
    """
    by_lang: Dict[str, List[int]] = {}
    for i, lg in enumerate(langs):
        by_lang.setdefault(lg, []).append(i)
    for lg, idxs in by_lang.items():
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start : start + batch_size]
            out_array[chunk] = model.encode_speech([paths[i] for i in chunk], lg, batch_size)
            if hasattr(out_array, "flush"):
                out_array.flush()


def build_split_cache(
    records: List[Dict],
    out_dir: str,
    model: SonarBiasModel,
    audio_base_dir: Optional[str] = None,
    named_entity_column: str = "named_entity",
    speech_batch_size: int = 32,
    max_audio_seconds: float = SONAR_MAX_SECONDS,
) -> Dict:
    """Encode one split's utterances + unique entities with frozen SONAR into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    entities, sample_rows = _collect_rows(
        records, audio_base_dir, named_entity_column, max_audio_seconds
    )
    if not sample_rows:
        raise ValueError("No usable samples (need full_text_audio_path + named_entity_audio_path).")

    # Utterances: streamed to a memmap (N can be large). Entity arrays (N_unique << N) in RAM.
    logger.info("Encoding utterances -> memmap utt.npy ...")
    utt_emb = np.lib.format.open_memmap(
        out / "utt.npy", mode="w+", dtype=np.float32, shape=(len(sample_rows), SONAR_DIM)
    )
    _encode_audio_into(
        utt_emb,
        model,
        [r["utt_audio_path"] for r in sample_rows],
        [r["language_1"] for r in sample_rows],
        speech_batch_size,
    )

    logger.info("Encoding entity anchor audio ...")
    ent_audio_emb = np.zeros((len(entities), SONAR_DIM), dtype=np.float32)
    _encode_audio_into(
        ent_audio_emb,
        model,
        [e["audio_path"] for e in entities],
        [e["language"] for e in entities],
        speech_batch_size,
    )

    logger.info("Encoding entity names (text) ...")
    ent_text_emb = model.encode_text([e["name"] for e in entities])

    np.save(out / "ent_text.npy", ent_text_emb)
    np.save(out / "ent_audio.npy", ent_audio_emb)

    meta = {
        "dims": {
            "utt": list(utt_emb.shape),
            "ent_text": list(ent_text_emb.shape),
            "ent_audio": list(ent_audio_emb.shape),
        },
        "entities": [
            {"name": e["name"], "phonemes": e["phonemes"], "type": e["type"]}
            for e in entities
        ],
        "samples": [
            {
                "sample_id": r["sample_id"],
                "entity_idx": r["entity_idx"],
                "audio_group": r["audio_group"],
            }
            for r in sample_rows
        ],
    }
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(
        f"Cache written to {out} — utt={utt_emb.shape}, ent_text={ent_text_emb.shape}, "
        f"ent_audio={ent_audio_emb.shape}"
    )
    return meta


def build_caches(
    splits_dir: str,
    out_dir: str,
    splits: List[str],
    audio_base_dir: Optional[str] = None,
    named_entity_column: str = "named_entity",
    device: str = "cuda",
    speech_batch_size: int = 32,
    max_audio_seconds: float = SONAR_MAX_SECONDS,
    max_samples_per_split: Optional[int] = None,
) -> None:
    """Build one self-contained cache per requested split under ``<out_dir>/<split>/``."""
    root = Path(splits_dir)
    model = SonarBiasModel(device=device)  # frozen encoders only; heads not needed here
    for split in splits:
        split_dir = root / split
        files = _split_jsonl_files(split_dir) if split_dir.is_dir() else []
        if not files:
            logger.warning(f"No *.jsonl under {split_dir} — skipping split '{split}'")
            continue
        logger.info(f"=== Split '{split}': {len(files)} file(s) ===")
        records: List[Dict] = []
        for fp in files:
            records.extend(load_samples_from_jsonl(jsonl_path=fp, max_samples=max_samples_per_split))
        build_split_cache(
            records=records,
            out_dir=str(Path(out_dir) / split),
            model=model,
            audio_base_dir=audio_base_dir,
            named_entity_column=named_entity_column,
            speech_batch_size=speech_batch_size,
            max_audio_seconds=max_audio_seconds,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache frozen SONAR embeddings per split")
    p.add_argument(
        "--splits-dir",
        "-i",
        required=True,
        help="Split root with train/ val/ test/ subfolders of per-language-pair *.jsonl",
    )
    p.add_argument("--out-dir", "-o", required=True, help="Output cache root (per-split subdirs)")
    p.add_argument(
        "--splits",
        default="train,val",
        help="Comma-separated splits to cache (default: train,val; test is never cached)",
    )
    p.add_argument(
        "--audio-base-dir",
        default=None,
        help="Base dir for relative audio paths (e.g. the speech-data-gen repo root)",
    )
    p.add_argument("--entity-column", "-e", default="named_entity")
    p.add_argument("--max-samples-per-split", "-m", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--speech-batch-size", type=int, default=32)
    p.add_argument(
        "--max-audio-seconds",
        type=float,
        default=SONAR_MAX_SECONDS,
        help=f"Skip samples whose audio exceeds this (default: {SONAR_MAX_SECONDS:g}s SONAR cap)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    build_caches(
        splits_dir=args.splits_dir,
        out_dir=args.out_dir,
        splits=[s.strip() for s in args.splits.split(",") if s.strip()],
        audio_base_dir=args.audio_base_dir,
        named_entity_column=args.entity_column,
        device=args.device,
        speech_batch_size=args.speech_batch_size,
        max_audio_seconds=args.max_audio_seconds,
        max_samples_per_split=args.max_samples_per_split,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
