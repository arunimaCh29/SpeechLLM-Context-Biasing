#!/usr/bin/env python3
"""
Backfill ``audio_group`` into an existing embedding cache's meta.json, in place,
without re-encoding anything.

Existing caches (built before ``audio_group`` was added to ``embedding_cache.py``)
only distinguish rows by ``entity_idx``, so ``train_contrastive.py`` cannot yet tell
that two rows come from the same underlying audio (multi-entity sentence). Re-running
``_collect_rows`` over the original split jsonls reproduces the exact same row order
and ``entity_idx`` assignment (same code, same input, same iteration order) and gives
us ``audio_group`` per row for free -- no need to touch utt.npy / ent_text.npy /
ent_audio.npy, which is the expensive (frozen-SONAR) part of the cache.

Before writing anything, the existing meta.json is copied to meta_old.json as a
backup, and the freshly recomputed (sample_id, entity_idx) sequence is asserted
byte-identical, in order, to what's already on disk. If it doesn't match exactly,
the script aborts without touching meta.json -- silently reordering would desync
entity_idx from the embedding arrays and corrupt training.

Usage:
    poetry run python speechllm/retrieval/patch_meta_audio_group.py \
        --cache-dir /home/vscode/speech-data-gen/data/split/embedding_cache_with_monolingual \
        --splits-dir /home/vscode/speech-data-gen/data/split \
        --audio-base-dir /home/vscode/speech-data-gen
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List

from speechllm.evaluation.jsonl_dataset import load_samples_from_jsonl
from speechllm.logger import get_logger
from speechllm.retrieval.embedding_cache import _collect_rows, _split_jsonl_files

logger = get_logger(__name__, "patch_meta_audio_group.log")


def patch_split(
    cache_split_dir: Path,
    splits_dir: Path,
    split: str,
    audio_base_dir: str,
    named_entity_column: str,
    max_audio_seconds: float,
) -> None:
    meta_path = cache_split_dir / "meta.json"
    backup_path = cache_split_dir / "meta_old.json"

    with open(meta_path, encoding="utf-8") as f:
        existing_meta = json.load(f)

    if backup_path.exists():
        logger.info(f"[{split}] backup already exists at {backup_path}, not overwriting it")
        with open(backup_path, encoding="utf-8") as f:
            reference_meta = json.load(f)
    else:
        shutil.copy2(meta_path, backup_path)
        logger.info(f"[{split}] backed up {meta_path} -> {backup_path}")
        reference_meta = existing_meta

    split_dir = splits_dir / split
    files = _split_jsonl_files(split_dir)
    if not files:
        raise SystemExit(f"No *.jsonl under {split_dir}")
    records: List[Dict] = []
    for fp in files:
        records.extend(load_samples_from_jsonl(jsonl_path=fp))

    _entities, sample_rows = _collect_rows(
        records, audio_base_dir, named_entity_column, max_audio_seconds
    )

    ref_samples = reference_meta["samples"]
    if len(sample_rows) != len(ref_samples):
        raise SystemExit(
            f"[{split}] row count mismatch: recomputed {len(sample_rows)} vs "
            f"existing {len(ref_samples)} -- aborting, meta.json left untouched"
        )
    for i, (new_row, ref_row) in enumerate(zip(sample_rows, ref_samples)):
        if new_row["sample_id"] != ref_row["sample_id"] or new_row["entity_idx"] != ref_row["entity_idx"]:
            raise SystemExit(
                f"[{split}] mismatch at row {i}: recomputed "
                f"(sample_id={new_row['sample_id']!r}, entity_idx={new_row['entity_idx']}) vs "
                f"existing (sample_id={ref_row['sample_id']!r}, entity_idx={ref_row['entity_idx']}) "
                f"-- aborting, meta.json left untouched"
            )

    patched_meta = dict(existing_meta)
    patched_meta["samples"] = [
        {
            "sample_id": new_row["sample_id"],
            "entity_idx": new_row["entity_idx"],
            "audio_group": new_row["audio_group"],
        }
        for new_row in sample_rows
    ]
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(patched_meta, f, ensure_ascii=False, indent=2)
    logger.info(
        f"[{split}] verified {len(sample_rows)} rows match existing meta.json; "
        f"wrote audio_group into {meta_path}"
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Backfill audio_group into an existing cache's meta.json")
    p.add_argument("--cache-dir", required=True, help="Cache root containing train/ and val/")
    p.add_argument("--splits-dir", required=True, help="Original split root (train/val *.jsonl)")
    p.add_argument("--audio-base-dir", default=None)
    p.add_argument("--splits", default="train,val")
    p.add_argument("--entity-column", default="named_entity")
    p.add_argument("--max-audio-seconds", type=float, default=100.0)
    args = p.parse_args()

    cache_dir = Path(args.cache_dir)
    splits_dir = Path(args.splits_dir)
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        patch_split(
            cache_split_dir=cache_dir / split,
            splits_dir=splits_dir,
            split=split,
            audio_base_dir=args.audio_base_dir,
            named_entity_column=args.entity_column,
            max_audio_seconds=args.max_audio_seconds,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
