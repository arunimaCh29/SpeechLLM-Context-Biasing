#!/usr/bin/env python3
"""
Split a folder of generated JSONL datasets into train / val / test sets.

Each input ``*.jsonl`` file is already a single language pair (e.g.
``de_en_dataset_run_*.jsonl``), so we split **per file**: read its rows, shuffle,
and slice them by ``--ratios``. Splitting each file independently keeps every
language pair proportionally represented across all three sets without any
global grouping.

``--split-by`` chooses the split axis:
  * ``sample`` (default): a random per-file slice -- val/test hold new utterances
    of entities that may also appear in train.
  * ``entity``: each entity is hashed to a single split, so no entity is shared
    across train/val/test -- val/test measure retrieval of entities unseen in
    training. The hash is a pure function of the name, so an entity occurring in
    several language pairs lands in the same split everywhere.

The output mirrors how generated data is already stored: one ``train/``,
``val/`` and ``test/`` folder, each holding one JSONL file *per language pair*
(``{language_1}_{language_2}.jsonl``, e.g. ``de_en.jsonl``). Records are written
through **unchanged** -- every field of the original generated record is kept --
so the split files are drop-in compatible with the existing inference and
evaluation pipelines, which already read the generated ``*.jsonl`` format. This
also lets inference/evaluation target a single language with a plain glob
instead of filtering a combined file::

    out-dir/
      train/{de_en,es_en,fr_en,it_en}.jsonl
      val/{de_en,es_en,fr_en,it_en}.jsonl
      test/{de_en,es_en,fr_en,it_en}.jsonl

Usage
-----
    python -m speech_data_gen.scripts.split_dataset \
        --input-dir data/generated_minimax_6_7 \
        --out-dir data/generated_minimax_6_7/splits \
        --ratios 0.8 0.1 0.1
"""

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List

from speech_data_gen.logger import get_logger

logger = get_logger(__name__, "split_dataset.log")

REPO_ROOT = Path(__file__).resolve().parents[3]

SPLIT_NAMES = ("train", "val", "test")


def _resolve(p: Path) -> Path:
    return p if p.is_absolute() else REPO_ROOT / p


def load_file(fp: Path) -> List[dict]:
    """Read one JSONL file and return its valid sample records.

    A record is kept only if it has both ``sample_id`` and ``language_1``;
    anything else (blank lines, entity lists, eval outputs) is skipped.
    """
    records: List[dict] = []
    skipped = 0
    with open(fp, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not (rec.get("sample_id") and rec.get("language_1")):
                skipped += 1
                continue
            records.append(rec)
    if skipped:
        logger.info(f"{fp.name}: skipped {skipped} non-sample lines")
    return records


def pair_name(records: List[dict]) -> str:
    """Language-pair key for an input file, e.g. ``de_en``."""
    rec = records[0]
    return f"{rec['language_1']}_{rec.get('language_2', 'en')}"


def split_rows(
    rows: List[dict], ratios: List[float], seed: int
) -> Dict[str, List[dict]]:
    """Shuffle and slice one file's rows into train/val/test by ``ratios``."""
    val_r, test_r = ratios[1], ratios[2]

    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n = len(rows)
    n_val = round(n * val_r)
    n_test = round(n * test_r)
    if n_val + n_test >= n:  # guard tiny files: keep train non-empty
        n_val = min(n_val, max(0, n - 1))
        n_test = min(n_test, max(0, n - 1 - n_val))

    return {
        "val": rows[:n_val],
        "test": rows[n_val : n_val + n_test],
        "train": rows[n_val + n_test :],
    }


def _entity_bucket(name: str, ratios: List[float], seed: int) -> str:
    """Deterministically map an entity name to a split.

    A pure hash of the name (+seed), so the SAME entity always lands in the SAME
    split across every language-pair file. That makes the splits entity-disjoint
    *globally* without a cross-file pass, preserving the per-file streaming model.
    The ratios then govern the share of unique entities (not rows) per split.
    """
    digest = hashlib.md5(f"{seed}:{name}".encode("utf-8")).hexdigest()
    frac = int(digest[:8], 16) / 0xFFFFFFFF
    train_r, val_r = ratios[0], ratios[1]
    if frac < train_r:
        return "train"
    if frac < train_r + val_r:
        return "val"
    return "test"


def split_rows_by_entity(
    rows: List[dict], ratios: List[float], seed: int
) -> Dict[str, List[dict]]:
    """Route each row by its entity, so no entity is shared across train/val/test.

    Use this when you want to measure retrieval of entities *unseen* in training,
    rather than new utterances of known entities.
    """
    out: Dict[str, List[dict]] = {name: [] for name in SPLIT_NAMES}
    for rec in rows:
        out[_entity_bucket(rec.get("named_entity", ""), ratios, seed)].append(rec)
    return out


def write_jsonl(rows: List[dict], out_path: Path) -> None:
    """Write records through unchanged, one JSON object per line."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Per-language-pair train/val/test split of generated JSONL datasets"
    )
    p.add_argument(
        "--input-dir",
        required=True,
        help="Folder containing the generated *.jsonl dataset files",
    )
    p.add_argument(
        "--out-dir",
        required=True,
        help="Destination folder; train/val/test subfolders are created under it",
    )
    p.add_argument(
        "--pattern",
        default="*.jsonl",
        help="Glob for input files within --input-dir (default: *.jsonl)",
    )
    p.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=[0.8, 0.1, 0.1],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Train/val/test fractions (must sum to 1.0; default: 0.8 0.1 0.1)",
    )
    p.add_argument("--seed", type=int, default=42, help="Shuffle seed (default: 42)")
    p.add_argument(
        "--split-by",
        choices=("sample", "entity"),
        default="entity",
        help="sample: random per-file slice (new utterances of known entities). "
        "entity: route whole entities to one split (entities unseen in training).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if abs(sum(args.ratios) - 1.0) > 1e-6:
        raise SystemExit(f"--ratios must sum to 1.0, got {args.ratios} = {sum(args.ratios)}")

    input_dir = _resolve(Path(args.input_dir))
    out_dir = _resolve(Path(args.out_dir))
    if not input_dir.is_dir():
        raise SystemExit(f"input dir not found: {input_dir}")

    files = sorted(input_dir.glob(args.pattern))
    if not files:
        raise SystemExit(f"no files matching {args.pattern!r} in {input_dir}")

    for fp in files:
        records = load_file(fp)
        if not records:
            logger.info(f"{fp.name}: no sample records, skipping")
            continue

        pair = pair_name(records)
        if args.split_by == "entity":
            splits = split_rows_by_entity(records, args.ratios, args.seed)
        else:
            splits = split_rows(records, args.ratios, args.seed)
        for name in SPLIT_NAMES:
            write_jsonl(splits[name], out_dir / name / f"{pair}.jsonl")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
