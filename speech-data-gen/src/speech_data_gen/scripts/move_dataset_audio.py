#!/usr/bin/env python3
"""
Move the audio files referenced by a dataset into a single destination folder
and update the paths inside the dataset JSONLs to point at the new location.

For every ``*.jsonl`` in ``--folder``, each sample's ``full_text_audio_path`` and
``named_entity_audio_path`` is:

    1. resolved (relative paths are taken against ``--audio-root``, default repo root),
    2. moved to ``--dest`` (filename preserved),
    3. rewritten in the entry as a path relative to the repo root (or absolute if
       the destination lives outside the repo).

Files referenced by more than one entry (e.g. a merged ``final_dataset.jsonl``)
are moved once; later references find the file already at the destination and
just get their path updated. Empty paths are left as-is; missing source files
are logged and their paths left unchanged.

Runs as a DRY RUN by default — nothing is moved and no JSONL is written until you
pass ``--apply``.

Usage
-----
    # preview
    python -m speech_data_gen.scripts.move_dataset_audio \
        --folder data/generated_minimax_6_7

    # actually move files and rewrite the jsonls
    python -m speech_data_gen.scripts.move_dataset_audio \
        --folder data/generated_minimax_6_7 \
        --dest data/audio_minimax_6_7 --apply
"""

import argparse
import glob
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from speech_data_gen.logger import get_logger

logger = get_logger(__name__, "move_dataset_audio.log")

# repo root = .../speech-data-gen (scripts -> speech_data_gen -> src -> root)
REPO_ROOT = Path(__file__).resolve().parents[3]

FULL_FIELD = "full_text_audio_path"
NE_FIELD = "named_entity_audio_path"
AUDIO_FIELDS = (FULL_FIELD, NE_FIELD)
DEFAULT_FOLDER = "data/generated_minimax_6_7"
DEFAULT_DEST = "data/audio_minimax_6_7"


def _store_path(dest_file: Path) -> str:
    """Return the path string to write into the JSONL (repo-relative if possible)."""
    if dest_file.is_relative_to(REPO_ROOT):
        return str(dest_file.relative_to(REPO_ROOT))
    return str(dest_file)


def _relocate(
    raw: str,
    audio_root: Path,
    dest_dir: Path,
    apply: bool,
) -> Tuple[Optional[str], str]:
    """Move one audio file and return (new_path_or_None, status).

    status is one of: "moved", "already-at-dest", "missing", "empty".
    new_path is the updated value to store, or None when unchanged.
    """
    if not raw or not raw.strip():
        return None, "empty"

    src = Path(raw)
    if not src.is_absolute():
        src = audio_root / src

    dest_file = dest_dir / src.name
    new_path = _store_path(dest_file)

    # Already at destination (e.g. moved by an earlier entry referencing it).
    if dest_file.exists() and not src.exists():
        return new_path, "already-at-dest"

    if not src.exists():
        logger.warning("Source audio not found, leaving path unchanged: %s", src)
        return None, "missing"

    if apply:
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest_file))

    return new_path, "moved"


def process_file(
    path: Path,
    audio_root: Path,
    dest_dir: Path,
    apply: bool,
) -> Dict[str, int]:
    """Relocate audio for every entry in one jsonl and rewrite it (when apply)."""
    out_lines: List[str] = []
    counts = {"moved": 0, "already-at-dest": 0, "missing": 0, "empty": 0}
    changed = False

    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                out_lines.append(line.rstrip("\n"))
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as ex:
                logger.warning("%s:%d skipped (bad JSON: %s)", path.name, lineno, ex)
                out_lines.append(line.rstrip("\n"))
                continue

            for field in AUDIO_FIELDS:
                new_path, status = _relocate(
                    rec.get(field), audio_root, dest_dir, apply
                )
                counts[status] += 1
                if new_path is not None and new_path != rec.get(field):
                    rec[field] = new_path
                    changed = True

            out_lines.append(json.dumps(rec, ensure_ascii=False))

    if apply and changed:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for ln in out_lines:
                f.write(ln + "\n")
        os.replace(tmp, path)  # atomic
        logger.info(
            "%s: moved %d, already-at-dest %d, missing %d, empty %d (rewritten)",
            path.name,
            counts["moved"],
            counts["already-at-dest"],
            counts["missing"],
            counts["empty"],
        )
    else:
        logger.info(
            "%s: would move %d, already-at-dest %d, missing %d, empty %d",
            path.name,
            counts["moved"],
            counts["already-at-dest"],
            counts["missing"],
            counts["empty"],
        )

    return counts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Move dataset audio to a folder and update JSONL paths"
    )
    p.add_argument(
        "--folder",
        default=DEFAULT_FOLDER,
        help=f"Folder of dataset jsonl files (default: {DEFAULT_FOLDER})",
    )
    p.add_argument(
        "--dest",
        default=DEFAULT_DEST,
        help=f"Destination folder for the audio files (default: {DEFAULT_DEST})",
    )
    p.add_argument(
        "--audio-root",
        default=str(REPO_ROOT),
        help="Base dir for resolving relative audio paths (default: repo root)",
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="Actually move files and rewrite the jsonls (default: dry run)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    audio_root = Path(args.audio_root).resolve()

    folder = Path(args.folder)
    if not folder.is_absolute():
        folder = REPO_ROOT / folder
    if not folder.is_dir():
        raise SystemExit(f"Not a folder: {folder}")

    dest_dir = Path(args.dest)
    if not dest_dir.is_absolute():
        dest_dir = REPO_ROOT / dest_dir

    files = sorted(Path(p) for p in glob.glob(str(folder / "*.jsonl")))
    if not files:
        raise SystemExit(f"No .jsonl files in {folder}")

    mode = "APPLY" if args.apply else "DRY RUN"
    logger.info(
        "[%s] Moving audio from %d file(s) in %s -> %s",
        mode,
        len(files),
        folder,
        dest_dir,
    )

    totals = {"moved": 0, "already-at-dest": 0, "missing": 0, "empty": 0}
    for fp in files:
        counts = process_file(fp, audio_root, dest_dir, args.apply)
        for k, v in counts.items():
            totals[k] += v

    logger.info(
        "[%s] Done. moved=%d already-at-dest=%d missing=%d empty=%d "
        "across %d file(s). Dest: %s",
        mode,
        totals["moved"],
        totals["already-at-dest"],
        totals["missing"],
        totals["empty"],
        len(files),
        dest_dir,
    )
    if not args.apply:
        logger.info(
            "DRY RUN — nothing moved, no jsonl written. "
            "Re-run with --apply to perform the move."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
