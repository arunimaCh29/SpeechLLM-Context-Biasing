#!/usr/bin/env python3
"""
Remove dataset entries whose audio durations are out of range.

For every ``*.jsonl`` in the input folder, read each sample's
``full_text_audio_path`` and ``named_entity_audio_path`` and check their
durations via ``soundfile.info`` (header read only, no decode):

    - full-text audio      : must be ``0 < duration <= full_max`` s
    - named-entity audio   : must be ``0 < duration <= ne_max`` s
    - neither file may be 0 s, missing, empty, or unreadable

Samples that fail any check are written to a combined report JSONL
(``sample_id`` + both paths + the failure reason) and the **entire entry is
removed** from its source file.

Runs as a DRY RUN by default — it only writes the report so you can inspect the
candidates. Pass ``--apply`` to additionally strip the failing entries from the
source files (rewritten atomically).

Usage
-----
    # preview: write the report, touch no source files
    python -m speech_data_gen.scripts.filter_audio_by_duration

    # actually remove the bad entries from the source jsonls
    python -m speech_data_gen.scripts.filter_audio_by_duration --apply

    # different folder / bounds
    python -m speech_data_gen.scripts.filter_audio_by_duration \
        --folder data/generated_minimax --full-max 82 --apply
"""

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import soundfile as sf

from speech_data_gen.logger import get_logger

logger = get_logger(__name__, "filter_audio_by_duration.log")

# repo root = .../speech-data-gen (scripts -> speech_data_gen -> src -> root)
REPO_ROOT = Path(__file__).resolve().parents[3]

FULL_FIELD = "full_text_audio_path"
NE_FIELD = "named_entity_audio_path"
DEFAULT_FOLDER = "data/generated_minimax_6_7"
DEFAULT_REPORT = "removed_invalid_duration.jsonl"


def _duration(
    path: Optional[str], audio_root: Path
) -> Tuple[Optional[float], Optional[str]]:
    """Return (duration_seconds, error). Exactly one of the two is non-None."""
    if not path:
        return None, "empty path"
    f = Path(path)
    if not f.is_absolute():
        f = audio_root / f
    if not f.exists():
        return None, f"file not found: {f}"
    try:
        return float(sf.info(str(f)).duration), None
    except Exception as ex:  # unreadable / corrupt header
        return None, f"unreadable ({ex})"


def _check_sample(
    rec: Dict,
    audio_root: Path,
    full_min: float,
    full_max: float,
    ne_min: float,
    ne_max: float,
) -> Optional[str]:
    """Return None if the sample is valid, else a human-readable failure reason.

    Bounds are inclusive on the low side and high side; ``*_min`` is expected to
    be already clamped to ``>= 0``. Durations must additionally be ``> 0``.
    """
    full_dur, full_err = _duration(rec.get(FULL_FIELD), audio_root)
    if full_err is not None:
        return f"full audio: {full_err}"
    if not (full_dur > 0.0 and full_min <= full_dur <= full_max):
        return (
            f"full audio duration {full_dur:.2f}s out of range "
            f"[{full_min:g}, {full_max:g}]"
        )

    ne_dur, ne_err = _duration(rec.get(NE_FIELD), audio_root)
    if ne_err is not None:
        return f"named-entity audio: {ne_err}"
    if not (ne_dur > 0.0 and ne_min <= ne_dur <= ne_max):
        return (
            f"named-entity audio duration {ne_dur:.2f}s out of range "
            f"[{ne_min:g}, {ne_max:g}]"
        )

    return None


def process_file(
    path: Path,
    audio_root: Path,
    full_min: float,
    full_max: float,
    ne_min: float,
    ne_max: float,
    apply: bool,
) -> Tuple[List[Dict], int]:
    """Scan one jsonl. Returns (removed_report_records, kept_count) and rewrites
    the file without the failing entries when ``apply`` is set."""
    kept_lines: List[str] = []
    removed: List[Dict] = []
    rel_src = (
        str(path.relative_to(REPO_ROOT))
        if path.is_relative_to(REPO_ROOT)
        else str(path)
    )

    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as ex:
                logger.warning(f"{path}:{lineno} skipped (bad JSON: {ex})")
                kept_lines.append(line.rstrip("\n"))  # leave malformed lines untouched
                continue

            reason = _check_sample(rec, audio_root, full_min, full_max, ne_min, ne_max)
            if reason is None:
                kept_lines.append(line.rstrip("\n"))
            else:
                removed.append(
                    {
                        "sample_id": rec.get("sample_id"),
                        FULL_FIELD: rec.get(FULL_FIELD),
                        NE_FIELD: rec.get(NE_FIELD),
                        "reason": reason,
                        "source_file": rel_src,
                    }
                )

    if apply and removed:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for ln in kept_lines:
                f.write(ln + "\n")
        os.replace(tmp, path)  # atomic
        logger.info(
            f"{path.name}: removed {len(removed)}, kept {len(kept_lines)} (rewritten)"
        )
    else:
        logger.info(
            f"{path.name}: {len(removed)} flagged, {len(kept_lines)} valid"
            + ("" if removed else " (clean)")
        )

    return removed, len(kept_lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Remove out-of-duration dataset entries")
    p.add_argument(
        "--folder",
        default=DEFAULT_FOLDER,
        help=f"Folder of jsonl files to scan (default: {DEFAULT_FOLDER})",
    )
    p.add_argument(
        "--report",
        default=None,
        help=f"Output report jsonl (default: <folder>/{DEFAULT_REPORT})",
    )
    p.add_argument(
        "--audio-root",
        default=str(REPO_ROOT),
        help="Base dir for resolving relative audio paths (default: repo root)",
    )
    p.add_argument(
        "--full-min",
        type=float,
        default=3.37,
        help=(
            "Min full-text audio duration in seconds, inclusive; "
            "clamped to >=0 (default: 0)"
        ),
    )
    p.add_argument(
        "--full-max",
        type=float,
        default=47.39,
        help="Max full-text audio duration in seconds, inclusive (default: 47.39)",
    )
    p.add_argument(
        "--ne-min",
        type=float,
        default=0.0,
        help=(
            "Min named-entity audio duration in seconds, inclusive; "
            "clamped to >=0 (default: 0)"
        ),
    )
    p.add_argument(
        "--ne-max",
        type=float,
        default=6.95,
        help="Max named-entity audio duration in seconds, inclusive (default: 6.95)",
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="Actually remove flagged entries from the source files (default: dry run)",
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

    report_path = Path(args.report) if args.report else folder / DEFAULT_REPORT
    report_abs = report_path if report_path.is_absolute() else REPO_ROOT / report_path

    # durations can't be negative; a computed mean-2σ below 0 means "no low cut"
    full_min = max(0.0, args.full_min)
    ne_min = max(0.0, args.ne_min)

    files = sorted(
        Path(p)
        for p in glob.glob(str(folder / "*.jsonl"))
        if Path(p).resolve() != report_abs.resolve()  # never scan our own report
    )
    if not files:
        raise SystemExit(f"No .jsonl files in {folder}")

    logger.info(
        f"Scanning {len(files)} file(s) in {folder} | "
        f"full [{full_min:g},{args.full_max:g}]s, "
        f"ne [{ne_min:g},{args.ne_max:g}]s | {'APPLY' if args.apply else 'DRY RUN'}"
    )

    all_removed: List[Dict] = []
    total_kept = 0
    for fp in files:
        removed, kept = process_file(
            fp, audio_root, full_min, args.full_max, ne_min, args.ne_max, args.apply
        )
        all_removed.extend(removed)
        total_kept += kept

    report_abs.parent.mkdir(parents=True, exist_ok=True)
    with open(report_abs, "w", encoding="utf-8") as f:
        for r in all_removed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mode = "APPLY" if args.apply else "DRY RUN"
    total = len(all_removed)
    verb = "removed" if args.apply else "to remove"
    logger.info(
        f"[{mode}] Total entries {verb}: {total}  |  kept: {total_kept}  "
        f"|  across {len(files)} file(s).  Report: {report_abs}"
    )
    if not args.apply and total:
        logger.info(
            f"DRY RUN — source files untouched. {total} entries would be removed. "
            "Re-run with --apply to remove them."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
