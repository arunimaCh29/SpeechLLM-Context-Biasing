#!/usr/bin/env python3
"""
Blank out ``full_text_audio_path`` / ``named_entity_audio_path`` values that
point at ``data/audio`` or ``data/audio_trial``.

These paths are left over from earlier runs when TTS was enabled; with audio
generation disabled the worker now writes an empty string, so this normalises
the stale records back to ``""``. Only the metadata is touched — no audio files
are deleted.

Operates on the per-sample intermediate JSON files (one object each) and,
optionally, on combined JSONL datasets (one object per line).

Runs as a DRY RUN by default — pass ``--apply`` to actually rewrite files.

Usage
-----
    # preview what would change
    python -m speech_data_gen.scripts.clear_audio_paths

    # actually apply
    python -m speech_data_gen.scripts.clear_audio_paths --apply

    # also clean combined datasets
    python -m speech_data_gen.scripts.clear_audio_paths --apply \
        --jsonl "data/generated/*.jsonl"
"""

import argparse
import glob
import json
import re
from pathlib import Path

# Match data/audio or data/audio_trial as a path segment (leading slash optional),
# e.g. "data/audio/foo.wav" or "/data/audio_trial/foo.wav".
_AUDIO_PATH_RE = re.compile(r"(^|/)data/audio(_trial)?(/|$)")

FIELDS = ("full_text_audio_path", "named_entity_audio_path")


def _should_clear(value) -> bool:
    return isinstance(value, str) and bool(value) and bool(_AUDIO_PATH_RE.search(value))


def _clear_fields(record: dict, clear_all: bool = False) -> bool:
    """Blank audio-path fields; True if changed.

    By default only clears values pointing at data/audio[_trial]. With
    ``clear_all`` set, blanks both fields whenever they hold a non-empty
    string, regardless of the path (used when repointing a split at a new
    TTS run).
    """
    changed = False
    for field in FIELDS:
        value = record.get(field)
        if clear_all:
            should = isinstance(value, str) and bool(value)
        else:
            should = _should_clear(value)
        if should:
            record[field] = ""
            changed = True
    return changed


def process_json_file(path: Path, apply: bool, clear_all: bool = False) -> bool:
    """Clear the fields in a single-object JSON file. Returns True if it changed."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            record = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"  ! skipping unreadable file {path.name}: {exc}")
        return False

    if not _clear_fields(record, clear_all):
        return False

    if apply:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(record, fh, ensure_ascii=False, indent=2)
    return True


def process_jsonl_file(path: Path, apply: bool, clear_all: bool = False) -> int:
    """Clear the field on every matching line in a JSONL file; returns #changed."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
    except OSError as exc:
        print(f"  ! skipping unreadable file {path.name}: {exc}")
        return 0

    changed = 0
    out_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            out_lines.append(line)
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue
        if _clear_fields(record, clear_all):
            changed += 1
            out_lines.append(json.dumps(record, ensure_ascii=False) + "\n")
        else:
            out_lines.append(line)

    if changed and apply:
        with open(path, "w", encoding="utf-8") as fh:
            fh.writelines(out_lines)
    return changed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blank full_text_audio_path values under data/audio[_trial]."
    )
    parser.add_argument(
        "--dir",
        default="data/generated/intermediate",
        help="Directory of per-sample intermediate JSON files.",
    )
    parser.add_argument(
        "--jsonl",
        default=None,
        help="Optional glob for combined JSONL datasets to also clean "
        '(e.g. "data/generated/*.jsonl").',
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write changes. Without this flag the script only reports (dry run).",
    )
    parser.add_argument(
        "--all",
        dest="clear_all",
        action="store_true",
        help="Blank both audio-path fields regardless of value (not just "
        "data/audio[_trial]). Use when repointing a split at a new TTS run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mode = "APPLY" if args.apply else "DRY RUN"
    print(f"=== clear_audio_paths [{mode}] ===")

    # ── Intermediate JSON files ──
    json_dir = Path(args.dir)
    json_changed = 0
    json_total = 0
    if json_dir.is_dir():
        files = sorted(json_dir.glob("*.json"))
        json_total = len(files)
        for fpath in files:
            if process_json_file(fpath, args.apply, args.clear_all):
                json_changed += 1
        print(
            f"intermediate JSON: {json_changed}/{json_total} files "
            f"{'updated' if args.apply else 'would change'}"
        )
    else:
        print(f"intermediate dir not found, skipping: {json_dir}")

    # ── Combined JSONL datasets (optional) ──
    if args.jsonl:
        jsonl_files = sorted(Path(p) for p in glob.glob(args.jsonl))
        if not jsonl_files:
            print(f"no JSONL files matched: {args.jsonl}")
        for fpath in jsonl_files:
            changed = process_jsonl_file(fpath, args.apply, args.clear_all)
            print(
                f"  {fpath}: {changed} lines "
                f"{'updated' if args.apply else 'would change'}"
            )

    if not args.apply:
        print("\nDry run only — re-run with --apply to write changes.")


if __name__ == "__main__":
    main()
