#!/usr/bin/env python3
"""
List audio files in a folder whose duration exceeds a threshold.

Usage:
    python check_long_audio.py <folder> [threshold_seconds] [--ext wav,flac,mp3]

Examples:
    python check_long_audio.py data/audio_minimax
    python check_long_audio.py data/audio_minimax 100
    python check_long_audio.py data/audio_minimax 82 --ext wav,flac

Reads only file headers (soundfile.info), so it does not decode samples — fast even
on large folders. Prints a count and the over-threshold files sorted longest-first.
"""

import argparse
import glob
import os
import sys

import soundfile as sf


def main() -> int:
    p = argparse.ArgumentParser(description="Find audio files longer than a threshold")
    p.add_argument("folder", help="Folder to scan (recursively)")
    p.add_argument(
        "threshold",
        nargs="?",
        type=float,
        default=100.0,
        help="Duration threshold in seconds (default: 100)",
    )
    p.add_argument(
        "--ext", default="wav", help="Comma-separated extensions to scan (default: wav)"
    )
    args = p.parse_args()

    exts = [e.strip().lstrip(".").lower() for e in args.ext.split(",") if e.strip()]
    files = []
    for e in exts:
        files += glob.glob(os.path.join(args.folder, "**", f"*.{e}"), recursive=True)

    over, errors, scanned = [], 0, 0
    for f in files:
        try:
            dur = sf.info(f).duration
            scanned += 1
            if dur > args.threshold:
                over.append((dur, f))
        except Exception as ex:
            errors += 1
            print(f"  ! could not read {f}: {ex}", file=sys.stderr)

    over.sort(reverse=True)
    print(
        f"scanned {scanned} file(s) in {args.folder} (ext={','.join(exts)})"
        + (f", {errors} unreadable" if errors else "")
    )
    print(f"{len(over)} file(s) > {args.threshold:g}s")
    for dur, f in over:
        print(f"{dur:8.1f}s  {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
