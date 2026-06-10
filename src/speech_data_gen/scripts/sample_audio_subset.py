#!/usr/bin/env python3
"""
Sample N entries per language from metadata.csv, copy their full-text audio into
a new folder, and write a new metadata.csv pointing at the sampled files.

The input metadata.csv is the existing Spaces-app format::

    file,language,named_entity
    /20260604_..._f36aa904.wav,de,lqt3

For each language it randomly samples ``--per-language`` rows (or all, if fewer),
copies the referenced wav from ``--audio-dir`` into ``--out-dir``, and writes a
new metadata.csv with the SAME three columns. The ``file`` column is rewritten to
``/<path-prefix>/<name>.wav`` (prefix defaults to the new folder's name) so it
points at the new location on the Hub — the Spaces app still just does
``resolve/main/${file}``.

Usage
-----
    python -m speech_data_gen.scripts.sample_audio_subset \
        --metadata data/audio_minimax_6_7/metadata.csv \
        --audio-dir data/audio_minimax_6_7 \
        --out-dir data/audio_sampled_10k \
        --per-language 10000
"""

import argparse
import csv
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve(p: Path) -> Path:
    return p if p.is_absolute() else REPO_ROOT / p


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample N audio entries per language and copy them out")
    p.add_argument("--metadata", default="data/audio_minimax_6_7/metadata.csv",
                   help="Input metadata.csv (default: data/audio_minimax_6_7/metadata.csv)")
    p.add_argument("--audio-dir", default="data/audio_minimax_6_7",
                   help="Folder holding the wav files (default: data/audio_minimax_6_7)")
    p.add_argument("--out-dir", default="data/audio_sampled_5k/train",
                   help="Destination folder for the sampled wavs (default: data/audio_sampled_5k/train)")
    p.add_argument("--out-metadata", default="data/audio_sampled_5k",
                   help="Output metadata.csv path (default: <out-dir>/metadata.csv)")
    p.add_argument("--per-language", type=int, default=5000,
                   help="How many entries to sample per language (default: 5000)")
    p.add_argument("--path-prefix", default="train/",
                   help="Folder prefix written into the file column (default: train/). "
                        "Use '' to keep files at the repo root.")
    p.add_argument("--seed", type=int, default=50, help="Random seed (default: 50)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    metadata = _resolve(Path(args.metadata))
    audio_dir = _resolve(Path(args.audio_dir))
    out_dir = _resolve(Path(args.out_dir))
    out_metadata = _resolve(Path(args.out_metadata)) if args.out_metadata else out_dir / "metadata.csv"
    # if a directory (or a path without a file suffix) was given, write metadata.csv inside it
    if out_metadata.is_dir() or out_metadata.suffix == "":
        out_metadata = out_metadata / "metadata.csv"

    if not metadata.is_file():
        raise SystemExit(f"metadata not found: {metadata}")
    if not audio_dir.is_dir():
        raise SystemExit(f"audio dir not found: {audio_dir}")

    # ── Read + group rows by language ───────────────────────────────────────
    by_lang: Dict[str, List[dict]] = defaultdict(list)
    with open(metadata, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "file" not in reader.fieldnames:
            raise SystemExit(f"unexpected header in {metadata}: {reader.fieldnames}")
        fieldnames = reader.fieldnames
        lang_key = "language" if "language" in fieldnames else fieldnames[1]
        for row in reader:
            by_lang[row[lang_key]].append(row)

    print(f"Languages found: {dict((k, len(v)) for k, v in by_lang.items())}")

    # ── Sample per language ─────────────────────────────────────────────────
    sampled: List[dict] = []
    for lang, rows in by_lang.items():
        n = min(args.per_language, len(rows))
        if n < args.per_language:
            print(f"WARNING: {lang}: only {len(rows)} rows available (< {args.per_language} requested)")
        sampled.extend(random.sample(rows, n))
        print(f"{lang}: sampled {n}")

    # ── Copy files + write metadata ─────────────────────────────────────────
    # Prefix written into the file column so paths point at the new location.
    prefix = args.path_prefix if args.path_prefix is not None else out_dir.name
    prefix = prefix.strip("/")
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = missing = 0
    kept_rows: List[dict] = []
    for row in sampled:
        name = os.path.basename(row["file"])
        lang = row[lang_key]
        src = audio_dir / name
        if not src.is_file():
            print(f"WARNING: source wav missing, skipping: {src}")
            missing += 1
            continue
        # split into per-language subfolders so no directory exceeds the
        # HF repo limit of 10,000 files per directory
        dest_subdir = out_dir / lang
        dest_subdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_subdir / name)
        # rewrite path to /<prefix>/<lang>/<name> (or /<lang>/<name> when prefix is empty)
        row["file"] = f"/{prefix}/{lang}/{name}" if prefix else f"/{lang}/{name}"
        kept_rows.append(row)
        copied += 1
        if copied % 5000 == 0:
            print(f"copied {copied} files...")

    out_metadata.parent.mkdir(parents=True, exist_ok=True)
    with open(out_metadata, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)

    print(f"Done. copied={copied} missing={missing} -> {out_dir}")
    print(f"Wrote {len(kept_rows)} rows -> {out_metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
