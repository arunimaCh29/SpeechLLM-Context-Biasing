#!/usr/bin/env python3
"""
Usage
    python -m speech_data_gen.scripts.record_generated_entities \
        --intermediate-dir data/generated/intermediate \
        --out data/generated/generated_entities.csv
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Set, Tuple

from tqdm import tqdm

FIELDNAMES = ["named_entity", "language_1"]

_QUOTE_RE = re.compile(r"^[\'\"`]+|[\'\"`]+$")


def _normalise_entity(entity: str) -> str:
    """Lower-case, strip wrapping quotes, and collapse whitespace.
    """
    text = _QUOTE_RE.sub("", entity.strip())
    return " ".join(text.lower().split())

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record already-generated named entities into a CSV ledger."
    )
    parser.add_argument(
        "--intermediate-dir",
        default="data/generated/intermediate",
        help="Directory of generated intermediate sample JSON files.",
    )
    parser.add_argument(
        "--out",
        default="data/generated/generated_entities.csv",
        help="Output CSV path (columns: named_entity,language_1).",
    )
    return parser.parse_args()

def _load_existing(csv_path: Path) -> Set[Tuple[str, str]]:
    """Read pairs already present in the output CSV (so re-runs merge)."""
    pairs: Set[Tuple[str, str]] = set()
    if not csv_path.exists():
        return pairs
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            entity = (row.get("named_entity") or "").strip()
            lang = (row.get("language_1") or "").strip()
            if entity and lang:
                pairs.add((entity, lang))
    return pairs


def scan_intermediate(intermediate_dir: Path, csv_path) -> Tuple[Set[Tuple[str, str]], int, int]:
    """Collect distinct (entity, language) pairs from intermediate sample files.

    Returns (pairs, files_scanned, files_skipped).
    """
    scanned = 0
    skipped = 0

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(FIELDNAMES)
        
            
        files = intermediate_dir.glob("*.json")
        for fpath in tqdm(files, desc="Scanning intermediate files"):
            try:
                with open(fpath, "r", encoding="utf-8") as fh:
                    record = json.load(fh)
            except (json.JSONDecodeError, OSError) as exc:
                skipped += 1
                print(f"  ! skipping unreadable file {fpath.name}: {exc}")
                continue

            scanned += 1

            entity = _normalise_entity(record.get("named_entity") or "")
            lang = (record.get("language_1") or "").strip()

            # Only count entities for which text was actually generated.
            if not entity or not lang:
                skipped += 1
                continue

            writer.writerow([entity, lang])

    return scanned, skipped



def main() -> None:
    args = parse_args()
    intermediate_dir = Path(args.intermediate_dir)
    out_path = Path(args.out)

    if not intermediate_dir.is_dir():
        raise SystemExit(f"Intermediate directory not found: {intermediate_dir}")

    #existing = _load_existing(out_path)
    scanned, skipped = scan_intermediate(intermediate_dir, out_path)

    print(f"Files scanned     : {scanned}")
    print(f"Files skipped     : {skipped} (unreadable / no text)")
    


if __name__ == "__main__":
    main()