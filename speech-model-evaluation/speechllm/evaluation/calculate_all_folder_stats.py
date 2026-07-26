#!/usr/bin/env python3
"""Calculate evaluation statistics for every subfolder of a root folder."""

import argparse
import sys
from pathlib import Path

from speechllm.evaluation.calculate_folder_stats import (
    calculate_folder_statistics,
    find_jsonl_files,
    save_statistics,
)


def main():
    parser = argparse.ArgumentParser(
        description="Run folder statistics for each subfolder of a root folder"
    )
    parser.add_argument(
        "--root_folder",
        "-i",
        type=str,
        required=True,
        help="Folder whose immediate subfolders each contain JSONL evaluation files",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=True,
        help="Folder to write per-subfolder statistics JSON files into",
    )
    args = parser.parse_args()

    root = Path(args.root_folder)
    if not root.is_dir():
        print(f"Error: Folder not found: {root}")
        sys.exit(1)

    subfolders = sorted(p for p in root.iterdir() if p.is_dir())
    if not subfolders:
        print(f"Error: No subfolders found in: {root}")
        sys.exit(1)

    output_dir = Path(args.output)
    processed = 0
    for subfolder in subfolders:
        if not find_jsonl_files(subfolder):
            print(f"Skipping (no evaluation_results_*.jsonl): {subfolder}")
            continue
        print(f"Processing evaluation folder: {subfolder}")
        stats = calculate_folder_statistics(subfolder)
        save_statistics(stats, output_dir / f"{subfolder.name}.json")
        processed += 1

    print(f"Done: {processed} folders processed, results in {output_dir}")


if __name__ == "__main__":
    main()
