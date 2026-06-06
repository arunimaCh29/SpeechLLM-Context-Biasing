#!/usr/bin/env python3
"""
Script to calculate evaluation statistics for JSONL evaluation files.

This script:
1. Takes an evaluation folder path as input
2. Finds all JSONL evaluation files matching the pattern: evaluation_results_{base_name}_{model_name}.jsonl
3. Calculates statistics for each file using get_statistics
4. Calculates overall statistics for the whole folder by combining all results
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from speechllm.evaluation.wer_ne import (
    EvaluationResult,
    get_statistics,
    load_results_from_json,
)


# Pattern: evaluation_results_{base_name}_{model_name}.jsonl
# Example: evaluation_results_data_700_llama3_1_8b.jsonl
EVAL_FILE_PATTERN = re.compile(r"^evaluation_results_(.+?)_(.+)\.jsonl$")


def parse_eval_filename(filename: str) -> Optional[Tuple[str, str]]:
    """
    Parse evaluation filename to extract base_name and model_name.

    Args:
        filename: The filename to parse (e.g., "evaluation_results_data_700_llama3_1_8b.jsonl")

    Returns:
        Tuple of (base_name, model_name) or None if pattern doesn't match
    """
    match = EVAL_FILE_PATTERN.match(filename)
    if match:
        return match.group(1), match.group(2)
    return None


def find_jsonl_files(folder_path: Path) -> List[Path]:
    """
    Find all JSONL evaluation files in the given folder matching the evaluation pattern.

    Args:
        folder_path: Path to the evaluation folder

    Returns:
        List of Path objects for matching JSONL files
    """
    jsonl_files = []
    for file_path in folder_path.glob("*.jsonl"):
        if file_path.name.startswith("evaluation_results_"):
            jsonl_files.append(file_path)



    # Sort by name
    jsonl_files = sorted(jsonl_files)
    return jsonl_files


def calculate_file_statistics(file_path: Path) -> Dict[str, Any]:
    """
    Calculate statistics for a single JSONL evaluation file.

    Args:
        file_path: Path to the JSONL file

    Returns:
        Dictionary containing statistics for the file
    """
    results = load_results_from_json(str(file_path))
    if not results:
        return {
            "file": str(file_path),
            "error": "No valid evaluation results found",
            "sample_count": 0,
        }

    stats = get_statistics(results)

    # Extract base_name and model_name from filename
    parsed = parse_eval_filename(file_path.name)
    base_name = parsed[0] if parsed else ""
    model_name = parsed[1] if parsed else ""

    return {
        "file": str(file_path),
        "base_name": base_name,
        "model_name": model_name,
        "sample_count": len(results),
        "statistics": stats,
    }


def calculate_folder_statistics(folder_path: Path) -> Dict[str, Any]:
    """
    Calculate statistics for all JSONL files in a folder and overall.

    Args:
        folder_path: Path to the evaluation folder

    Returns:
        Dictionary containing per-file and overall statistics
    """
    jsonl_files = find_jsonl_files(folder_path)

    if not jsonl_files:
        return {
            "folder": str(folder_path),
            "error": "No evaluation_results_*.jsonl files found in folder",
            "files": [],
            "overall": None,
        }

    file_stats = []
    all_results: List[EvaluationResult] = []

    for jsonl_file in jsonl_files:
        print(f"Processing: {jsonl_file}")
        file_result = calculate_file_statistics(jsonl_file)
        file_stats.append(file_result)

        # Load results for overall calculation
        try:
            results = load_results_from_json(str(jsonl_file))
            all_results.extend(results)
        except Exception as e:
            print(f"Warning: Could not load results from {jsonl_file}: {e}")

    # Calculate overall statistics
    overall_stats = None
    if all_results:
        overall_stats = get_statistics(all_results)

    return {
        "folder": str(folder_path),
        "total_files": len(jsonl_files),
        "total_samples": len(all_results),
        "files": file_stats,
        "overall": {
            "sample_count": len(all_results),
            "statistics": overall_stats,
        },
    }


def save_statistics(stats: Dict[str, Any], output_path: Path) -> None:
    """
    Save statistics to a JSON file.

    Args:
        stats: Statistics dictionary
        output_path: Path to save the JSON file
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"Statistics saved to: {output_path}")


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Calculate evaluation statistics for JSONL evaluation files"
    )
    parser.add_argument(
        "--folder_path",
        type=str,
        required=True,
        help="Path to the evaluation folder containing JSONL files",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data_persona/stats",
        help="Path to save the statistics JSON file (optional)",
    )

    args = parser.parse_args()

    folder_path = Path(args.folder_path)
    if not folder_path.exists():
        print(f"Error: Folder not found: {folder_path}")
        sys.exit(1)

    if not folder_path.is_dir():
        print(f"Error: Path is not a directory: {folder_path}")
        sys.exit(1)

    print(f"Processing evaluation folder: {folder_path}")
    stats = calculate_folder_statistics(folder_path)

    output_file = os.path.join(args.output, os.path.basename(stats["folder"]))
    save_statistics(stats, Path(output_file))


if __name__ == "__main__":
    main()