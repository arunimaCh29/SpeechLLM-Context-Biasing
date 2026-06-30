"""
CLI script to merge intermediate JSON files into per-language JSONL datasets.

Usage:
    python -m speech_data_gen.scripts.merge_intermediate_files \\
        --intermediate-dir data/generated/intermediate \\
        --output-dir data/generated/output \\
        --output-dataset data/generated/output/combined.jsonl
"""

import argparse
import sys
from types import SimpleNamespace

from speech_data_gen.data_gen.utils import combine_intermediate_by_language
from speech_data_gen.logger import get_logger

logger = get_logger(__name__, "merge_intermediate_files.log")


def build_config(
    intermediate_dir: str, output_dir: str, output_dataset: str
) -> SimpleNamespace:
    return SimpleNamespace(
        paths={
            "intermediate_dir": intermediate_dir,
            "output_dir": output_dir,
            "output_dataset": output_dataset,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge intermediate JSON files into per-language JSONL datasets."
    )
    parser.add_argument(
        "--intermediate-dir",
        required=True,
        help="Directory containing per-sample intermediate .json files.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where per-language JSONL files will be written.",
    )
    parser.add_argument(
        "--output-dataset",
        required=True,
        help="Path for the combined JSONL output file.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run identifier used in output filenames. Defaults to current timestamp.",
    )
    args = parser.parse_args()

    config = build_config(args.intermediate_dir, args.output_dir, args.output_dataset)
    counts = combine_intermediate_by_language(config, run_id=args.run_id)

    if not counts:
        logger.warning("No records were combined — check the intermediate directory.")
        sys.exit(1)

    print("Records combined per language:")
    for lang, count in sorted(counts.items()):
        print(f"  {lang}: {count}")
    print(f"Total: {sum(counts.values())}")


if __name__ == "__main__":
    main()
