
import json
import argparse
import shutil
import os
from pathlib import Path
from typing import Any, Dict, Optional, Set

from speech_data_gen.config.config_loader import Config, load_config
from speech_data_gen.data_gen.audio_generator import AudioGenerator
from speech_data_gen.data_gen.language_pair import LanguagePair
from speech_data_gen.data_gen.text_sample import TextSample
from speech_data_gen.data_gen.worker import _generate_audio_with_cloning
from speech_data_gen.logger import get_logger

logger = get_logger(__name__, "process_intermediate_audio.log")


def _load_completed_updates(updates_file: Path) -> Dict[int, dict]:
    """
    Load already-completed updates from the sidecar file.

    Returns:
        Dictionary mapping line_num -> updated entry dict.
    """
    completed = {}
    if updates_file.exists():
        with open(updates_file, "r", encoding="utf-8") as uf:
            for line in uf:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    line_id = entry.pop("__line_id")
                    completed[line_id] = entry
                except (json.JSONDecodeError, KeyError):
                    continue
    return completed


def _merge_sidecar(jsonl_file: Path, updates_file: Path) -> int:
    """
    Merge sidecar updates back into the original JSONL file.

    Performs a single rewrite pass, replacing lines that have updates.

    Args:
        jsonl_file: Path to the original JSONL file.
        updates_file: Path to the sidecar updates file.

    Returns:
        Number of entries merged.
    """
    completed = _load_completed_updates(updates_file)
    if not completed:
        return 0

    merged_file = jsonl_file.with_suffix(".merged.jsonl")
    merge_count = 0

    with open(jsonl_file, "r", encoding="utf-8") as f, \
         open(merged_file, "w", encoding="utf-8") as out:
        for line_num, line in enumerate(f, 1):
            if line_num in completed:
                out.write(json.dumps(completed[line_num], ensure_ascii=False) + "\n")
                merge_count += 1
            else:
                out.write(line)

    # Atomic replace
    shutil.move(str(merged_file), str(jsonl_file))
    updates_file.unlink()
    logger.info("Merged %d updates into %s", merge_count, jsonl_file.name)
    return merge_count


def process_intermediate_jsonl(
    intermediate_dir: str = "generated/intermediate",
    config_path: str = "config.yaml",
    dry_run: bool = False,
    max_samples: Optional[int] = None,
    merge_only: bool = False,
) -> Dict[str, int]:
    """
    Process all JSONL files in the intermediate directory.

    For each entry where full_text_audio_path is empty, None, or "",
    generate audio using voice cloning and append the update to a
    sidecar file. On completion (or with --merge-only), merge updates
    back into the original file.

    Uses append-only sidecar files (.updates.jsonl) for crash-safe
    resumability — if the process is interrupted, simply re-run and
    it will skip already-completed entries.

    Args:
        intermediate_dir: Path to the intermediate directory containing JSONL files
        config_path: Path to the config YAML file
        dry_run: If True, only report what would be done without making changes
        max_samples: Maximum number of samples to process from each file (None = unlimited)
        merge_only: If True, only merge existing sidecar files without generating new audio

    Returns:
        Dictionary with processing statistics:
        - total: Total entries processed
        - updated: Entries that were updated with new audio paths
        - skipped: Entries that already had audio paths
        - errors: Entries that had errors during processing
        - resumed: Entries restored from a previous run's sidecar

    """
    stats = {
        "total": 0,
        "updated": 0,
        "skipped": 0,
        "errors": 0,
        "resumed": 0,
    }

    # Get intermediate directory path
    intermediate_path = Path(intermediate_dir)
    if not intermediate_path.exists():
        logger.error("Intermediate directory does not exist: %s", intermediate_dir)
        return stats

    # Find all JSONL files (exclude sidecar and merged files)
    jsonl_files = [
        f for f in intermediate_path.glob("*.jsonl")
        if not f.name.endswith(".updates.jsonl") and not f.name.endswith(".merged.jsonl")
    ]
    if not jsonl_files:
        logger.warning("No JSONL files found in %s", intermediate_dir)
        return stats

    logger.info("Found %d JSONL files to process", len(jsonl_files))

    # If merge-only, just merge and return
    if merge_only:
        for jsonl_file in jsonl_files:
            updates_file = jsonl_file.with_suffix(".updates.jsonl")
            if updates_file.exists():
                merged = _merge_sidecar(jsonl_file, updates_file)
                stats["updated"] += merged
        return stats

    # Load config and initialize audio generator
    config = load_config(config_path)
    audio_gen = AudioGenerator(config=config.raw, output_dir=config.paths.get("audio_dir"))

    for jsonl_file in jsonl_files:
        logger.info("Processing: %s", jsonl_file.name)

        updates_file = jsonl_file.with_suffix(".updates.jsonl")

        # Load any previously completed updates (for resumability)
        completed = _load_completed_updates(updates_file)
        if completed:
            logger.info("Resuming: found %d previously completed updates", len(completed))
            stats["resumed"] += len(completed)

        samples_processed = 0

        sidecar = None
        if not dry_run:
            sidecar = open(updates_file, "a", encoding="utf-8")

        try:
            with open(jsonl_file, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    # Check if we've reached max_samples limit
                    if max_samples is not None and samples_processed >= max_samples:
                        break

                    line = line.strip()
                    if not line:
                        continue

                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError as e:
                        logger.warning("Failed to parse JSON at line %d: %s", line_num, e)
                        stats["errors"] += 1
                        continue

                    stats["total"] += 1
                    samples_processed += 1

                    # Skip if already completed in a previous run
                    if line_num in completed:
                        stats["skipped"] += 1
                        continue

                    # Check if full_text_audio_path is already present
                    audio_path = entry.get("full_text_audio_path")
                    if audio_path and audio_path.strip():
                        stats["skipped"] += 1
                        continue

                    # Need to generate audio
                    logger.info("Line %d: Generating audio for text: %s...", line_num, entry.get('text', '')[:50])

                    if dry_run:
                        logger.info("[DRY RUN] Would generate audio for line %d", line_num)
                        continue

                    try:
                        text_sample = TextSample(
                            language_1=entry.get("language_1", ""),
                            language_2=entry.get("language_2", "en"),
                            text=entry.get("text", ""),
                            named_entity=entry.get("named_entity", ""),
                            entity_category=entry.get("entity_category", ""),
                        )

                        language_pair = LanguagePair(
                            main_lang=entry.get("language_1", "en"),
                            entity_lang=entry.get("language_2", "en"),
                            main_lang_name=config.languages['language_names'][entry.get("language_1", "en")],
                            entity_lang_name=config.languages['language_names'][entry.get("language_2", "en")],
                        )
                        phoneme = entry.get("phoneme", {}).get("ipa", "")
                        entity_type = entry.get("entity_category", "")
                        target_language = entry.get("language_1", "en")

                        audio_results = _generate_audio_with_cloning(
                            audio_gen=audio_gen,
                            text_sample=text_sample,
                            language_pair=language_pair,
                            entity_type=entity_type,
                            config=config,
                            target_language=target_language,
                            phoneme=phoneme,
                        )

                        new_audio_path = audio_results.get("full_text_audio")

                        if new_audio_path:
                            entry["full_text_audio_path"] = new_audio_path
                            # Write to sidecar with line_id for tracking
                            sidecar_entry = {**entry, "__line_id": line_num}
                            sidecar.write(json.dumps(sidecar_entry, ensure_ascii=False) + "\n")
                            sidecar.flush()  # flush after each write for crash safety
                            logger.info("Generated audio: %s", new_audio_path)
                            stats["updated"] += 1
                        else:
                            logger.warning("Audio generation returned no path for line %d", line_num)
                            stats["errors"] += 1

                    except Exception as e:
                        logger.error("Error generating audio for line %d: %s", line_num, e)
                        stats["errors"] += 1

        finally:
            if sidecar:
                sidecar.close()

        # Merge sidecar into original file after processing is complete
        if not dry_run and updates_file.exists():
            _merge_sidecar(jsonl_file, updates_file)

    logger.info("=" * 50)
    logger.info("Processing complete:")
    logger.info("  Total entries: %d", stats['total'])
    logger.info("  Updated:       %d", stats['updated'])
    logger.info("  Skipped:       %d", stats['skipped'])
    logger.info("  Resumed:       %d", stats['resumed'])
    logger.info("  Errors:        %d", stats['errors'])

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Process intermediate JSONL files and generate missing audio using voice cloning"
    )
    parser.add_argument(
        "--intermediate-dir",
        type=str,
        default="generated/intermediate",
        help="Path to the intermediate directory containing JSONL files",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to the config YAML file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report what would be done without making changes",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to process from each file (default: unlimited)",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Only merge existing sidecar update files without generating new audio",
    )

    args = parser.parse_args()

    process_intermediate_jsonl(
        intermediate_dir=args.intermediate_dir,
        config_path=args.config,
        dry_run=args.dry_run,
        max_samples=args.max_samples,
        merge_only=args.merge_only,
    )


if __name__ == "__main__":
    main()
