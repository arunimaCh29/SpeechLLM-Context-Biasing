
import json
import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from speech_data_gen.config.config_loader import load_config
from speech_data_gen.data_gen.audio_generator import AudioGenerator
from speech_data_gen.data_gen.language_pair import LanguagePair
from speech_data_gen.data_gen.text_sample import TextSample
from speech_data_gen.data_gen.worker import _generate_audio_with_cloning
from speech_data_gen.logger import get_logger

logger = get_logger(__name__, "process_intermediate_audio.log")


def _write_json_atomic(path: Path, data: dict) -> None:
    """Write ``data`` to ``path`` atomically (temp file + replace)."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _build_audio_generators(config) -> List[AudioGenerator]:
    """
    Build one AudioGenerator per configured TTS endpoint.

    Endpoints are read from ``tts_server.base_urls`` (a list); falls back to
    the single ``tts_server.base_url`` if that list is absent. Parallelism
    comes from fanning out across these endpoints, since a single vLLM
    qwen3-tts instance does not handle concurrent requests.
    """
    tts_cfg = config.tts_server or {}
    base_urls = tts_cfg.get("base_urls") or [tts_cfg.get("base_url")]
    base_urls = [u for u in base_urls if u]
    if not base_urls:
        raise ValueError("No TTS endpoint configured (tts_server.base_urls / base_url)")

    generators = []
    for url in base_urls:
        gen = AudioGenerator(config=config.raw, output_dir=config.paths.get("audio_dir"))
        gen.api_base = url
        generators.append(gen)

    logger.info("Initialized %d TTS endpoint(s): %s", len(generators), base_urls)
    return generators


def _process_one(json_file: Path, audio_gen: AudioGenerator, config) -> str:
    """
    Generate any missing audio for a single JSON file and save it in place.

    Returns one of: "updated", "skipped", "errors".
    """
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            entry = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Failed to read %s: %s", json_file.name, e)
        return "errors"

    # Skip only if both audio paths are already present
    full_text_path = entry.get("full_text_audio_path")
    entity_path = entry.get("named_entity_audio_path")
    has_full_text = bool(full_text_path and full_text_path.strip())
    has_entity = bool(entity_path and entity_path.strip())
    if has_full_text and has_entity:
        return "skipped"

    logger.info("%s: Generating audio for text: %s...", json_file.name, entry.get("text", "")[:50])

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

        new_full_text = audio_results.get("full_text_audio")
        new_entity = audio_results.get("named_entity_audio")

        updated = False
        if not has_full_text and new_full_text:
            entry["full_text_audio_path"] = new_full_text
            logger.info("Generated full-text audio: %s", new_full_text)
            updated = True
        if not has_entity and new_entity:
            entry["named_entity_audio_path"] = new_entity
            logger.info("Generated entity audio: %s", new_entity)
            updated = True

        if updated:
            _write_json_atomic(json_file, entry)
            return "updated"

        logger.warning("Audio generation returned no path for %s", json_file.name)
        return "errors"

    except Exception as e:
        logger.error("Error generating audio for %s: %s", json_file.name, e)
        return "errors"


def process_intermediate_json(
    intermediate_dir: str = "generated/intermediate",
    config_path: str = "config.yaml",
    dry_run: bool = False,
    max_samples: Optional[int] = None,
    workers: int = 8,
) -> Dict[str, int]:
    """
    Process all per-sample JSON files in the intermediate directory.

    For each ``*.json`` file missing ``full_text_audio_path`` and/or
    ``named_entity_audio_path`` (empty, None, or ""), generate audio using
    voice cloning, write the resulting path(s) back into the entry, and save
    the file in place (same filename).

    Work is fanned out across ``workers`` threads, with each file dispatched
    round-robin to one of the configured TTS endpoints (tts_server.base_urls).
    The work is network-bound (HTTP calls to remote TTS servers), so threads
    overlap cleanly; files are independent and skip-if-present, so an
    interrupted run can simply be re-run.

    Args:
        intermediate_dir: Path to the intermediate directory containing JSON files
        config_path: Path to the config YAML file
        dry_run: If True, only report what would be done without making changes
        max_samples: Maximum number of files to process (None = unlimited)
        workers: Number of concurrent worker threads

    Returns:
        Dictionary with processing statistics:
        - total: Total JSON files seen
        - updated: Files that were updated with a new audio path
        - skipped: Files that already had both audio paths
        - errors: Files that had errors during processing
    """
    stats = {
        "total": 0,
        "updated": 0,
        "skipped": 0,
        "errors": 0,
    }

    intermediate_path = Path(intermediate_dir)
    if not intermediate_path.exists():
        logger.error("Intermediate directory does not exist: %s", intermediate_dir)
        return stats

    json_files = sorted(intermediate_path.glob("*.json"))
    if max_samples is not None:
        json_files = json_files[:max_samples]
    if not json_files:
        logger.warning("No JSON files found in %s", intermediate_dir)
        return stats

    stats["total"] = len(json_files)
    logger.info("Found %d JSON files to process", len(json_files))

    if dry_run:
        for json_file in json_files:
            logger.info("[DRY RUN] Would generate audio for %s", json_file.name)
        return stats

    # Load config and build one audio generator per TTS endpoint
    config = load_config(config_path)
    generators = _build_audio_generators(config)

    logger.info("Dispatching %d files across %d workers", len(json_files), workers)


    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _process_one, json_file, generators[i % len(generators)], config
            ): json_file
            for i, json_file in enumerate(json_files)
        }
        for future in as_completed(futures):
            result = future.result()
            stats[result] += 1

    logger.info("=" * 50)
    logger.info("Processing complete:")
    logger.info("  Total files: %d", stats['total'])
    logger.info("  Updated:     %d", stats['updated'])
    logger.info("  Skipped:     %d", stats['skipped'])
    logger.info("  Errors:      %d", stats['errors'])

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Process intermediate JSON files and generate missing audio using voice cloning"
    )
    parser.add_argument(
        "--intermediate-dir",
        type=str,
        default="generated/intermediate",
        help="Path to the intermediate directory containing JSON files",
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
        help="Maximum number of files to process (default: unlimited)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of concurrent worker threads (default: 8)",
    )

    args = parser.parse_args()

    process_intermediate_json(
        intermediate_dir=args.intermediate_dir,
        config_path=args.config,
        dry_run=args.dry_run,
        max_samples=args.max_samples,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
