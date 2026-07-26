#!/usr/bin/env python3
"""
Regenerate TTS audio for a dataset split with a different TTS model.

Reads the combined per-language JSONL files of a split (e.g.
``data/split_voxtral/test/{de_en,es_en,fr_en,it_en}.jsonl``), synthesises any
audio whose path is missing/blank using the currently configured TTS model, and
writes the resulting paths back into each record **in place**.

Records whose ``full_text_audio_path`` and ``named_entity_audio_path`` are both
already populated are skipped, so the run is resumable: clear the paths first
(``clear_audio_paths --all``) to force a full regeneration, then re-run this
script to fill only what is still missing.

Audio is written to ``--out-audio-dir`` (default: ``tts_server.speech_samples_dir``
from the config), so an existing split's audio is never overwritten. Parallelism
comes from fanning out across the configured TTS endpoints
(``tts_server.base_urls`` / ``base_url``).

Usage
-----
    python -m speech_data_gen.scripts.regen_split_audio \
        --config src/speech_data_gen/config/config.yaml \
        --split-dir data/split_voxtral/test \
        --out-audio-dir data/audio_trial_voxtral \
        --workers 8
"""

import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

from speech_data_gen.config.config_loader import load_config
from speech_data_gen.data_gen.audio_generator import AudioGenerator
from speech_data_gen.data_gen.language_pair import LanguagePair
from speech_data_gen.data_gen.text_sample import TextSample
from speech_data_gen.data_gen.utils import read_jsonl, write_jsonl
from speech_data_gen.data_gen.worker import _generate_audio_with_cloning
from speech_data_gen.logger import get_logger

logger = get_logger(__name__, "regen_split_audio.log")


def _build_audio_generators(config, output_dir: str) -> List[AudioGenerator]:
    """Build one AudioGenerator per configured TTS endpoint, all writing to
    ``output_dir``. A single vLLM TTS instance does not handle concurrent
    requests, so parallelism comes from fanning out across endpoints."""
    tts_cfg = config.tts_server or {}
    base_urls = tts_cfg.get("base_urls") or [tts_cfg.get("base_url")]
    base_urls = [u for u in base_urls if u]
    if not base_urls:
        raise ValueError("No TTS endpoint configured (tts_server.base_urls / base_url)")

    generators = []
    for url in base_urls:
        gen = AudioGenerator(config=config.raw, output_dir=output_dir)
        gen.api_base = url
        generators.append(gen)

    logger.info(
        "Initialized %d TTS endpoint(s) -> %s: %s",
        len(generators),
        output_dir,
        base_urls,
    )
    return generators


def _process_record(record: dict, audio_gen: AudioGenerator, config) -> str:
    """Fill missing audio for a single JSONL record in place.

    Returns one of: "updated", "skipped", "errors".
    """
    full_path = record.get("full_text_audio_path")
    entity_path = record.get("named_entity_audio_path")
    has_full = bool(full_path and str(full_path).strip())
    has_entity = bool(entity_path and str(entity_path).strip())
    if has_full and has_entity:
        return "skipped"

    try:
        text_sample = TextSample(
            language_1=record.get("language_1", ""),
            language_2=record.get("language_2", "en"),
            text=record.get("text", ""),
            named_entity=record.get("named_entity", ""),
            entity_category=record.get("entity_category", ""),
        )
        language_pair = LanguagePair(
            main_lang=record.get("language_1", "en"),
            entity_lang=record.get("language_2", "en"),
            main_lang_name=config.languages["language_names"][
                record.get("language_1", "en")
            ],
            entity_lang_name=config.languages["language_names"][
                record.get("language_2", "en")
            ],
        )
        phoneme_field = record.get("phoneme", {})
        phoneme = phoneme_field.get("ipa", "") if isinstance(phoneme_field, dict) else ""
        entity_type = record.get("entity_category", "")
        target_language = record.get("language_1", "en")

        audio_results = _generate_audio_with_cloning(
            audio_gen=audio_gen,
            text_sample=text_sample,
            language_pair=language_pair,
            entity_type=entity_type,
            config=config,
            target_language=target_language,
            phoneme=phoneme,
            generate_full_text=not has_full,
            generate_named_entity=not has_entity,
        )

        new_full = audio_results.get("full_text_audio")
        new_entity = audio_results.get("named_entity_audio")

        updated = False
        if not has_full and new_full:
            record["full_text_audio_path"] = new_full
            updated = True
        if not has_entity and new_entity:
            record["named_entity_audio_path"] = new_entity
            updated = True

        if updated:
            return "updated"

        logger.warning(
            "Audio generation returned no path for %s",
            record.get("sample_id", "<unknown>"),
        )
        return "errors"

    except Exception as exc:
        logger.error(
            "Error generating audio for %s: %s",
            record.get("sample_id", "<unknown>"),
            exc,
        )
        return "errors"


def _process_split_file(
    jsonl_path: Path,
    generators: List[AudioGenerator],
    config,
    workers: int,
    max_samples: Optional[int],
    checkpoint_every: int,
) -> Dict[str, int]:
    """Process one per-language JSONL file, rewriting it in place."""
    stats = {"total": 0, "updated": 0, "skipped": 0, "errors": 0}

    records = read_jsonl(str(jsonl_path))
    if max_samples is not None:
        records = records[:max_samples]
    stats["total"] = len(records)
    if not records:
        logger.warning("No records in %s", jsonl_path.name)
        return stats

    # Records are mutated in place; a lock guards the periodic checkpoint write.
    write_lock = threading.Lock()
    completed = 0

    def _checkpoint() -> None:
        # write_jsonl serialises the full in-memory list, so already-updated
        # records are persisted even if the process dies mid-file.
        write_jsonl(records, str(jsonl_path))

    logger.info(
        "%s: %d records across %d endpoint(s), %d workers",
        jsonl_path.name,
        len(records),
        len(generators),
        workers,
    )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _process_record, record, generators[i % len(generators)], config
            ): record
            for i, record in enumerate(records)
        }
        for future in as_completed(futures):
            stats[future.result()] += 1
            completed += 1
            if checkpoint_every and completed % checkpoint_every == 0:
                with write_lock:
                    _checkpoint()
                logger.info(
                    "%s: checkpoint at %d/%d (updated=%d, errors=%d)",
                    jsonl_path.name,
                    completed,
                    stats["total"],
                    stats["updated"],
                    stats["errors"],
                )

    with write_lock:
        _checkpoint()

    logger.info(
        "%s done: total=%d updated=%d skipped=%d errors=%d",
        jsonl_path.name,
        stats["total"],
        stats["updated"],
        stats["skipped"],
        stats["errors"],
    )
    return stats


def regen_split_audio(
    split_dir: str,
    config_path: str,
    out_audio_dir: Optional[str] = None,
    pairs: Optional[List[str]] = None,
    workers: int = 8,
    max_samples: Optional[int] = None,
    checkpoint_every: int = 500,
) -> Dict[str, int]:
    """Regenerate audio for every per-language JSONL file in ``split_dir``."""
    config = load_config(config_path)

    if not out_audio_dir:
        out_audio_dir = config.tts_server.get("speech_samples_dir") or "data/audio"
    Path(out_audio_dir).mkdir(parents=True, exist_ok=True)

    split_path = Path(split_dir)
    if not split_path.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    if pairs:
        jsonl_files = [split_path / f"{p}.jsonl" for p in pairs]
        missing = [str(p) for p in jsonl_files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Requested split files not found: {missing}")
    else:
        jsonl_files = sorted(split_path.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No JSONL files found in {split_dir}")

    generators = _build_audio_generators(config, out_audio_dir)

    logger.info(
        "Regenerating audio for %d split file(s) from %s into %s (model=%s)",
        len(jsonl_files),
        split_dir,
        out_audio_dir,
        config.tts_server.get("model"),
    )

    totals = {"total": 0, "updated": 0, "skipped": 0, "errors": 0}
    for jsonl_path in jsonl_files:
        file_stats = _process_split_file(
            jsonl_path, generators, config, workers, max_samples, checkpoint_every
        )
        for key, value in file_stats.items():
            totals[key] += value

    logger.info("=" * 50)
    logger.info("All files complete:")
    logger.info("  Total records: %d", totals["total"])
    logger.info("  Updated:       %d", totals["updated"])
    logger.info("  Skipped:       %d", totals["skipped"])
    logger.info("  Errors:        %d", totals["errors"])
    return totals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate split audio with the configured TTS model."
    )
    parser.add_argument(
        "--split-dir",
        default="data/split_voxtral/test",
        help="Directory of per-language JSONL files to regenerate audio for.",
    )
    parser.add_argument(
        "--config",
        default="src/speech_data_gen/config/config.yaml",
        help="Path to the config YAML file.",
    )
    parser.add_argument(
        "--out-audio-dir",
        default=None,
        help="Output audio directory (default: tts_server.speech_samples_dir "
        "from the config).",
    )
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="Optional subset of language pairs to process, e.g. de_en es_en "
        "(default: every *.jsonl in the split dir).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of concurrent worker threads (default: 8).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap records processed per file (default: unlimited).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=500,
        help="Rewrite the JSONL file after this many completed records "
        "(0 disables periodic checkpoints; default: 500).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    regen_split_audio(
        split_dir=args.split_dir,
        config_path=args.config,
        out_audio_dir=args.out_audio_dir,
        pairs=args.pairs,
        workers=args.workers,
        max_samples=args.max_samples,
        checkpoint_every=args.checkpoint_every,
    )


if __name__ == "__main__":
    main()
