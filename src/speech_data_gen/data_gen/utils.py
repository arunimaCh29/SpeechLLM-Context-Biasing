"""
Shared utility functions.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel

from speech_data_gen.logger import get_logger

logger = get_logger(__name__, "utils.log")


def write_jsonl(data: List[Dict[str, Any]], path: str) -> None:
    """Write a list of dicts (or Pydantic model dicts) as JSONL."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in data:
            if isinstance(row, BaseModel):
                fh.write(row.model_dump_json() + "\n")
            else:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    logger.info("Wrote %d records to %s", len(data), path)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    logger.info("Read %d records from %s", len(records), path)
    return records


def generate_run_id() -> str:
    return datetime.now().strftime("run_%Y%m%d_%H%M%S")


def split_results_by_language(
    results: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    by_lang: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        lang = r.get("language_1", "unknown")
        by_lang.setdefault(lang, []).append(r)
    return by_lang


def combine_intermediate_by_language(
    config: Any,
    sample_ids: List[str] | None = None,
    run_id: str | None = None,
) -> Dict[str, int]:
    """Stream intermediate files into a combined dataset + per-language files.

    When `sample_ids` is omitted or empty, all *.json files in the intermediate
    directory are included. Language is read from the record's ``language_1``
    field; the filename stem prefix is used as a fallback when that field is absent.

    When `run_id` is omitted, the current timestamp is used.

    Returns a {language: record_count} map for the run summary.
    """
    from collections import defaultdict

    if run_id is None:
        run_id = generate_run_id()

    inter_dir = Path(
        config.paths.get("intermediate_dir", "data/generated/intermediate")
    )
    output_dir = Path(config.paths["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = config.paths["output_dataset"]
    Path(combined_path).parent.mkdir(parents=True, exist_ok=True)

    if sample_ids:
        file_iter = ((inter_dir / f"{sid}.json", sid) for sid in sample_ids)
    else:
        logger.info("No sample_ids provided; scanning all files in %s", inter_dir)
        file_iter = ((p, p.stem) for p in sorted(inter_dir.glob("*.json")))

    lang_handles: Dict[str, Any] = {}
    counts: Dict[str, int] = defaultdict(int)
    total = 0
    missing = 0

    try:
        with open(combined_path, "a", encoding="utf-8") as combined_fh:
            for fpath, stem in file_iter:
                if not fpath.exists():
                    missing += 1
                    logger.warning("Intermediate file missing, skipping: %s", fpath)
                    continue
                with open(fpath, "r", encoding="utf-8") as fh:
                    record = json.load(fh)
                line = json.dumps(record, ensure_ascii=False, default=str)

                combined_fh.write(line + "\n")

                lang = record.get("language_1") or stem.split("_")[0]
                handle = lang_handles.get(lang)
                if handle is None:
                    lang_path = output_dir / f"{lang}_en_dataset_{run_id}.jsonl"
                    handle = open(lang_path, "a", encoding="utf-8")
                    lang_handles[lang] = handle
                handle.write(line + "\n")

                counts[lang] += 1
                total += 1
    finally:
        for handle in lang_handles.values():
            handle.close()

    logger.info(
        "Combined %d records into %s across %d languages (%d missing files).",
        total,
        combined_path,
        len(counts),
        missing,
    )
    return dict(counts)
