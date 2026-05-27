"""
Shared utility functions.
"""

import json
import logging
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