#!/usr/bin/env python3
"""
Build cached entity bias lists of fixed sizes for the retrieval-bias decoding
experiment.

Each output is a JSONL of unique entities in the schema that
``speechllm/retrieval/build_sonar_index.py`` consumes directly
(``named_entity`` / ``phoneme.ipa`` / ``entity_category``), so a list can be
turned straight into a SONAR FAISS bias index with no further massaging.

The test-set named entities are always included in full (we decode for the test
set), then each list is padded up to its target size by drawing, in order, from
the validation entities, the train entities, and finally the cleaned English
entity pool (``cleaned_entities.jsonl``). Because the same ordered, de-duplicated pool is
sliced for every size, the lists are nested supersets (5k subset of 10k subset
of 30k subset of 50k) and every list contains all test entities.

Usage:
    python -m speechllm.evaluation.build_bias_lists \
        --split-root /home/vscode/speech-data-gen/data/split \
        --english-entities /home/vscode/speech-data-gen/data/cleaned/cleaned_entities.jsonl \
        --sizes 5000 10000 30000 50000
"""
import argparse
import glob
import json
import logging
import os
from typing import Dict, Iterator, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_bias_lists")

# Priority order in which tiers are merged into the pool. Earlier tiers win on
# de-duplication, so the test core is always retained in full and appears first.
TIERS = ["test", "val", "train", "english"]


def _record(name: str, phonemes: str, etype: str) -> Dict:
    """One entity in the schema build_sonar_index expects."""
    return {
        "named_entity": name,
        "phoneme": {"ipa": phonemes or ""},
        "entity_category": etype or "UNKNOWN",
    }


def _iter_test(test_dir: str) -> Iterator[Dict]:
    """Test named entities from split/test/*.jsonl (named_entity/phoneme/category)."""
    for path in sorted(glob.glob(os.path.join(test_dir, "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                name = r.get("named_entity")
                if not name:
                    continue
                ph = r.get("phoneme") or {}
                ipa = ph.get("ipa", "") if isinstance(ph, dict) else ""
                yield _record(name, ipa, r.get("entity_category", "UNKNOWN"))


def _iter_cache_meta(meta_path: str) -> Iterator[Dict]:
    """Cached entities from an embedding_cache meta.json (name/phonemes/type)."""
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    for e in meta.get("entities", []):
        name = e.get("name")
        if not name:
            continue
        yield _record(name, e.get("phonemes", ""), e.get("type", "UNKNOWN"))


def _iter_english(path: str) -> Iterator[Dict]:
    """English entity pool from named_entities.jsonl (entity/entity_type, no phonemes)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            name = r.get("entity")
            if not name:
                continue
            yield _record(name, "", r.get("entity_type", "UNKNOWN"))


def build_pool(sources: Dict[str, Iterator[Dict]]) -> Tuple[List[Dict], List[str]]:
    """Merge tier iterators in priority order, de-duplicating by casefolded name.

    Returns the ordered unique records and a parallel list naming the tier each
    record first appeared in (used for the manifest breakdown).
    """
    pool: List[Dict] = []
    tier_of: List[str] = []
    seen = set()
    for tier in TIERS:
        it = sources.get(tier)
        if it is None:
            continue
        added = 0
        for rec in it:
            key = rec["named_entity"].strip().casefold()
            if not key or key in seen:
                continue
            seen.add(key)
            pool.append(rec)
            tier_of.append(tier)
            added += 1
        logger.info("tier %s: +%d unique (pool now %d)", tier, added, len(pool))
    return pool, tier_of


def _size_label(n: int) -> str:
    return f"{n // 1000}k" if n % 1000 == 0 else str(n)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build fixed-size entity bias lists")
    ap.add_argument("--split-root", default="/home/vscode/speech-data-gen/data/split")
    ap.add_argument(
        "--english-entities",
        default="/home/vscode/speech-data-gen/data/cleaned/cleaned_entities.jsonl",
        help="JSONL English entity pool (field 'entity') used to pad beyond test+val+train",
    )
    ap.add_argument("--out-dir", default=None, help="default: <split-root>/bias_lists")
    ap.add_argument("--sizes", type=int, nargs="+", default=[5000, 10000, 30000, 50000])
    args = ap.parse_args()

    split_root = args.split_root
    out_dir = args.out_dir or os.path.join(split_root, "bias_lists")
    os.makedirs(out_dir, exist_ok=True)

    sources = {
        "test": _iter_test(os.path.join(split_root, "test")),
        "val": _iter_cache_meta(os.path.join(split_root, "embedding_cache", "val", "meta.json")),
        "train": _iter_cache_meta(os.path.join(split_root, "embedding_cache", "train", "meta.json")),
        "english": _iter_english(args.english_entities),
    }
    pool, tier_of = build_pool(sources)
    n_test = sum(1 for t in tier_of if t == "test")
    logger.info("pool size = %d (test core = %d)", len(pool), n_test)

    sizes = sorted(set(args.sizes))
    if max(sizes) > len(pool):
        raise SystemExit(
            f"Largest requested size {max(sizes)} exceeds available pool {len(pool)}. "
            f"Add more entities (e.g. a larger --english-entities) or lower the size."
        )

    manifest = {"pool_size": len(pool), "test_core": n_test, "lists": {}}
    for n in sizes:
        sliced = pool[:n]
        tiers = tier_of[:n]
        breakdown = {t: tiers.count(t) for t in TIERS}
        # The test core is the first tier, and every requested size >= n_test, so
        # all test entities are always present. Guard it explicitly.
        assert breakdown["test"] == n_test, "test core not fully included in bias list"
        label = _size_label(n)
        out_path = os.path.join(out_dir, f"bias_list_{label}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in sliced:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        manifest["lists"][label] = {"size": n, "path": out_path, "breakdown": breakdown}
        logger.info("wrote %s: %d entities %s", out_path, n, breakdown)

    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    logger.info("wrote manifest %s", manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
