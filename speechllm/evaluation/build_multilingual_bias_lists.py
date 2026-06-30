#!/usr/bin/env python3
"""
Build cached entity bias lists of fixed sizes for the retrieval-bias decoding
experiment using multilingual entity sources (de, es, fr) and the English pool.

Tier priority (earlier tiers win de-dup and fill first):
  test → de → es → fr → english

Lists are nested supersets: 5k ⊂ 10k ⊂ max, and every list contains all test entities.

Output schema matches what build_sonar_index.py consumes directly:
  named_entity / phoneme.ipa / entity_category

Usage:
    python -m speechllm.evaluation.build_multilingual_bias_lists \\
        --split-root /home/vscode/speech-data-gen/data/split \\
        --entities-dir /home/vscode/speech-data-gen/data/entities \\
        --sizes 5000 10000 max
"""
import argparse
import glob
import json
import logging
import os
from typing import Dict, Iterator, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_multilingual_bias_lists")

TIERS = ["test", "de", "es", "fr"]

LANG_FILES = {
    "de": "entities_de.jsonl",
    "es": "entities_es.jsonl",
    "fr": "entities_fr.jsonl",
}


def _record(name: str, phonemes: str, etype: str) -> Dict:
    return {
        "named_entity": name,
        "phoneme": {"ipa": phonemes or ""},
        "entity_category": etype or "UNKNOWN",
    }


def _iter_test(test_dir: str) -> Iterator[Dict]:
    """Test named entities from split/test/*.jsonl (de_en, es_en, fr_en, it_en)."""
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


def _iter_lang_entities(path: str) -> Iterator[Dict]:
    """Multilingual entity pool (entities_de/es/fr.jsonl): entity / entity_type / language."""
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
    """Merge tier iterators in priority order, de-duplicating by casefolded name."""
    pool: List[Dict] = []
    tier_of: List[str] = []
    seen: set = set()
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
    ap = argparse.ArgumentParser(description="Build multilingual fixed-size entity bias lists")
    ap.add_argument("--split-root", default="/home/vscode/speech-data-gen/data/split")
    ap.add_argument(
        "--entities-dir",
        default="/home/vscode/speech-data-gen/data/entities",
        help="Directory containing entities_de.jsonl, entities_es.jsonl, entities_fr.jsonl, named_entities.jsonl",
    )
    ap.add_argument("--out-dir", default=None, help="default: <split-root>/bias_lists_multilingual")
    ap.add_argument(
        "--sizes",
        nargs="+",
        default=["5000", "10000", "max"],
        help="Target list sizes. Use 'max' to include the full pool.",
    )
    args = ap.parse_args()

    split_root = args.split_root
    entities_dir = args.entities_dir
    out_dir = args.out_dir or os.path.join(split_root, "bias_lists_multilingual")
    os.makedirs(out_dir, exist_ok=True)

    sources: Dict[str, Iterator[Dict]] = {
        "test": _iter_test(os.path.join(split_root, "test"))
    }
    for lang, filename in LANG_FILES.items():
        path = os.path.join(entities_dir, filename)
        if os.path.exists(path):
            sources[lang] = _iter_lang_entities(path)
        else:
            logger.warning("missing entity file for %s: %s", lang, path)

    pool, tier_of = build_pool(sources)
    n_test = sum(1 for t in tier_of if t == "test")
    logger.info("pool size = %d (test core = %d)", len(pool), n_test)

    # Resolve sizes: integers + "max" → deduplicated and sorted with max last
    resolved: List[int] = []
    include_max = False
    for s in args.sizes:
        if str(s).lower() == "max":
            include_max = True
        else:
            resolved.append(int(s))
    resolved = sorted(set(resolved))
    if include_max:
        resolved.append(len(pool))

    # Validate
    for n in resolved:
        if n < n_test:
            raise SystemExit(
                f"Requested size {n} is smaller than the test core ({n_test}). "
                "All test entities must fit in every list."
            )
        if n > len(pool):
            raise SystemExit(
                f"Requested size {n} exceeds available pool ({len(pool)}). "
                "Lower the size or add more entity sources."
            )

    manifest = {"pool_size": len(pool), "test_core": n_test, "lists": {}}
    for n in resolved:
        sliced = pool[:n]
        tiers = tier_of[:n]
        breakdown = {t: tiers.count(t) for t in TIERS}
        assert breakdown["test"] == n_test, "test core not fully included"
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
