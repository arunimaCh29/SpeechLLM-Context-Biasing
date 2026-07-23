#!/usr/bin/env python3
"""
Build cached entity bias lists of fixed sizes for the retrieval-bias decoding
experiment using multilingual entity sources (de, es, fr, it), an always-present
English test core, and an English fill pool.

Assembly order (this is what makes the lists balanced):
  1. test        -- all unique test entities, always fully included, at the front.
  2. multilingual -- de/es/fr/it interleaved ROUND-ROBIN so every prefix holds
                     equal proportions of each language. When one language runs
                     out it drops out and the remaining languages keep cycling
                     equally (graceful spillover).
  3. english      -- named_entities.jsonl, appended in bulk ONLY after every
                     multilingual entity has been placed.

Because every list is `test + prefix(pool)`, the lists are nested supersets
(5k ⊂ 10k ⊂ max) and each one contains all test entities and balanced
multilingual proportions. A ``base`` list (the test core only, no padding) is
always written alongside the sized lists.

De-duplication is global by casefolded name; priority for a shared name follows
the assembly order (test > de > es > fr > it > english).

Output schema matches what build_sonar_index.py consumes directly:
  named_entity / phoneme.ipa / entity_category

Usage:
    python -m speechllm.evaluation.build_multilingual_bias_lists \\
        --split-root /home/vscode/speech-data-gen/data/split \\
        --entities-dir /home/vscode/speech-data-gen/data/entities_new \\
        --languages de es fr it \\
        --sizes 5000 10000 max
"""
import argparse
import glob
import json
import logging
import os
from typing import Dict, Iterator, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_multilingual_bias_lists")

TEST_TIER = "test"
ENGLISH_TIER = "en"
# entities_<lang>.jsonl lives in --entities-dir for each balanced language.
LANG_FILE_TMPL = "entities_{lang}.jsonl"
# English fill pool (schema: entity / entity_type), appended after multilingual.
ENGLISH_FILE = "named_entities.jsonl"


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


def _iter_entities(path: str) -> Iterator[Dict]:
    """Entity pool file (entities_*.jsonl / named_entities.jsonl): entity / entity_type."""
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


def _dedup_bucket(it: Iterator[Dict], seen: set) -> List[Dict]:
    """Collect unique-by-casefolded-name records from ``it``, updating ``seen``."""
    bucket: List[Dict] = []
    for rec in it:
        key = rec["named_entity"].strip().casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        bucket.append(rec)
    return bucket


def build_pool(
    test_iter: Iterator[Dict],
    multiling_iters: Dict[str, Iterator[Dict]],
    lang_order: List[str],
    english_iter: Optional[Iterator[Dict]],
) -> Tuple[List[Dict], List[str]]:
    """Assemble the balanced pool: test -> round-robin multilingual -> english."""
    pool: List[Dict] = []
    tier_of: List[str] = []
    seen: set = set()

    # 1) test core -- fully included, at the front.
    test_bucket = _dedup_bucket(test_iter, seen)
    pool.extend(test_bucket)
    tier_of.extend([TEST_TIER] * len(test_bucket))
    logger.info("tier test: +%d unique (pool now %d)", len(test_bucket), len(pool))

    # 2) multilingual -- deduped per-language buckets (priority = lang_order),
    #    then round-robin interleave with graceful spillover.
    buckets: Dict[str, List[Dict]] = {}
    for lang in lang_order:
        it = multiling_iters.get(lang)
        if it is None:
            continue
        buckets[lang] = _dedup_bucket(it, seen)
        logger.info("tier %s: %d unique", lang, len(buckets[lang]))

    idx = {lang: 0 for lang in buckets}
    active = [lang for lang in lang_order if buckets.get(lang)]
    ml_added = 0
    while active:
        still: List[str] = []
        for lang in active:  # one entity per active language per round
            i = idx[lang]
            pool.append(buckets[lang][i])
            tier_of.append(lang)
            idx[lang] += 1
            ml_added += 1
            if idx[lang] < len(buckets[lang]):
                still.append(lang)
        # preserve lang_order among the languages that still have supply
        active = [lang for lang in lang_order if lang in still]
    logger.info("multilingual (balanced): +%d (pool now %d)", ml_added, len(pool))

    # 3) english -- appended only after all multilingual entities are placed.
    if english_iter is not None:
        eng_bucket = _dedup_bucket(english_iter, seen)
        pool.extend(eng_bucket)
        tier_of.extend([ENGLISH_TIER] * len(eng_bucket))
        logger.info("tier english: +%d unique (pool now %d)", len(eng_bucket), len(pool))

    return pool, tier_of


def _size_label(n: int) -> str:
    return f"{n // 1000}k" if n % 1000 == 0 else str(n)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build multilingual fixed-size entity bias lists")
    ap.add_argument("--split-root", default="/home/vscode/speech-data-gen/data/split")
    ap.add_argument(
        "--entities-dir",
        default="/home/vscode/speech-data-gen/data/entities_new",
        help="Directory with entities_<lang>.jsonl and named_entities.jsonl",
    )
    ap.add_argument("--out-dir", default="/home/vscode/speech-data-gen/data/split/bias_lists_multilingual_full_final", help="default: <split-root>/bias_lists_multilingual_full")
    ap.add_argument(
        "--languages",
        nargs="+",
        default=["de", "es", "fr", "it"],
        help="Multilingual languages to balance (round-robin). Order sets dedup priority.",
    )
    ap.add_argument(
        "--english-file",
        default=ENGLISH_FILE,
        help="English fill pool appended after multilingual; set to 'none' to skip.",
    )
    ap.add_argument(
        "--sizes",
        nargs="+",
        default=["5000", "10000", "30000", "50000", "80000", "100000", "150000", "200000", "300000", "400000","500000", "600000"],
        help="Target list sizes. Use 'max' to include the full pool.",
    )
    args = ap.parse_args()

    split_root = args.split_root
    entities_dir = args.entities_dir
    out_dir = args.out_dir or os.path.join(split_root, "bias_lists_multilingual")
    os.makedirs(out_dir, exist_ok=True)

    test_iter = _iter_test(split_root) #_iter_test(os.path.join(split_root, "test"))

    multiling_iters: Dict[str, Iterator[Dict]] = {}
    for lang in args.languages:
        path = os.path.join(entities_dir, LANG_FILE_TMPL.format(lang=lang))
        if os.path.exists(path):
            multiling_iters[lang] = _iter_entities(path)
        else:
            logger.warning("missing entity file for %s: %s", lang, path)

    english_iter: Optional[Iterator[Dict]] = None
    if args.english_file and args.english_file.lower() != "none":
        eng_path = os.path.join(entities_dir, args.english_file)
        if os.path.exists(eng_path):
            english_iter = _iter_entities(eng_path)
        else:
            logger.warning("missing english fill pool: %s", eng_path)

    tiers = [TEST_TIER] + list(args.languages) + [ENGLISH_TIER]
    pool, tier_of = build_pool(test_iter, multiling_iters, list(args.languages), english_iter)
    n_test = sum(1 for t in tier_of if t == TEST_TIER)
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

    # Validate (skip oversize requests rather than aborting the whole run)
    kept: List[int] = []
    for n in resolved:
        if n < n_test:
            raise SystemExit(
                f"Requested size {n} is smaller than the test core ({n_test}). "
                "All test entities must fit in every list."
            )
        if n > len(pool):
            logger.warning("skipping size %d: exceeds available pool (%d)", n, len(pool))
            continue
        kept.append(n)

    manifest = {"pool_size": len(pool), "test_core": n_test, "lists": {}}
    targets = [("base", n_test)] + [(_size_label(n), n) for n in kept]
    for label, n in targets:
        sliced = pool[:n]
        tiers_slice = tier_of[:n]
        breakdown = {t: tiers_slice.count(t) for t in tiers}
        assert breakdown[TEST_TIER] == n_test, "test core not fully included"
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
