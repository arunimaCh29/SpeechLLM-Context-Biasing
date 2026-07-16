#!/usr/bin/env python3
"""Evaluate whether retrieval favors one entity when an audio has several.

Each bias-retrieval log (``retrieval_log_bias_*.jsonl``) is written once per
*dataset row*, and an MSNER sentence with N named entities produces N dataset
rows sharing the same ``full_text_audio_path`` (see msner_to_samplemetadata.py).
Retrieval itself, however, runs once per *audio*: every row for a given audio
carries an identical ``retrieved_entities`` list (verified empirically -- 0/1455
audios in the mono 5k log disagree across their duplicate rows). So a sentence
with entities [A, B, C] is scored 3 times against the exact same top-k
candidates, once per entity.

That setup lets us separate two different questions:
  - entity-level accuracy: was *this specific* entity in the top-k?
  - audio-level "at least one" accuracy: was *any* of the audio's entities in
    the top-k?

If a projection head trained on single-entity audio ("mono") learns to encode
only one dominant entity per utterance, multi-entity audios should show a gap
between these two: a healthy "at least one" rate but a much lower per-entity
rate, concentrated on whichever entity occupies the first position (suffix
``_000``) in the sentence. Comparing "mono" against a head trained on
multi-entity audio ("full") tests whether that gap -- and the position-0 bias
specifically -- is an artifact of mono-entity training.

Usage
-----
  poetry run python -m speech_data_gen.scripts.evaluate_multientity_bias
  poetry run python -m speech_data_gen.scripts.evaluate_multientity_bias --sizes 5k 50k 600k
  poetry run python -m speech_data_gen.scripts.evaluate_multientity_bias --experiments mono full
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

MSNER_DIR = Path("/home/vscode/speech-data-gen/data/msner")
EXPERIMENTS = {
    "mono": MSNER_DIR / "bias_experiment_multilingual_full_mono",
    "full": MSNER_DIR / "bias_experiment_multilingual_full",
}
DEFAULT_OUTPUT = Path(
    "/home/vscode/speech-data-gen/evaluation_results/multientity_retrieval_bias.json"
)


def size_key(path: Path) -> int:
    m = re.search(r"retrieval_log_bias_(\d+)k\.jsonl$", path.name)
    return int(m.group(1)) if m else -1


def normalize_audio(path: str) -> str:
    return Path(path).name


def load_ground_truth() -> Dict[str, List[Tuple[str, str]]]:
    """audio filename -> ordered [(sample_id, entity_lower), ...], sentence order preserved."""
    audio_entities: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for dataset_file in sorted(MSNER_DIR.glob("*_en_dataset_msner.jsonl")):
        with open(dataset_file) as f:
            for line in f:
                row = json.loads(line)
                audio = normalize_audio(row["full_text_audio_path"])
                entity = row["named_entity"].strip().lower()
                audio_entities[audio].append((row["sample_id"], entity))
    return audio_entities


def load_retrieval_log(path: Path) -> Dict[str, List[str]]:
    """audio filename -> retrieved entity names (lowercased), deduped one log line per audio."""
    audio_retrieved: Dict[str, List[str]] = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            audio = normalize_audio(row["audio_path"])
            audio_retrieved[audio] = [
                e["name"].strip().lower() for e in row["retrieved_entities"]
            ]
    return audio_retrieved


def evaluate(
    audio_entities: Dict[str, List[Tuple[str, str]]],
    audio_retrieved: Dict[str, List[str]],
) -> dict:
    single_total = single_hits = 0
    multi_audio_total = multi_audio_at_least_one = 0
    multi_entity_total = multi_entity_hits = 0
    position_totals: Dict[int, int] = defaultdict(int)
    position_hits: Dict[int, int] = defaultdict(int)

    for audio, rows in audio_entities.items():
        retrieved = audio_retrieved.get(audio)
        if retrieved is None:
            continue

        entities = []
        for _, ent in rows:
            if ent not in entities:
                entities.append(ent)

        hits = [ent in retrieved for ent in entities]

        if len(entities) == 1:
            single_total += 1
            single_hits += int(hits[0])
            continue

        multi_audio_total += 1
        multi_audio_at_least_one += int(any(hits))
        for pos, hit in enumerate(hits):
            multi_entity_total += 1
            multi_entity_hits += int(hit)
            position_totals[pos] += 1
            position_hits[pos] += int(hit)

    def pct(n: int, d: int):
        return round(100.0 * n / d, 2) if d else None

    return {
        "single_entity_audios": single_total,
        "single_entity_accuracy_pct": pct(single_hits, single_total),
        "multi_entity_audios": multi_audio_total,
        "multi_entity_at_least_one_accuracy_pct": pct(
            multi_audio_at_least_one, multi_audio_total
        ),
        "multi_entity_entity_level_accuracy_pct": pct(
            multi_entity_hits, multi_entity_total
        ),
        "multi_entity_position_accuracy_pct": {
            pos: pct(position_hits[pos], position_totals[pos])
            for pos in sorted(position_totals)
        },
        "multi_entity_position_counts": dict(sorted(position_totals.items())),
    }


def main(experiments: List[str], sizes: List[str], output: Path) -> None:
    audio_entities = load_ground_truth()
    total_audios = len(audio_entities)
    multi_count = sum(1 for rows in audio_entities.values() if len({e for _, e in rows}) > 1)
    print(
        f"Ground truth: {total_audios} audios "
        f"({multi_count} with >1 distinct entity, {total_audios - multi_count} single-entity)\n"
    )

    results: dict = {}
    for exp_name in experiments:
        exp_dir = EXPERIMENTS[exp_name]
        log_paths = sorted(exp_dir.glob("retrieval_log_bias_*.jsonl"), key=size_key)
        if sizes:
            log_paths = [p for p in log_paths if any(f"_{s}." in p.name for s in sizes)]

        results[exp_name] = {}
        print(f"=== {exp_name} ({exp_dir}) ===")
        header = (
            f"{'size':>6}  {'single-ent acc':>15}  {'multi: >=1 hit':>15}  "
            f"{'multi: entity-lvl':>18}  {'gap':>7}  {'pos0':>7}  {'pos1+':>7}"
        )
        print(header)
        for log_path in log_paths:
            size = re.search(r"bias_(\d+k)\.jsonl$", log_path.name).group(1)
            audio_retrieved = load_retrieval_log(log_path)
            metrics = evaluate(audio_entities, audio_retrieved)
            results[exp_name][size] = metrics

            pos_acc = metrics["multi_entity_position_accuracy_pct"]
            pos0 = pos_acc.get(0)
            later = [
                (metrics["multi_entity_position_counts"][p], pos_acc[p])
                for p in pos_acc
                if p > 0 and pos_acc[p] is not None
            ]
            pos1plus = (
                round(sum(c * a for c, a in later) / sum(c for c, _ in later), 2)
                if later
                else None
            )
            single_acc = metrics["single_entity_accuracy_pct"]
            at_least_one = metrics["multi_entity_at_least_one_accuracy_pct"]
            entity_lvl = metrics["multi_entity_entity_level_accuracy_pct"]
            gap = (
                round(at_least_one - entity_lvl, 2)
                if at_least_one is not None and entity_lvl is not None
                else None
            )
            print(
                f"{size:>6}  {single_acc!s:>15}  {at_least_one!s:>15}  "
                f"{entity_lvl!s:>18}  {gap!s:>7}  {pos0!s:>7}  {pos1plus!s:>7}"
            )
        print()

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Full results written to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test whether multi-entity audios are biased toward retrieving only one entity."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=list(EXPERIMENTS),
        choices=list(EXPERIMENTS),
        help="Which bias-experiment retrieval logs to evaluate (default: both).",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=None,
        help="Bias-list sizes to evaluate, e.g. 5k 50k 600k (default: all found).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Where to write the full JSON results (default: {DEFAULT_OUTPUT}).",
    )
    args = parser.parse_args()
    main(args.experiments, args.sizes, args.output)
