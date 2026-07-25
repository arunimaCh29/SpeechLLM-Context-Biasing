#!/usr/bin/env python3
"""Count how many samples had refinement performed.

Refinement is detected by inspecting intermediate.conversation_history:
a sample is "refined" if its history contains at least one turn whose
`step` is a refinement step (i.e. iteration > 1 / step == "refinement").
Reports counts and percentages per dataset, plus an iteration histogram.
"""

import glob
import json
import os
import sys

DATASETS = {
    # "data_persona": (
    #     "/home/vscode/speech-model-evaluation/data_persona/generated/intermediate"
    # ),
    "speech-data-gen": (
        "/home/vscode/speech-data-gen/data/generated_minimax/intermediate"
    ),
}


def sample_iterations(history):
    """Return (max_iteration, did_refine) from a conversation_history list."""
    max_iter = 0
    did_refine = False
    for turn in history:
        if not isinstance(turn, dict):
            continue
        it = turn.get("iteration")
        if isinstance(it, int):
            max_iter = max(max_iter, it)
        step = turn.get("step") or ""
        if step.startswith("refinement") or (isinstance(it, int) and it > 1):
            did_refine = True
           
    return max_iter, did_refine


def analyze(directory):
    total = 0
    refined = 0
    missing = 0
    iter_hist = {}
    max_iter_seen = 0

    for path in glob.glob(os.path.join(directory, "*.json")):
        total += 1
        try:
            with open(path) as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            print(
                f"  ! could not read {os.path.basename(path)}: {exc}", file=sys.stderr
            )
            missing += 1
            continue

        inter = data.get("intermediate")
        history = inter.get("conversation_history") if isinstance(inter, dict) else None
        if not isinstance(history, list):
            missing += 1
            continue
        
        max_iter, did_refine = sample_iterations(history)
        iter_hist[max_iter] = iter_hist.get(max_iter, 0) + 1
        max_iter_seen = max(max_iter_seen, max_iter)
        if did_refine:
            if refined < 10:
                if data.get('persona', {}).get('name').find("Elena") and data.get('language_1') == "de":
                    print(history)
            refined += 1

    return total, refined, missing, iter_hist, max_iter_seen


def main():
    for name, directory in DATASETS.items():
        print(f"=== {name} ===")
        print(f"    {directory}")
        if not os.path.isdir(directory):
            print("    (directory not found)\n")
            continue

        total, refined, missing, hist, max_iter = analyze(directory)
        counted = total - missing
        pct = (refined / counted * 100) if counted else 0.0

        print(f"    total samples              : {total}")
        if missing:
            print(f"    missing conversation_history: {missing}")
        print(f"    samples with refinement    : {refined}")
        print(f"    refinement percentage      : {pct:.2f}%  ({refined}/{counted})")
        print(f"    max iterations seen        : {max_iter}")
        print("    iterations distribution    :")
        for it in sorted(hist):
            n = hist[it]
            share = n / counted * 100 if counted else 0.0
            print(f"        max-iter {it}: {n:>6}  ({share:5.2f}%)")
        print()


if __name__ == "__main__":
    main()
