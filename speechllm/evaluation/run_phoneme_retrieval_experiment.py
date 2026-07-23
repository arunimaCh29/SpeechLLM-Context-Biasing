#!/usr/bin/env python3
"""
Replay retrieval logs as phoneme contextual biasing, per model, per list size.

The retrieval-bias experiment (``run_bias_list_experiment.py``) already logged,
for every test sample, the top-k retrieved entities and their phonemes to
``experiments/<model_tag>/configs/retrieval/retrieval_log_bias_<label>.jsonl``.

This script reuses those logs instead of re-running retrieval: for each size
label it injects each sample's own retrieved ``entity: phonemes`` as per-sample
context and decodes the test set with the phoneme prompt (use_context on,
phoneme_prompt on, use_retrieval off). Results land under

    experiments/<model_tag>/context_phoneme/retrieval/bias_<label>/

so a log-replay phoneme run sits next to the live retrieval run it derives from.

Usage:
    poetry run python speechllm/evaluation/run_phoneme_retrieval_experiment.py \
        --model nvidia/audio-flamingo-3-hf \
        --eval-root /home/vscode/speech-data-gen/data/split/experiments \
        --num-workers 32
"""
import argparse
import os
import sys

try:
    from speechllm.evaluation.run_bias_list_experiment import (
        discover_bias_lists,
        write_config_copy,
        _run,
    )
except ImportError:
    from run_bias_list_experiment import discover_bias_lists, write_config_copy, _run


def sanitize_model(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def discover_log_labels(retrieval_log_dir: str) -> dict:
    """Return {label: log_path} for retrieval_log_bias_<label>.jsonl files."""
    out = {}
    if not os.path.isdir(retrieval_log_dir):
        raise SystemExit(f"Retrieval-log dir not found: {retrieval_log_dir}")
    for fname in sorted(os.listdir(retrieval_log_dir)):
        prefix, suffix = "retrieval_log_bias_", ".jsonl"
        if fname.startswith(prefix) and fname.endswith(suffix):
            label = fname[len(prefix):-len(suffix)]
            out[label] = os.path.join(retrieval_log_dir, fname)
    if not out:
        raise SystemExit(f"No retrieval_log_bias_*.jsonl in {retrieval_log_dir}")
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Replay retrieval logs as phoneme biasing")
    ap.add_argument("--model", required=True,
                    help="speechllm model name, e.g. nvidia/audio-flamingo-3-hf")
    ap.add_argument("--base-config", default="speechllm/config/config.yaml")
    ap.add_argument("--test-input", default="/home/vscode/speech-data-gen/data/split/test")
    ap.add_argument("--eval-root", default="/home/vscode/speech-data-gen/data/split/experiments",
                    help="Root holding <model_tag>/; logs read from "
                         "<model_tag>/configs/retrieval, results written to "
                         "<model_tag>/context_phoneme/retrieval")
    ap.add_argument("--retrieval-log-dir", default=None,
                    help="Override the retrieval-log dir "
                         "(default: <eval-root>/<model_tag>/configs/retrieval)")
    ap.add_argument("--sizes", nargs="+", default=None,
                    help="Subset of size labels to replay (e.g. base 5k 50k); default: all logs found")
    # run_ray_evaluation passthrough
    ap.add_argument("--num-workers", type=int, default=32)
    ap.add_argument("--num-gpus", type=int, default=0,
                    help="No live retrieval here, so 0 GPUs is fine unless the "
                         "speech model itself is served locally")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--phase", choices=["inference", "evaluation", "both"], default="both")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    model_tag = sanitize_model(args.model)
    model_root = os.path.join(args.eval_root, model_tag)
    retrieval_log_dir = args.retrieval_log_dir or os.path.join(
        model_root, "configs", "retrieval"
    )
    out_root = os.path.join(model_root, "context_phoneme", "retrieval")
    work_dir = os.path.join(model_root, "configs", "context_phoneme_retrieval")

    logs = discover_log_labels(retrieval_log_dir)
    if args.sizes:
        missing = [s for s in args.sizes if s not in logs]
        if missing:
            raise SystemExit(
                f"Requested sizes {missing} have no log in {retrieval_log_dir}; "
                f"available: {sorted(logs)}"
            )
        logs = {label: logs[label] for label in args.sizes}

    print(f"Model: {args.model} -> {out_root}")
    print(f"Replaying logs from {retrieval_log_dir}: {sorted(logs)}")

    for label, log_path in logs.items():
        print(f"\n=== Phoneme-retrieval replay: bias list {label} ===")
        config = os.path.join(work_dir, f"config_bias_{label}.yaml")
        write_config_copy(args.base_config, config, {
            ("speechllm", "model"): args.model,
            ("evaluation", "use_context"): True,
            ("evaluation", "phoneme_prompt"): True,
            ("retrieval", "use_retrieval"): False,
        })
        eval_dir = os.path.join(out_root, f"bias_{label}")
        os.makedirs(eval_dir, exist_ok=True)
        cmd = [
            sys.executable, "-m", "speechllm.evaluation.run_ray_evaluation",
            "--input", args.test_input,
            "--output-dir", eval_dir,
            "--config", config,
            "--model", args.model,
            "--sample-context-log", log_path,
            "--phase", args.phase,
            "--num-workers", str(args.num_workers),
            "--num-gpus", str(args.num_gpus),
            "--batch-size", str(args.batch_size),
        ]
        if args.max_samples is not None:
            cmd += ["--max-samples", str(args.max_samples)]
        _run(cmd)

    print("\nAll phoneme-retrieval replays complete. Results per size:")
    for label in logs:
        print(f"  {label}: {os.path.join(out_root, f'bias_{label}')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
