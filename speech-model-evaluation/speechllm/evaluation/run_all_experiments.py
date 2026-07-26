#!/usr/bin/env python3
"""
Run the full biasing experiment suite for one model.

Experiments, in dependency order:

  1. baseline         - no biasing (use_context off, use_retrieval off)
  2. context          - context biasing with every entity whose NE-WER in the
                        baseline eval exceeds --nwer-threshold (default 0.1)
  3. context_phoneme  - same high-NE-WER entities, injected with IPA phonemes
  4. retrieval        - retrieval-bias experiment over the cached bias lists
                        in --bias-lists-dir (base, 5k, 10k, 50k, 100k, 200k,
                        400k, 600k) via run_bias_list_experiment.py
  5. stats            - per-folder WER/NE stats (calculate_all_folder_stats)
                        for the top-level experiments, the retrieval bias sizes,
                        and the context_phoneme/retrieval replay sizes (into
                        stats/phoneme_retrieval/), retrieval accuracy
                        (calculate_retrieval_accuracy) and a Markdown summary
                        table (generate_stats_table), all written to
                        <model_tag>/stats/

The context experiments read the baseline's evaluation_results_*.jsonl, so
baseline must run (or already exist under <eval-root>/<model_tag>/baseline)
before context/context_phoneme.

The model is set inside every generated config because run_ray_evaluation
takes speechllm.model from the config in preference to its --model flag.

Usage:
    poetry run python speechllm/evaluation/run_all_experiments.py \
        --model mistralai/Voxtral-Mini-3B-2507 \
        --eval-root /home/vscode/speech-data-gen/data/split/experiments \
        --num-workers 32 --num-gpus 1 --num-retrieval-actors 4

Everything for a model lands under <eval-root>/<model_tag>/ (auto-created):
baseline/, context/, context_phoneme/, retrieval/bias_<label>/, configs/.
FAISS index building is skipped automatically when every list's index already
exists under --index-root.

Subsets: --experiments baseline context, --max-samples 50 for a smoke test.
"""
import argparse
import json
import os
import subprocess
import sys

try:
    from speechllm.evaluation.run_bias_list_experiment import write_config_copy
except ImportError:
    from run_bias_list_experiment import write_config_copy

EXPERIMENTS = [ "baseline","context", "context_phoneme", "retrieval",
               "context_phoneme_retrieval", "stats"] # 


def _run(cmd: list) -> None:
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def sanitize_model(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def all_indexes_exist(bias_lists_dir: str, index_root: str) -> bool:
    """True when every manifest label already has a built index under index_root."""
    manifest_path = os.path.join(bias_lists_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        return False
    with open(manifest_path, encoding="utf-8") as f:
        labels = json.load(f)["lists"]
    return all(
        os.path.exists(os.path.join(index_root, f"bias_{label}", "sonar_faiss_index.bin"))
        for label in labels
    )


def write_config(
    base_config: str,
    out_path: str,
    model: str,
    use_context: bool,
    phoneme_prompt: bool,
    evaluation_folder: str,
    nwer_threshold: float,
) -> None:
    """Copy base config with the model and biasing mode overridden.

    use_retrieval is forced off for all non-retrieval experiments; the
    retrieval experiment re-enables it in its own per-size configs
    (run_bias_list_experiment.write_size_config).
    """
    write_config_copy(base_config, out_path, {
        ("speechllm", "model"): model,
        ("evaluation", "use_context"): use_context,
        ("evaluation", "phoneme_prompt"): phoneme_prompt,
        ("evaluation", "nwer_threshold"): nwer_threshold,
        ("evaluation", "evaluation_folder"): evaluation_folder,
        ("retrieval", "use_retrieval"): False,
    })


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the full biasing experiment suite")
    ap.add_argument("--model", required=True,
                    help="speechllm model name, e.g. mistralai/Voxtral-Mini-3B-2507")
    ap.add_argument("--base-config", default="speechllm/config/config.yaml")
    ap.add_argument("--test-input", default="/home/vscode/speech-data-gen/data/split/test")
    ap.add_argument("--eval-root", default="/home/vscode/speech-data-gen/data/split/experiments",
                    help="Results land under <eval-root>/<model_tag>/<experiment>/")
    ap.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    ap.add_argument("--nwer-threshold", type=float, default=0.1)
    # retrieval experiment
    ap.add_argument("--bias-lists-dir",
                    default="/home/vscode/speech-data-gen/data/split/bias_lists_multilingual_full_final",
                    help="Existing cached bias lists (used as-is, one run per manifest label)")
    ap.add_argument("--sizes", nargs="+", default=None,
                    help="Subset of bias-list labels for the retrieval experiment "
                         "(e.g. base 5k 50k); default: all in --bias-lists-dir")
    ap.add_argument("--projection-dir",
                    default="/home/vscode/speech-data-gen/data/split/heads_ref_300_fix_monolingual_bugtest",
                    help="Query/index projection heads; must match the heads the indexes were built with")
    ap.add_argument("--index-root", default="/home/vscode/speech-data-gen/data/split/index_mono_bug_test",
                    help="Shared across models; building is skipped automatically when "
                         "every list's index already exists")
    ap.add_argument("--skip-index", action="store_true",
                    help="Force-skip index building even if some indexes are missing")
    ap.add_argument("--num-retrieval-actors", type=int, default=4)
    # run_ray_evaluation passthrough
    ap.add_argument("--num-workers", type=int, default=32)
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--phase", choices=["inference", "evaluation", "both"], default="both")
    return ap.parse_args()


def run_decode(args, config: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        sys.executable, "-m", "speechllm.evaluation.run_ray_evaluation",
        "--input", args.test_input,
        "--output-dir", out_dir,
        "--config", config,
        "--model", args.model,
        "--phase", args.phase,
        "--num-workers", str(args.num_workers),
        "--num-gpus", str(args.num_gpus),
        "--batch-size", str(args.batch_size),
    ]
    if args.max_samples is not None:
        cmd += ["--max-samples", str(args.max_samples)]
    _run(cmd)


def main() -> int:
    args = parse_args()
    model_tag = sanitize_model(args.model)
    model_root = os.path.join(args.eval_root, model_tag)
    work_dir = os.path.join(model_root, "configs")
    baseline_dir = os.path.join(model_root, "baseline")
    os.makedirs(model_root, exist_ok=True)

    print(f"Model: {args.model} -> {model_root}")
    print(f"Experiments: {args.experiments}")

    context_like = {"context", "context_phoneme"} & set(args.experiments)
    if context_like and "baseline" not in args.experiments:
        has_baseline = os.path.isdir(baseline_dir) and any(
            f.startswith("evaluation_results_") for f in os.listdir(baseline_dir)
        )
        if not has_baseline:
            raise SystemExit(
                f"{sorted(context_like)} need baseline evaluation results in "
                f"{baseline_dir}; run the baseline experiment first."
            )

    if "baseline" in args.experiments:
        print("\n=== Experiment: baseline (no biasing) ===")
        config = os.path.join(work_dir, "config_baseline.yaml")
        write_config(args.base_config, config, args.model,
                     use_context=False, phoneme_prompt=False,
                     evaluation_folder=baseline_dir,
                     nwer_threshold=args.nwer_threshold)
        run_decode(args, config, baseline_dir)

    if "context" in args.experiments:
        print("\n=== Experiment: context biasing (high NE-WER entities) ===")
        config = os.path.join(work_dir, "config_context.yaml")
        write_config(args.base_config, config, args.model,
                     use_context=True, phoneme_prompt=False,
                     evaluation_folder=baseline_dir,
                     nwer_threshold=args.nwer_threshold)
        run_decode(args, config, os.path.join(model_root, "context"))

    if "context_phoneme" in args.experiments:
        print("\n=== Experiment: context biasing with phonemes ===")
        config = os.path.join(work_dir, "config_context_phoneme.yaml")
        write_config(args.base_config, config, args.model,
                     use_context=True, phoneme_prompt=True,
                     evaluation_folder=baseline_dir,
                     nwer_threshold=args.nwer_threshold)
        run_decode(args, config, os.path.join(model_root, "context_phoneme"))

    if "retrieval" in args.experiments:
        print("\n=== Experiment: retrieval bias-list sizes ===")
        retrieval_base = os.path.join(work_dir, "config_retrieval_base.yaml")
        write_config(args.base_config, retrieval_base, args.model,
                     use_context=False, phoneme_prompt=False,
                     evaluation_folder=baseline_dir,
                     nwer_threshold=args.nwer_threshold)

        skip_index = args.skip_index or all_indexes_exist(args.bias_lists_dir, args.index_root)
        if skip_index and not args.skip_index:
            print(f"All indexes present under {args.index_root}, skipping index build")

        cmd = [
            sys.executable, "speechllm/evaluation/run_bias_list_experiment.py",
            "--bias-lists-dir", args.bias_lists_dir,
            "--test-input", args.test_input,
            "--projection-dir", args.projection_dir,
            "--base-config", retrieval_base,
            "--index-root", args.index_root,
            "--eval-root", os.path.join(model_root, "retrieval"),
            "--work-dir", os.path.join(work_dir, "retrieval"),
            "--model", args.model,
            "--num-workers", str(args.num_workers),
            "--num-gpus", str(args.num_gpus),
            "--num-retrieval-actors", str(args.num_retrieval_actors),
            "--batch-size", str(args.batch_size),
            "--phase", args.phase,
        ]
        if args.sizes:
            cmd += ["--sizes", *args.sizes]
        if args.max_samples is not None:
            cmd += ["--max-samples", str(args.max_samples)]
        if skip_index:
            cmd.append("--skip-index")
        _run(cmd)

    if "context_phoneme_retrieval" in args.experiments:
        print("\n=== Experiment: phoneme biasing from retrieval logs ===")
        cmd = [
            sys.executable, "speechllm/evaluation/run_phoneme_retrieval_experiment.py",
            "--model", args.model,
            "--base-config", args.base_config,
            "--test-input", args.test_input,
            "--eval-root", args.eval_root,
            "--num-workers", str(args.num_workers),
            "--num-gpus", str(args.num_gpus),
            "--batch-size", str(args.batch_size),
            "--phase", args.phase,
        ]
        if args.sizes:
            cmd += ["--sizes", *args.sizes]
        if args.max_samples is not None:
            cmd += ["--max-samples", str(args.max_samples)]
        _run(cmd)

    if "stats" in args.experiments:
        print("\n=== Step: statistics ===")
        stats_dir = os.path.join(model_root, "stats")
        retrieval_root = os.path.join(model_root, "retrieval")
        phoneme_retrieval_root = os.path.join(model_root, "context_phoneme", "retrieval")
        retrieval_log_dir = os.path.join(work_dir, "retrieval")
        accuracy_dir = os.path.join(stats_dir, "retrieval_accuracy")

        _run([
            sys.executable, "-m", "speechllm.evaluation.calculate_all_folder_stats",
            "--root_folder", model_root, "--output", stats_dir,
        ])
        if os.path.isdir(retrieval_root):
            _run([
                sys.executable, "-m", "speechllm.evaluation.calculate_all_folder_stats",
                "--root_folder", retrieval_root, "--output", stats_dir,
            ])
        if os.path.isdir(phoneme_retrieval_root):
            _run([
                sys.executable, "-m", "speechllm.evaluation.calculate_all_folder_stats",
                "--root_folder", phoneme_retrieval_root,
                "--output", os.path.join(stats_dir, "phoneme_retrieval"),
            ])
        has_logs = os.path.isdir(retrieval_log_dir) and any(
            f.startswith("retrieval_log_") and f.endswith(".jsonl")
            for f in os.listdir(retrieval_log_dir)
        )
        if has_logs:
            _run([
                sys.executable, "speechllm/scripts/calculate_retrieval_accuracy.py",
                "--retrieval-log-dir", retrieval_log_dir,
                "--test-input", args.test_input,
                "--output-dir", accuracy_dir,
            ])
        _run([
            sys.executable, "speechllm/scripts/generate_stats_table.py",
            "--stats-dir", stats_dir,
            "--retrieval-dir", accuracy_dir,
            "--output", os.path.join(stats_dir, "stats_table.md"),
        ])

    print(f"\nAll requested experiments complete. Results under {model_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
