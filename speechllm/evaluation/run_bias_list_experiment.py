#!/usr/bin/env python3
"""
Run the retrieval-bias-list-size decoding experiment.

For every cached bias list produced by ``build_bias_lists.py`` this script:

  1. Builds a SONAR FAISS bias index over that list's entities
     (``build_sonar_index.py``), using the trained projection heads.
  2. Writes a per-size config that points the retriever at that index (and the
     same projection heads), with ``use_context`` disabled so decoding actually
     uses the retrieval index rather than context-injected entities.
  3. Decodes the test set against that index (``run_ray_evaluation.py``),
     writing WER/NE-WER results to a per-size output dir.

By default all indexes are built first, then all decodes run, so the indexes can
be sanity-checked before the expensive GPU decoding starts.

Usage:
    poetry run python speechllm/evaluation/run_bias_list_experiment.py \
        --bias-lists-dir /home/vscode/speech-data-gen/data/split/bias_lists \
        --test-input /home/vscode/speech-data-gen/data/split/test \
        --projection-dir /home/vscode/speech-data-gen/data/split/heads_ref_300 \
        --base-config speechllm/config/config.yaml \
        --num-workers 32 --num-gpus 1 --num-retrieval-actors 4

Workers are CPU-only and block on the remote vLLM, so scale ``--num-workers`` to
the server's throughput. SONAR + projection heads + FAISS live in a shared pool
of ``--num-retrieval-actors`` GPU actors (each ~4GB), not in each worker.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from ruamel.yaml import YAML


def _run(cmd: list) -> None:
    """Run a subcommand, echoing it, raising on non-zero exit."""
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def discover_bias_lists(bias_lists_dir: str) -> dict:
    """Return {label: path} for bias lists, from manifest.json if present."""
    manifest = os.path.join(bias_lists_dir, "manifest.json")
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as f:
            data = json.load(f)
        return {label: info["path"] for label, info in data["lists"].items()}
    # Fallback: glob bias_list_*.jsonl
    out = {}
    for path in sorted(Path(bias_lists_dir).glob("bias_list_*.jsonl")):
        label = path.stem.replace("bias_list_", "")
        out[label] = str(path)
    if not out:
        raise SystemExit(f"No bias lists found in {bias_lists_dir}")
    return out


def write_config_copy(base_config: str, out_path: str, overrides: dict) -> None:
    """Load base_config round-trip, set overrides in place, write to out_path.

    ruamel round-trip mode preserves comments, quoting and the block-scalar
    prompts. ``overrides`` maps a nested key path (tuple) to its new value.
    """
    ruamel = YAML()
    ruamel.preserve_quotes = True
    ruamel.width = 1_000_000
    ruamel.indent(mapping=2, sequence=4, offset=2)
    with open(base_config, encoding="utf-8") as f:
        cfg = ruamel.load(f)
    for path, value in overrides.items():
        node = cfg
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        ruamel.dump(cfg, f)


def write_size_config(
    base_config: str,
    out_path: str,
    index_bin: str,
    projection_dir: str,
    retrieval_log_path: str,
    num_retrieval_actors: int,
) -> None:
    """Copy base config, repointing retrieval at this size's index + heads.

    ``use_context`` is forced off so the retrieval branch is taken in inference
    (otherwise context entities take precedence over the FAISS index).

    ``num_retrieval_actors`` sizes the GPU-resident SONAR/FAISS pool that the
    CPU-only transcription workers share (see ``ray_inference.RetrievalActor``).
    """
    write_config_copy(base_config, out_path, {
        ("retrieval", "use_retrieval"): True,
        ("retrieval", "faiss_index_path"): index_bin,
        ("retrieval", "projection_dir"): projection_dir,
        ("retrieval", "retrieval_log_path"): retrieval_log_path,
        ("retrieval", "num_retrieval_actors"): num_retrieval_actors,
        ("retrieval", "sonar", "index_output_path"): index_bin,
        ("evaluation", "use_context"): False,
    })


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Retrieval bias-list-size experiment")
    ap.add_argument("--bias-lists-dir", default="/home/vscode/speech-data-gen/data/split/bias_lists_multilingual")
    ap.add_argument("--test-input", default="/home/vscode/speech-data-gen/data/split/test",
                    help="Test JSONL file or dir passed to run_ray_evaluation --input")
    ap.add_argument("--projection-dir", default="/home/vscode/speech-data-gen/data/split/heads_ref_300_fix",
                    help="Trained heads (text_proj.pt/speech_proj.pt) for index build + query")
    ap.add_argument("--base-config", default="speechllm/config/config.yaml")
    ap.add_argument("--index-root", default="/home/vscode/speech-data-gen/data/split/index",
                    help="Per-size indexes are written under <index-root>/bias_<label>/")
    ap.add_argument("--eval-root", default=None,
                    help="Per-size eval outputs under <eval-root>/bias_<label>/ "
                         "(default: evaluation.evaluation_folder from base config)")
    ap.add_argument("--work-dir", default="/home/vscode/speech-data-gen/data/split/bias_experiment_multilingual_full",
                    help="Where generated per-size configs are written")
    ap.add_argument("--sizes", nargs="+", default=None,
                    help="Subset of bias-list labels to run (e.g. base 5k 50k); default: all discovered")
    ap.add_argument("--no-quantize", action="store_true", default=None,
                    help="Force flat IndexFlatIP (default: follow retrieval.quantize in base config)")
    # run_ray_evaluation passthrough
    ap.add_argument("--model", default=None)
    ap.add_argument("--num-workers", type=int, default=32,
                    help="CPU-only transcription workers (block on the remote vLLM); "
                         "the GPU is held by the retrieval pool, not these")
    ap.add_argument("--num-gpus", type=int, default=1,
                    help="GPUs for the retrieval pool; must be >0 for GPU retrieval")
    ap.add_argument("--num-retrieval-actors", type=int, default=4,
                    help="GPU-resident SONAR/FAISS actors shared by the workers "
                         "(each holds one encoder copy, ~4GB)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--phase", choices=["inference", "evaluation", "both"], default="both")
    ap.add_argument("--skip-index", action="store_true", help="Reuse existing indexes, skip building")
    ap.add_argument("--skip-decode", action="store_true", help="Only build indexes, skip decoding")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    with open(args.base_config, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    eval_root = args.eval_root or base_cfg.get("evaluation", {}).get(
        "evaluation_folder", "/home/vscode/speech-data-gen/data/split/bias_list_eval_full"
    )
    quantize = base_cfg.get("retrieval", {}).get("quantize", False)
    no_quantize = (not quantize) if args.no_quantize is None else args.no_quantize

    bias_lists = discover_bias_lists(args.bias_lists_dir)
    if args.sizes:
        missing = [s for s in args.sizes if s not in bias_lists]
        if missing:
            raise SystemExit(
                f"Requested sizes {missing} not in {args.bias_lists_dir}; "
                f"available: {sorted(bias_lists)}"
            )
        bias_lists = {label: bias_lists[label] for label in args.sizes}
    print(f"Bias lists: {bias_lists}")
    print(f"Eval root: {eval_root} | quantize={not no_quantize}")

    # Plan per-size paths up front.
    plan = {}
    for label, list_path in bias_lists.items():
        index_bin = os.path.join(args.index_root, f"bias_{label}", "sonar_faiss_index.bin")
        plan[label] = {
            "list_path": list_path,
            "index_bin": index_bin,
            "config": os.path.join(args.work_dir, f"config_bias_{label}.yaml"),
            "eval_dir": os.path.join(eval_root, f"bias_{label}"),
            "retrieval_log": os.path.join(args.work_dir, f"retrieval_log_bias_{label}.jsonl"),
        }

    # Phase 1: build all indexes.
    if not args.skip_index:
        for label, p in plan.items():
            print(f"\n=== Building index for bias list {label} ({p['list_path']}) ===")
            os.makedirs(os.path.dirname(p["index_bin"]), exist_ok=True)
            cmd = [
                sys.executable, "-m", "speechllm.retrieval.build_sonar_index",
                "--input", p["list_path"],
                "--output", p["index_bin"],
                "--projection-dir", args.projection_dir,
                "--config", args.base_config,
                "--entity-column", "named_entity",
            ]
            if no_quantize:
                cmd.append("--no-quantize")
            _run(cmd)
    else:
        print("Skipping index build (--skip-index)")

    if args.skip_decode:
        print("Skipping decode (--skip-decode). Indexes are ready.")
        return 0

    # Phase 2: write per-size config + decode.
    for label, p in plan.items():
        print(f"\n=== Decoding test set against bias list {label} ===")
        write_size_config(
            base_config=args.base_config,
            out_path=p["config"],
            index_bin=p["index_bin"],
            projection_dir=args.projection_dir,
            retrieval_log_path=p["retrieval_log"],
            num_retrieval_actors=args.num_retrieval_actors,
        )
        os.makedirs(p["eval_dir"], exist_ok=True)
        cmd = [
            sys.executable, "-m", "speechllm.evaluation.run_ray_evaluation",
            "--input", args.test_input,
            "--output-dir", p["eval_dir"],
            "--config", p["config"],
            "--phase", args.phase,
            "--num-workers", str(args.num_workers),
            "--num-gpus", str(args.num_gpus),
            "--batch-size", str(args.batch_size),
        ]
        if args.model:
            cmd += ["--model", args.model]
        if args.max_samples is not None:
            cmd += ["--max-samples", str(args.max_samples)]
        _run(cmd)

    print("\nAll bias-list sizes complete. Eval results per size:")
    for label, p in plan.items():
        print(f"  {label}: {p['eval_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
