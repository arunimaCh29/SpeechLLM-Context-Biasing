"""Scan the repo for dataset splits, transcriptions, evaluations and stats, and
write webapp_manifest.json for the demo webapp (index.html) to consume."""

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SPLIT_NAMES = ("train", "val", "test")
BIAS_ORDER = ("base", "5k", "10k", "50k", "100k", "200k", "400k", "600k", "1m")
CORE_CONDITIONS = ("baseline", "context", "context_phoneme")
"""Display order is the insertion order here: the biased backbones first (the main
sweep leads), with the Qwen3-ASR probe last so it never becomes a default."""
MODEL_LABELS = {
    "mistralai_Voxtral-Mini-3B-2507": "Voxtral Mini 3B",
    "mistralai_Voxtral-Small-24B-2507": "Voxtral Small 24B",
    "ibm-granite_granite-speech-3.3-8b": "Granite Speech 3.3 8B",
    "ultravox-v0_6-qwen-3-32b": "Ultravox v0.6 Qwen3 32B",
    "nvidia_audio-flamingo-3-hf": "Audio Flamingo 3",
    "Qwen_Qwen3-ASR-1.7B": "Qwen3-ASR 1.7B (probe)",
}
MODEL_ORDER = list(MODEL_LABELS)
TRANS_RE = re.compile(r"^transcriptions_([a-z]{2}_[a-z]{2})_(.+)\.jsonl$")
EVAL_RE = re.compile(r"^evaluation_results_([a-z]{2}_[a-z]{2})_(.+)\.jsonl$")


def rel(path, root):
    return path.relative_to(root).as_posix()


def count_lines(path):
    try:
        out = subprocess.run(
            ["wc", "-l", str(path)], capture_output=True, text=True, check=True
        )
        return int(out.stdout.split()[0])
    except Exception:
        with path.open("rb") as fh:
            return sum(1 for _ in fh)


def bias_sort_key(label):
    name = label.removeprefix("bias_")
    return (BIAS_ORDER.index(name) if name in BIAS_ORDER else len(BIAS_ORDER), label)


def scan_splits(root, with_counts):
    splits = {}
    for name in SPLIT_NAMES:
        d = root / "data" / "split" / name
        if not d.is_dir():
            continue
        files = []
        for f in sorted(d.glob("*.jsonl")):
            entry = {"pair": f.stem, "path": rel(f, root), "bytes": f.stat().st_size}
            if with_counts:
                entry["lines"] = count_lines(f)
            files.append(entry)
        if files:
            splits[name] = files
    return splits


def scan_condition_dir(d, root):
    """A condition dir holds transcriptions_/evaluation_results_ pairs per language."""
    pairs = {}
    for f in sorted(d.glob("*.jsonl")):
        for regex, key in ((TRANS_RE, "transcriptions"), (EVAL_RE, "evaluation")):
            m = regex.match(f.name)
            if not m:
                continue
            entry = pairs.setdefault(m.group(1), {"pair": m.group(1)})
            entry[key] = rel(f, root)
            entry[f"{key}_bytes"] = f.stat().st_size
    return [pairs[k] for k in sorted(pairs)]


def collect_conditions(model_dir, root):
    conditions = []
    for sub in sorted(model_dir.iterdir()):
        if not sub.is_dir() or sub.name in ("configs", "stats"):
            continue
        files = scan_condition_dir(sub, root)
        if files:
            group = "core" if sub.name in CORE_CONDITIONS else "other"
            conditions.append(
                {"name": sub.name, "group": group, "path": rel(sub, root),
                 "files": files}
            )
        for nested in sorted(sub.glob("*/")):
            nested_files = scan_condition_dir(nested, root)
            if nested_files:
                conditions.append(
                    {
                        "name": f"{sub.name}/{nested.name}",
                        "group": sub.name,
                        "path": rel(nested, root),
                        "files": nested_files,
                    }
                )
            for deep in sorted(p for p in nested.glob("*/") if p.is_dir()):
                deep_files = scan_condition_dir(deep, root)
                if deep_files:
                    conditions.append(
                        {
                            "name": f"{sub.name}/{nested.name}/{deep.name}",
                            "group": f"{sub.name}/{nested.name}",
                            "path": rel(deep, root),
                            "files": deep_files,
                        }
                    )
    return conditions


def summarize_stats(payload):
    """Corpus-level aggregate over the per-language entries of a stats JSON."""
    tot = {
        k: 0
        for k in (
            "sub", "ins", "dele", "ref_words", "samples", "failed",
            "ne_total", "ne_exact", "ne_char_err", "ne_ref_chars",
            "ne_word_err", "ne_ref_words",
        )
    }
    per_lang = []
    for entry in payload.get("files", []):
        s = entry.get("statistics") or {}
        tot["sub"] += s.get("total_sub", 0)
        tot["ins"] += s.get("total_ins", 0)
        tot["dele"] += s.get("total_del", 0)
        tot["ref_words"] += s.get("total_ref_words", 0)
        tot["samples"] += s.get("sample_count", 0)
        tot["failed"] += s.get("failed_count", 0)
        tot["ne_total"] += s.get("ne_total_entities", 0)
        tot["ne_exact"] += s.get("ne_exact_matches", 0)
        tot["ne_char_err"] += (
            s.get("ne_char_ins", 0) + s.get("ne_char_del", 0) + s.get("ne_char_sub", 0)
        )
        tot["ne_ref_chars"] += s.get("ne_ref_chars", 0)
        tot["ne_word_err"] += (
            s.get("ne_word_ins", 0) + s.get("ne_word_del", 0) + s.get("ne_word_sub", 0)
        )
        tot["ne_ref_words"] += s.get("ne_ref_words", 0)
        per_lang.append(
            {
                "lang": entry.get("base_name"),
                "samples": s.get("sample_count", 0),
                "wer": s.get("agg_wer"),
                "ne_em": s.get("ne_exact_match_rate"),
                "ne_cer": s.get("ne_agg_char_er"),
                "ne_wer": s.get("ne_agg_word_wer"),
            }
        )
    div = lambda n, d: (n / d) if d else None  # noqa: E731
    return {
        "samples": tot["samples"],
        "failed": tot["failed"],
        "entities": tot["ne_total"],
        "wer": div(tot["sub"] + tot["ins"] + tot["dele"], tot["ref_words"]),
        "ne_em": div(tot["ne_exact"], tot["ne_total"]),
        "ne_cer": div(tot["ne_char_err"], tot["ne_ref_chars"]),
        "ne_wer": div(tot["ne_word_err"], tot["ne_ref_words"]),
        "per_lang": per_lang,
    }


def scan_stats_dir(stats_dir, root):
    out = []
    for f in sorted(stats_dir.glob("*.json")):
        try:
            payload = json.loads(f.read_text())
        except Exception:
            continue
        out.append(
            {
                "name": f.stem,
                "path": rel(f, root),
                "total_samples": payload.get("total_samples"),
                "summary": summarize_stats(payload),
            }
        )
    def key(e):
        name = e["name"]
        return bias_sort_key(name) if name.startswith("bias_") else (-1, name)

    out.sort(key=key)
    return out


def scan_retrieval_accuracy(stats_dir, root):
    out = []
    for f in sorted((stats_dir / "retrieval_accuracy").glob("*.json")):
        try:
            payload = json.loads(f.read_text())
        except Exception:
            continue
        label = f.stem.replace("retrieval_accuracy_results_overlap_", "")
        out.append(
            {
                "label": f"bias_{label}",
                "path": rel(f, root),
                "accuracy": payload.get("accuracy_percentage"),
                "total": payload.get("total_samples"),
                "correct": payload.get("correct_retrievals"),
            }
        )
    out.sort(key=lambda e: bias_sort_key(e["label"]))
    return out


def scan_experiments(root):
    exp_root = root / "data" / "split" / "experiments"
    models = []
    if not exp_root.is_dir():
        return models
    for model_dir in sorted(p for p in exp_root.iterdir() if p.is_dir()):
        stats_dir = model_dir / "stats"
        entry = {
            "model": model_dir.name,
            "label": MODEL_LABELS.get(model_dir.name, model_dir.name),
            "path": rel(model_dir, root),
            "conditions": collect_conditions(model_dir, root),
            "stats": scan_stats_dir(stats_dir, root) if stats_dir.is_dir() else [],
            "phoneme_stats": (
                scan_stats_dir(stats_dir / "phoneme_retrieval", root)
                if (stats_dir / "phoneme_retrieval").is_dir()
                else []
            ),
            "retrieval_accuracy": (
                scan_retrieval_accuracy(stats_dir, root) if stats_dir.is_dir() else []
            ),
        }
        table = stats_dir / "stats_table.md"
        if table.is_file():
            entry["stats_table"] = rel(table, root)
        configs = model_dir / "configs"
        if configs.is_dir():
            entry["configs"] = [rel(f, root) for f in sorted(configs.rglob("*.yaml"))]
        models.append(entry)
    def key(e):
        name = e["model"]
        rank = MODEL_ORDER.index(name) if name in MODEL_ORDER else len(MODEL_ORDER)
        return (rank, name)

    models.sort(key=key)
    return models


def scan_bias_lists(root):
    out = []
    for d in sorted((root / "data" / "split").glob("bias_lists*")):
        if not d.is_dir():
            continue
        manifest = d / "manifest.json"
        entry = {"name": d.name, "path": rel(d, root)}
        if manifest.is_file():
            entry["manifest"] = rel(manifest, root)
            try:
                entry["labels"] = sorted(json.loads(manifest.read_text()).keys())
            except Exception:
                pass
        out.append(entry)
    return out


def scan_audio_dirs(root):
    out = []
    for d in sorted((root / "data").glob("audio*")):
        if d.is_dir():
            out.append({"name": d.name, "path": rel(d, root)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=Path(__file__).resolve().parents[3], type=Path)
    ap.add_argument("--out", default=None, type=Path)
    ap.add_argument(
        "--no-line-counts",
        action="store_true",
        help="skip wc -l over split files (faster on cold cache)",
    )
    args = ap.parse_args()

    root = args.root.resolve()
    out_path = args.out or root / "webapp_manifest.json"
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": str(root),
        "splits": scan_splits(root, not args.no_line_counts),
        "experiments": scan_experiments(root),
        "bias_lists": scan_bias_lists(root),
        "audio_dirs": scan_audio_dirs(root),
    }
    out_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    n_cond = sum(len(m["conditions"]) for m in manifest["experiments"])
    print(
        f"wrote {out_path} — {len(manifest['splits'])} splits, "
        f"{len(manifest['experiments'])} models, {n_cond} conditions"
    )


if __name__ == "__main__":
    main()
