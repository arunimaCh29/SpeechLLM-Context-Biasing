#!/usr/bin/env python3
"""
Sample a fixed number of rows per language pair per split and emit self-contained,
downloadable submission bundles.

The corpora are far too large to hand over whole, and the audio paths stored in the
records are repo-root-relative (``data/audio_minimax_6_7/....wav``), so copying a
JSONL out on its own breaks every reference. This script samples rows, copies exactly
the wavs those rows reference, and rewrites the paths to bundle-relative
``audio/<name>.wav`` so the result is portable and provably aligned.

Three sources, all sharing the SampleMetadata schema::

    main       data/split/{train,val,test}/{pair}.jsonl
    omnivoice  data/split_voxtral/test/{pair}.jsonl
    msner      data/msner_24k/{pair}_dataset_msner.jsonl   (emitted as a `test` split)

A row is only sampled if its audio actually exists, is non-empty and is a readable
wav, so the emitted rows are aligned by construction. ``named_entity_audio_path`` is
legitimately empty throughout msner_24k -- that is tolerated there and required
everywhere else. Records are otherwise written through verbatim.

Usage
-----
    python -m speech_data_gen.scripts.sample_submission_bundle \
        --bundle all --data-root data --out-dir data/submission --per-pair 200

    # re-check an already-built bundle (exits non-zero if anything is misaligned)
    python -m speech_data_gen.scripts.sample_submission_bundle \
        --verify-only data/submission/main
"""

import argparse
import hashlib
import json
import random
import shutil
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

from speech_data_gen.logger import get_logger

REPO_ROOT = Path(__file__).resolve().parents[3]

logger = get_logger(__name__, "sample_submission_bundle.log")

BUNDLES = ("main", "omnivoice", "msner")
AUDIO_DIR_NAME = "audio"
FULL_AUDIO_FIELD = "full_text_audio_path"
NE_AUDIO_FIELD = "named_entity_audio_path"


def _resolve(p: Path) -> Path:
    return p if p.is_absolute() else REPO_ROOT / p


class SourceFile(NamedTuple):
    """One input JSONL: which bundle/split/language-pair it belongs to."""

    bundle: str
    split: str
    pair: str
    path: Path


def discover_sources(bundle: str, data_root: Path) -> List[SourceFile]:
    """Locate the canonical input files for a bundle.

    Only direct children of the split dirs are considered -- the sibling
    ``bias_*`` / ``eval_*`` / ``index*`` trees under ``data/split`` are downstream
    artifacts and must never be picked up as dataset files.
    """
    sources: List[SourceFile] = []

    if bundle == "main":
        for split in ("train", "val", "test"):
            split_dir = data_root / "split" / split
            for fp in sorted(split_dir.glob("*.jsonl")):
                sources.append(SourceFile(bundle, split, fp.stem, fp))

    elif bundle == "omnivoice":
        split_dir = data_root / "split_voxtral" / "test"
        for fp in sorted(split_dir.glob("*.jsonl")):
            sources.append(SourceFile(bundle, "test", fp.stem, fp))

    elif bundle == "msner":
        for fp in sorted((data_root / "msner_24k").glob("*_dataset_msner.jsonl")):
            pair = fp.stem[: -len("_dataset_msner")]
            sources.append(SourceFile(bundle, "test", pair, fp))

    else:
        raise SystemExit(f"unknown bundle: {bundle}")

    return sources


def requires_ne_audio(bundle: str) -> bool:
    """msner_24k has no isolated named-entity audio; every other source does."""
    return bundle != "msner"


def check_audio(path_str: str, audio_root: Path, check_header: bool) -> Optional[str]:
    """Return None if the referenced audio is usable, else a reason string."""
    if not path_str:
        return "empty path"

    p = Path(path_str)
    src = p if p.is_absolute() else audio_root / p
    if not src.is_file():
        return f"missing file: {src}"
    if src.stat().st_size == 0:
        return f"zero-byte file: {src}"

    if check_header:
        try:
            with wave.open(str(src), "rb") as wf:
                if wf.getnframes() == 0:
                    return f"wav has no frames: {src}"
        except Exception as exc:  # truncated / not actually a wav
            return f"unreadable wav ({exc}): {src}"

    return None


def validate_record(
    rec: dict, bundle: str, audio_root: Path, check_header: bool
) -> Optional[str]:
    """Return None if the record is complete and its audio is aligned, else a reason."""
    if not rec.get("sample_id"):
        return "no sample_id"

    reason = check_audio(rec.get(FULL_AUDIO_FIELD, ""), audio_root, check_header)
    if reason:
        return f"{FULL_AUDIO_FIELD}: {reason}"

    ne_path = rec.get(NE_AUDIO_FIELD, "")
    if ne_path:
        reason = check_audio(ne_path, audio_root, check_header)
        if reason:
            return f"{NE_AUDIO_FIELD}: {reason}"
    elif requires_ne_audio(bundle):
        return f"{NE_AUDIO_FIELD}: empty path"

    return None


def line_offsets(path: Path) -> List[int]:
    """Byte offset of every line in the file.

    Cheap raw scan -- lets us parse only the handful of records we actually sample
    instead of json-decoding a 664 MB file end to end.
    """
    offsets: List[int] = []
    with path.open("rb") as f:
        offset = 0
        for line in f:
            if line.strip():
                offsets.append(offset)
            offset += len(line)
    return offsets


def sample_file(
    src: SourceFile, per_pair: int, seed: int, audio_root: Path, check_header: bool
) -> Tuple[List[dict], int, Dict[str, int]]:
    """Sample up to ``per_pair`` valid records from one file.

    Walks a seeded random permutation of the line offsets, parsing candidates until
    enough valid ones are collected. Returns the records (in original file order),
    the total line count, and a tally of rejection reasons.
    """
    offsets = line_offsets(src.path)
    total = len(offsets)

    rng = random.Random(f"{seed}:{src.bundle}:{src.split}:{src.pair}")
    order = list(range(total))
    rng.shuffle(order)

    picked: List[Tuple[int, dict]] = []
    rejected: Dict[str, int] = {}

    with src.path.open("rb") as f:
        for idx in order:
            if len(picked) >= per_pair:
                break
            f.seek(offsets[idx])
            line = f.readline()
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                rejected[f"malformed json ({exc.msg})"] = (
                    rejected.get(f"malformed json ({exc.msg})", 0) + 1
                )
                continue

            reason = validate_record(rec, src.bundle, audio_root, check_header)
            if reason:
                key = reason.split(":")[0] + ": " + reason.split(": ")[-1].split("/")[0]
                rejected[key] = rejected.get(key, 0) + 1
                continue

            picked.append((idx, rec))

    picked.sort(key=lambda t: t[0])
    return [rec for _, rec in picked], total, rejected


def plan_audio_copy(
    records: List[dict], audio_root: Path, dest_names: Dict[str, str]
) -> None:
    """Register every wav the records reference, assigning a unique dest filename.

    ``dest_names`` maps absolute source path -> filename inside the bundle's audio/
    folder, shared across the whole bundle so a wav referenced by many rows is only
    copied once. Basenames collide across msner's per-language audio dirs, so
    collisions get a short hash of the source path appended.
    """
    taken = {name: srcpath for srcpath, name in dest_names.items()}

    for rec in records:
        for field in (FULL_AUDIO_FIELD, NE_AUDIO_FIELD):
            path_str = rec.get(field, "")
            if not path_str:
                continue
            p = Path(path_str)
            src_abs = str((p if p.is_absolute() else audio_root / p).resolve())
            if src_abs in dest_names:
                continue

            name = Path(src_abs).name
            if name in taken:
                digest = hashlib.sha1(src_abs.encode()).hexdigest()[:8]
                name = f"{Path(src_abs).stem}__{digest}{Path(src_abs).suffix}"

            dest_names[src_abs] = name
            taken[name] = src_abs


def rewrite_paths(rec: dict, audio_root: Path, dest_names: Dict[str, str]) -> dict:
    """Copy of the record with audio paths pointed at the bundle-local audio/ folder."""
    out = dict(rec)
    for field in (FULL_AUDIO_FIELD, NE_AUDIO_FIELD):
        path_str = rec.get(field, "")
        if not path_str:
            out[field] = ""
            continue
        p = Path(path_str)
        src_abs = str((p if p.is_absolute() else audio_root / p).resolve())
        out[field] = f"{AUDIO_DIR_NAME}/{dest_names[src_abs]}"
    return out


def write_jsonl(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def copy_audio(dest_names: Dict[str, str], audio_dir: Path) -> Tuple[int, int, int]:
    """Copy every registered wav into the bundle. Returns (copied, skipped, bytes)."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    copied = skipped = total_bytes = 0

    for src_abs, name in sorted(dest_names.items()):
        src = Path(src_abs)
        dst = audio_dir / name
        size = src.stat().st_size
        total_bytes += size
        if dst.exists() and dst.stat().st_size == size:
            skipped += 1
            continue
        shutil.copy2(src, dst)
        copied += 1

    return copied, skipped, total_bytes


def build_bundle(
    bundle: str, args: argparse.Namespace, data_root: Path, audio_root: Path
) -> int:
    sources = discover_sources(bundle, data_root)
    if not sources:
        raise SystemExit(
            f"no source files found for bundle {bundle!r} under {data_root}"
        )

    logger.info(f"[{bundle}] {len(sources)} source file(s)")

    bundle_dir = _resolve(Path(args.out_dir)) / bundle
    if not args.dry_run and bundle_dir.exists() and any(bundle_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(
                f"{bundle_dir} already exists and is not empty; "
                "pass --overwrite to replace it"
            )

    dest_names: Dict[str, str] = {}
    sampled: List[Tuple[SourceFile, List[dict]]] = []
    counts: Dict[str, Dict[str, int]] = {}
    skipped_rows = 0

    for src in sources:
        records, total, rejected = sample_file(
            src, args.per_pair, args.seed, audio_root, not args.no_check_audio_header
        )
        skipped_rows += sum(rejected.values())

        if len(records) < args.per_pair:
            logger.warning(
                f"[{bundle}] {src.split}/{src.pair}: only {len(records)} valid rows "
                f"available (wanted {args.per_pair}, file has {total})"
            )
        for reason, n in sorted(rejected.items()):
            logger.warning(
                f"[{bundle}] {src.split}/{src.pair}: {n} rejected -- {reason}"
            )

        logger.info(
            f"[{bundle}] {src.split}/{src.pair}: sampled {len(records)} of {total} rows"
        )
        counts.setdefault(src.split, {})[src.pair] = len(records)
        sampled.append((src, records))
        plan_audio_copy(records, audio_root, dest_names)

    if args.dry_run:
        logger.info(
            f"[{bundle}] dry run: would write {sum(len(r) for _, r in sampled)} rows "
            f"and copy {len(dest_names)} wav files to {bundle_dir}"
        )
        return 0

    for src, records in sampled:
        rewritten = [rewrite_paths(rec, audio_root, dest_names) for rec in records]
        write_jsonl(rewritten, bundle_dir / src.split / f"{src.pair}.jsonl")

    copied, already, total_bytes = copy_audio(dest_names, bundle_dir / AUDIO_DIR_NAME)
    logger.info(
        f"[{bundle}] audio: {copied} copied, {already} already present, "
        f"{total_bytes / 1e6:.1f} MB total"
    )

    manifest = {
        "bundle": bundle,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generated_by": "speech_data_gen.scripts.sample_submission_bundle",
        "seed": args.seed,
        "per_pair": args.per_pair,
        "sources": [str(s.path) for s in sources],
        "row_counts": counts,
        "total_rows": sum(len(r) for _, r in sampled),
        "audio_files": len(dest_names),
        "audio_bytes": total_bytes,
        "rows_skipped_invalid_audio": skipped_rows,
        "audio_path_note": (
            "full_text_audio_path / named_entity_audio_path are relative to this "
            "bundle directory"
        ),
    }
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    logger.info(f"[{bundle}] wrote {manifest['total_rows']} rows to {bundle_dir}")
    return 0


README_TEXT = """# Submission data bundles

Each subdirectory is a self-contained sample of one dataset. Every bundle holds:

    <split>/<language_pair>.jsonl   sampled records
    audio/                          every wav those records reference
    manifest.json                   provenance, seed, row and audio counts

Bundles:

- `main/`      -- generated multilingual corpus, `train` / `val` / `test` splits
- `omnivoice/` -- OmniVoice-rendered evaluation set, `test` split
- `msner/`     -- MSNER 24 kHz set, emitted as a `test` split

## Records

One JSON object per line, with the fields:

    sample_id, text, named_entity, entity_category, language_1, language_2,
    full_text_audio_path, named_entity_audio_path, source_file, phoneme,
    persona, judge_evaluation, generation_output, refinement_output, intermediate

Records are verbatim copies of the source rows apart from the two audio path
fields, which are rewritten to be **relative to the bundle directory**:

    import json, os
    bundle = "main"
    for line in open(f"{bundle}/test/de_en.jsonl", encoding="utf-8"):
        rec = json.loads(line)
        # -> main/audio/xxx.wav
        wav = os.path.join(bundle, rec["full_text_audio_path"])

`named_entity_audio_path` is an empty string throughout the `msner` bundle -- that
source has no isolated named-entity audio. It is always populated in the other two.

Every sampled row was checked at build time: the referenced wavs exist, are
non-empty and are readable. Re-check any bundle with:

    python -m speech_data_gen.scripts.sample_submission_bundle \
        --verify-only <bundle_dir>
"""


def verify_bundle(bundle_dir: Path, check_header: bool) -> int:
    """Re-read an emitted bundle and confirm every audio reference resolves."""
    bundle_dir = _resolve(bundle_dir)
    if not bundle_dir.is_dir():
        raise SystemExit(f"bundle dir not found: {bundle_dir}")

    files = sorted(p for p in bundle_dir.glob("*/*.jsonl"))
    if not files:
        raise SystemExit(f"no <split>/<pair>.jsonl files under {bundle_dir}")

    problems: List[str] = []
    rows = 0

    for fp in files:
        seen_ids = set()
        for lineno, line in enumerate(fp.open(encoding="utf-8"), start=1):
            if not line.strip():
                continue
            rows += 1
            rec = json.loads(line)

            sid = rec.get("sample_id")
            if sid in seen_ids:
                problems.append(f"{fp}:{lineno}: duplicate sample_id {sid!r}")
            seen_ids.add(sid)

            for field in (FULL_AUDIO_FIELD, NE_AUDIO_FIELD):
                path_str = rec.get(field, "")
                if not path_str:
                    if field == FULL_AUDIO_FIELD:
                        problems.append(f"{fp}:{lineno}: empty {field}")
                    continue
                if Path(path_str).is_absolute() or not path_str.startswith(
                    f"{AUDIO_DIR_NAME}/"
                ):
                    problems.append(
                        f"{fp}:{lineno}: {field} is not bundle-relative: {path_str}"
                    )
                    continue
                target = bundle_dir / path_str
                if not target.is_file():
                    problems.append(f"{fp}:{lineno}: {field} missing: {target}")
                elif target.stat().st_size == 0:
                    problems.append(f"{fp}:{lineno}: {field} zero bytes: {target}")
                elif check_header:
                    try:
                        with wave.open(str(target), "rb") as wf:
                            if wf.getnframes() == 0:
                                problems.append(
                                    f"{fp}:{lineno}: {field} "
                                    f"wav has no frames: {target}"
                                )
                    except Exception as exc:
                        problems.append(
                            f"{fp}:{lineno}: {field} unreadable wav ({exc}): {target}"
                        )

        logger.info(f"verify {fp.relative_to(bundle_dir)}: {len(seen_ids)} rows")

    if problems:
        for msg in problems[:50]:
            logger.error(msg)
        logger.error(f"{bundle_dir}: {len(problems)} problem(s) across {rows} rows")
        return 1

    logger.info(f"{bundle_dir}: OK -- {rows} rows, all audio references resolve")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sample per-pair rows and copy their audio into submission bundles"
    )
    p.add_argument(
        "--bundle",
        choices=BUNDLES + ("all",),
        default="all",
        help="Which dataset bundle to build (default: all)",
    )
    p.add_argument(
        "--data-root",
        default="data",
        help="Directory holding split/, split_voxtral/, msner_24k/ (default: data)",
    )
    p.add_argument(
        "--audio-root",
        default=None,
        help="Base the record audio paths resolve against. Those paths are stored "
        "repo-root-relative (data/audio_.../x.wav), so this defaults to the parent "
        "of --data-root.",
    )
    p.add_argument(
        "--out-dir",
        default="data/submission",
        help="Where the bundles are written (default: data/submission)",
    )
    p.add_argument(
        "--per-pair",
        type=int,
        default=200,
        help="Rows to sample per language pair per split (default: 200)",
    )
    p.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    p.add_argument(
        "--no-check-audio-header",
        action="store_true",
        help="Only check that audio exists and is non-empty; skip the wav header read",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be sampled and copied without writing anything",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into a bundle directory that already has contents",
    )
    p.add_argument(
        "--verify-only",
        metavar="BUNDLE_DIR",
        help="Skip sampling; re-check an already-built bundle directory and exit",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.verify_only:
        return verify_bundle(Path(args.verify_only), not args.no_check_audio_header)

    if args.per_pair < 1:
        raise SystemExit(f"--per-pair must be >= 1, got {args.per_pair}")

    data_root = _resolve(Path(args.data_root))
    if not data_root.is_dir():
        raise SystemExit(f"data root not found: {data_root}")

    audio_root = (
        _resolve(Path(args.audio_root)) if args.audio_root else data_root.parent
    )
    if not audio_root.is_dir():
        raise SystemExit(f"audio root not found: {audio_root}")

    bundles = BUNDLES if args.bundle == "all" else (args.bundle,)
    for bundle in bundles:
        build_bundle(bundle, args, data_root, audio_root)

    if not args.dry_run:
        out_dir = _resolve(Path(args.out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "README.md").write_text(README_TEXT, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
