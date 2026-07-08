#!/usr/bin/env python3
"""Cross-lingual retrieval analysis for the multilingual bias experiment.

Focus: the 19370 bias list, the only one whose entities mix English (test),
German, Spanish and French -- so it is where other-language entries can
"confuse" retrieval. Every sample's correct target entity is English, embedded
in a de/es/fr/it sentence; the audio's spoken language (`language_code`) is the
"main" language.

Analyses (all per audio language unless noted):

[1] RECALL & RANK -- recall@1/@3/@5, MRR and the rank distribution of the
    correct target entity. Confirms retrieval of the *correct* entity.

[2] RECALL CROSS-TAB -- recall@k for each audio-language x entity-category cell.
    `it` (no native entities in the list) acts as a control against de/es/fr.

[3] MISS-CASE LANGUAGE COMPOSITION -- restricted to audios whose correct entity
    was NOT retrieved. For those, the language mix of the top-k (main / English /
    other, relative to the audio), the ENRICHMENT of each bucket over its share
    of the bias list (retrieved-share / list-share), and a per-audio label
    distribution (only-main / main+English / only-English / has-other-language).

[4] MISS-CASE TYPE -- in misses, what share of the wrong retrievals still match
    the correct entity category.

[5] SCORE / CONFUSABILITY -- mean top-1 similarity for hits vs misses, and, for
    hits, the margin between the correct entity's score and the best distractor.

A named entity's language is decided by its block in the bias list
[ test(en) | de | es | fr ], whose sizes come from the manifest.

Example:
    python analyze_retrieval_log.py --plot-dir charts/ --summary-out summary.json
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")  # headless backend; set before importing pyplot
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Defaults (overridable on the command line)
# ---------------------------------------------------------------------------
BIAS_LISTS_DIR = "/home/vscode/speech-data-gen/data/split/bias_lists_multilingual"
MANIFEST_PATH = os.path.join(BIAS_LISTS_DIR, "manifest.json")
TEST_DIR = "/home/vscode/speech-data-gen/data/split/test"
TEST_FILES = ["de_en.jsonl", "es_en.jsonl", "fr_en.jsonl", "it_en.jsonl"]
DEFAULT_LOG = ("/home/vscode/speech-data-gen/data/split/"
               "bias_experiment_multilingual/retrieval_log_bias_19370.jsonl")

TEST_LANG_LABEL = "en"   # the bias-list "test" block is all English
UNKNOWN = "unknown"

# Composition buckets (relative to the audio's language) and per-audio labels.
MAIN, ENGLISH, OTHER = "main", "English", "other"
BUCKETS = [MAIN, ENGLISH, OTHER]
BUCKET_COLOR = {MAIN: "#4C78A8", ENGLISH: "#59A14F", OTHER: "#E15759"}

ONLY_MAIN, MAIN_EN, ONLY_EN, HAS_OTHER = (
    "only-main", "main+English", "only-English", "has-other-lang")
LABELS = [ONLY_MAIN, MAIN_EN, ONLY_EN, HAS_OTHER]
LABEL_COLOR = {ONLY_MAIN: "#4C78A8", MAIN_EN: "#72B7B2",
               ONLY_EN: "#59A14F", HAS_OTHER: "#E15759"}


def pct(part, whole):
    return 100.0 * part / whole if whole else 0.0


def safe_div(a, b):
    return a / b if b else 0.0


def infer_list_key(log_path):
    """Infer the bias-list key ('5k', '10k', '19370', ...) from a log filename."""
    m = re.search(r"retrieval_log_bias_([0-9a-zA-Z]+)\.jsonl$", os.path.basename(log_path))
    return m.group(1) if m else None


def load_name_to_lang(bias_list_path, breakdown):
    """Map every bias-list entity name -> its language label, in one pass."""
    blocks = [(TEST_LANG_LABEL if lang == "test" else lang, cnt)
              for lang, cnt in breakdown.items() if cnt > 0]
    name_to_lang = {}
    bi, used = 0, 0  # current block index, names consumed from it
    with open(bias_list_path) as fh:
        for line in fh:
            while bi < len(blocks) and used == blocks[bi][1]:
                bi, used = bi + 1, 0
            name_to_lang[json.loads(line)["named_entity"]] = (
                blocks[bi][0] if bi < len(blocks) else UNKNOWN)
            used += 1
    return name_to_lang


def load_ground_truth(test_dir, test_files):
    """Map sample_id -> (named_entity, entity_category) from the test data."""
    gt = {}
    for fname in test_files:
        path = os.path.join(test_dir, fname)
        if not os.path.exists(path):
            print(f"[warn] test file not found: {path}", file=sys.stderr)
            continue
        with open(path) as fh:
            for line in fh:
                d = json.loads(line)
                gt[d["sample_id"]] = (d["named_entity"], d["entity_category"])
    return gt


def classify_label(has_main, has_en, has_other):
    """Categorical label for one audio's top-k language mix."""
    if has_other:
        return HAS_OTHER
    if has_main and has_en:
        return MAIN_EN
    if has_en:
        return ONLY_EN
    if has_main:
        return ONLY_MAIN
    return UNKNOWN


def base_shares(breakdown, size, main_lang):
    """List-composition shares for a given main (audio) language."""
    en = safe_div(breakdown.get("test", 0), size)
    main = safe_div(breakdown.get(main_lang, 0), size)
    return {MAIN: main, ENGLISH: en, OTHER: max(0.0, 1.0 - en - main)}


def analyze(log_path, manifest, bias_lists_dir, gt, per_sample_out=None, list_key=None):
    list_key = list_key or infer_list_key(log_path)
    if list_key not in manifest.get("lists", {}):
        raise ValueError(
            f"Could not resolve bias-list key for {log_path!r} "
            f"(got {list_key!r}); pass --list-key explicitly."
        )
    info = manifest["lists"][list_key]
    bias_list_path = info.get("path") or os.path.join(bias_lists_dir, f"bias_list_{list_key}.jsonl")
    name_to_lang = load_name_to_lang(bias_list_path, info["breakdown"])

    # [1] recall / rank, keyed by audio language.
    rank_stats = defaultdict(lambda: {"r1": 0, "r3": 0, "r5": 0, "mrr": 0.0,
                                      "n": 0, "hist": Counter()})
    # [2] cross-tab recall: (audio_lang, category) -> [hits, n]
    ct = defaultdict(lambda: [0, 0])
    # [3]/[4] miss-only accumulators, keyed by audio language.
    miss_comp = defaultdict(lambda: {MAIN: 0, ENGLISH: 0, OTHER: 0, "slots": 0, "audios": 0})
    miss_labels = defaultdict(Counter)
    miss_type = defaultdict(lambda: [0, 0])   # audio_lang -> [same_type_slots, slots]
    # [5] scores, keyed by audio language.
    score = defaultdict(lambda: {"hit_n": 0, "hit_top1": 0.0, "miss_n": 0,
                                 "miss_top1": 0.0, "margin_sum": 0.0, "margin_n": 0})
    n_rows = n_skipped = k_max = 0

    ps_fh = open(per_sample_out, "w") if per_sample_out else None
    try:
        with open(log_path) as fh:
            for line in fh:
                row = json.loads(line)
                retrieved = row.get("retrieved_entities", [])
                k = len(retrieved)
                if k == 0:
                    n_skipped += 1
                    continue
                n_rows += 1
                k_max = max(k_max, k)

                audio_lang = row.get("language_code", UNKNOWN)
                correct_entity, correct_type = gt.get(row["sample_id"], (None, None))

                # Rank of the correct entity (retrieved are score-sorted desc); 0 = miss.
                rank = next((i + 1 for i, e in enumerate(retrieved)
                             if e["name"] == correct_entity), 0)
                hit = rank > 0

                # [1] recall / rank
                rs = rank_stats[audio_lang]
                rs["n"] += 1
                rs["hist"][rank] += 1
                if hit:
                    rs["r1"] += rank == 1
                    rs["r3"] += rank <= 3
                    rs["r5"] += rank <= k
                    rs["mrr"] += 1.0 / rank
                # [2] cross-tab
                if correct_type is not None:
                    cell = ct[(audio_lang, correct_type)]
                    cell[0] += hit
                    cell[1] += 1

                # Composition + type + scores in one pass over the top-k.
                n_main = n_en = n_other = same_type = 0
                for e in retrieved:
                    elang = name_to_lang.get(e["name"], UNKNOWN)
                    if elang == audio_lang:
                        n_main += 1
                    elif elang == TEST_LANG_LABEL:
                        n_en += 1
                    else:
                        n_other += 1
                    if correct_type is not None and e.get("entity_type") == correct_type:
                        same_type += 1

                # [3]/[4] miss-only breakdown
                if not hit:
                    mc = miss_comp[audio_lang]
                    mc[MAIN] += n_main
                    mc[ENGLISH] += n_en
                    mc[OTHER] += n_other
                    mc["slots"] += k
                    mc["audios"] += 1
                    miss_labels[audio_lang][classify_label(n_main > 0, n_en > 0, n_other > 0)] += 1
                    mt = miss_type[audio_lang]
                    mt[0] += same_type
                    mt[1] += k

                # [5] scores
                sc = score[audio_lang]
                top1 = retrieved[0].get("similarity_score", 0.0)
                if hit:
                    sc["hit_n"] += 1
                    sc["hit_top1"] += top1
                    correct_score = retrieved[rank - 1].get("similarity_score", 0.0)
                    others = [e.get("similarity_score", 0.0)
                              for i, e in enumerate(retrieved) if i != rank - 1]
                    if others:
                        sc["margin_sum"] += correct_score - max(others)
                        sc["margin_n"] += 1
                else:
                    sc["miss_n"] += 1
                    sc["miss_top1"] += top1

                if ps_fh:
                    ps_fh.write(json.dumps({
                        "sample_id": row["sample_id"],
                        "audio_language": audio_lang,
                        "correct_entity_type": correct_type,
                        "num_retrieved": k,
                        "rank": rank,
                        "hit": hit,
                        "main_count": n_main,
                        "english_count": n_en,
                        "other_count": n_other,
                        "same_type_count": same_type if correct_type is not None else None,
                        "top1_score": top1,
                    }) + "\n")
    finally:
        if ps_fh:
            ps_fh.close()

    return {
        "list_key": list_key,
        "bias_list_path": bias_list_path,
        "breakdown": info["breakdown"],
        "size": info["size"],
        "n_rows": n_rows,
        "n_skipped": n_skipped,
        "k_max": k_max,
        "rank_stats": rank_stats,
        "ct": ct,
        "miss_comp": miss_comp,
        "miss_labels": miss_labels,
        "miss_type": miss_type,
        "score": score,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _cats(res):
    return sorted({cat for (_, cat) in res["ct"]})


def print_report(res):
    k = res["k_max"]
    langs = sorted(res["rank_stats"])
    print("=" * 88)
    print(f"Cross-lingual retrieval analysis  (list={res['list_key']}, top-{k})")
    print(f"bias list : {res['bias_list_path']}")
    line = f"audios    : {res['n_rows']} analyzed"
    if res["n_skipped"]:
        line += f", {res['n_skipped']} skipped (no retrievals)"
    print(line)
    print("=" * 88)

    # [1] recall / rank
    print(f"\n[1] RECALL & RANK of the correct entity, by audio language")
    print(f"    {'lang':<6}{'audios':>8}{'R@1':>8}{'R@3':>8}{'R@5':>8}{'MRR':>8}   rank dist (1..{k},miss)")
    for l in langs:
        rs = res["rank_stats"][l]
        n = rs["n"]
        dist = " ".join(f"{r}:{rs['hist'].get(r, 0)}" for r in list(range(1, k + 1)) + [0])
        print(f"    {l:<6}{n:>8}{pct(rs['r1'], n):>7.1f}%{pct(rs['r3'], n):>7.1f}%"
              f"{pct(rs['r5'], n):>7.1f}%{safe_div(rs['mrr'], n):>8.3f}   {dist}")

    # [2] cross-tab recall@k
    cats = _cats(res)
    print(f"\n[2] RECALL@{k} CROSS-TAB  (audio language x entity category)")
    print("    " + f"{'lang':<6}" + "".join(f"{c:>10}" for c in cats))
    for l in langs:
        cells = []
        for c in cats:
            h, n = res["ct"].get((l, c), [0, 0])
            cells.append(f"{pct(h, n):>9.1f}%" if n else f"{'-':>10}")
        print("    " + f"{l:<6}" + "".join(cells))

    # [3] miss-case language composition + enrichment
    print(f"\n[3] MISS-CASE LANGUAGE COMPOSITION  (audios where correct entity NOT in top-{k})")
    print(f"    {'lang':<6}{'misses':>8}   share of top-k (enrichment vs list base rate)")
    for l in langs:
        mc = res["miss_comp"].get(l)
        if not mc or mc["slots"] == 0:
            print(f"    {l:<6}{0:>8}   (no misses)")
            continue
        base = base_shares(res["breakdown"], res["size"], l)
        parts = []
        for b in BUCKETS:
            share = safe_div(mc[b], mc["slots"])
            enr = safe_div(share, base[b]) if base[b] else float("nan")
            parts.append(f"{b}={share * 100:4.1f}% ({enr:.2f}x)")
        print(f"    {l:<6}{mc['audios']:>8}   " + "  ".join(parts))
    print(f"\n    per-audio miss label distribution (% of misses):")
    print("    " + f"{'lang':<6}" + "".join(f"{lab:>16}" for lab in LABELS))
    for l in langs:
        lc = res["miss_labels"].get(l, Counter())
        tot = sum(lc.values())
        print("    " + f"{l:<6}" + "".join(f"{pct(lc.get(lab, 0), tot):>15.1f}%" for lab in LABELS))

    # [4] miss-case type
    print(f"\n[4] MISS-CASE TYPE  (share of wrong retrievals still in the correct category)")
    for l in langs:
        s, n = res["miss_type"].get(l, [0, 0])
        print(f"    {l:<6} {pct(s, n):5.1f}%  ({s}/{n} slots)" if n else f"    {l:<6} (no misses)")

    # [5] scores / confusability
    print(f"\n[5] SCORE / CONFUSABILITY, by audio language")
    print(f"    {'lang':<6}{'top1(hit)':>11}{'top1(miss)':>12}{'hit margin':>12}")
    for l in langs:
        sc = res["score"][l]
        hit_t1 = safe_div(sc["hit_top1"], sc["hit_n"])
        miss_t1 = safe_div(sc["miss_top1"], sc["miss_n"])
        margin = safe_div(sc["margin_sum"], sc["margin_n"])
        print(f"    {l:<6}{hit_t1:>11.3f}{miss_t1:>12.3f}{margin:>12.3f}")
    print()


def result_to_json(res):
    k = res["k_max"]
    langs = sorted(res["rank_stats"])
    cats = _cats(res)
    out = {
        "list_key": res["list_key"],
        "bias_list_path": res["bias_list_path"],
        "n_audios": res["n_rows"],
        "n_skipped": res["n_skipped"],
        "top_k": k,
        "recall_rank": {}, "recall_crosstab": {}, "miss_composition": {},
        "miss_type_match": {}, "score": {},
    }
    for l in langs:
        rs = res["rank_stats"][l]
        n = rs["n"]
        out["recall_rank"][l] = {
            "audios": n,
            "recall_at_1": round(pct(rs["r1"], n), 2),
            "recall_at_3": round(pct(rs["r3"], n), 2),
            "recall_at_5": round(pct(rs["r5"], n), 2),
            "mrr": round(safe_div(rs["mrr"], n), 4),
            "rank_counts": {str(r): rs["hist"].get(r, 0) for r in list(range(1, k + 1)) + [0]},
        }
        out["recall_crosstab"][l] = {
            c: round(pct(*res["ct"][(l, c)]), 2) for c in cats if (l, c) in res["ct"]}
        mc = res["miss_comp"].get(l)
        if mc and mc["slots"]:
            base = base_shares(res["breakdown"], res["size"], l)
            lc = res["miss_labels"].get(l, Counter())
            tot = sum(lc.values())
            out["miss_composition"][l] = {
                "misses": mc["audios"],
                "share_pct": {b: round(pct(mc[b], mc["slots"]), 2) for b in BUCKETS},
                "enrichment": {b: round(safe_div(safe_div(mc[b], mc["slots"]), base[b]), 3)
                               for b in BUCKETS},
                "label_pct": {lab: round(pct(lc.get(lab, 0), tot), 2) for lab in LABELS},
            }
        s, tn = res["miss_type"].get(l, [0, 0])
        out["miss_type_match"][l] = round(pct(s, tn), 2) if tn else None
        sc = res["score"][l]
        out["score"][l] = {
            "top1_hit": round(safe_div(sc["hit_top1"], sc["hit_n"]), 4),
            "top1_miss": round(safe_div(sc["miss_top1"], sc["miss_n"]), 4),
            "hit_margin": round(safe_div(sc["margin_sum"], sc["margin_n"]), 4),
        }
    return out


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _stacked(ax, groups, series, title, ylabel, ymax=100):
    x = list(range(len(groups)))
    bottoms = [0.0] * len(groups)
    for label, vals, color in series:
        ax.bar(x, vals, bottom=bottoms, color=color, edgecolor="white", linewidth=0.5, label=label)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax)
    ax.set_title(title)
    ax.legend(fontsize=8)


def plot_recall(res, out_path):
    langs = sorted(res["rank_stats"])
    k = res["k_max"]
    x = list(range(len(langs)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Grouped recall@1/3/5.
    width = 0.25
    for i, (metric, color) in enumerate([("r1", "#4C78A8"), ("r3", "#72B7B2"), ("r5", "#59A14F")]):
        vals = [pct(res["rank_stats"][l][metric], res["rank_stats"][l]["n"]) for l in langs]
        ax1.bar([xi + (i - 1) * width for xi in x], vals, width,
                label=metric.replace("r", "R@"), color=color)
    ax1.set_xticks(x)
    ax1.set_xticklabels(langs)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("% of audios")
    ax1.set_title("Correct-entity recall")
    ax1.legend(fontsize=8)

    # Rank distribution stacked (rank 1..k then miss).
    cmap = plt.get_cmap("RdYlGn_r")
    series = []
    ranks = list(range(1, k + 1)) + [0]
    for j, r in enumerate(ranks):
        label = "miss" if r == 0 else f"rank {r}"
        color = "#B0B0B0" if r == 0 else cmap(j / max(1, k))
        vals = [pct(res["rank_stats"][l]["hist"].get(r, 0), res["rank_stats"][l]["n"]) for l in langs]
        series.append((label, vals, color))
    _stacked(ax2, langs, series, "Rank distribution", "% of audios")

    fig.suptitle(f"Recall & rank  (bias list {res['list_key']})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_crosstab(res, out_path):
    langs = sorted(res["rank_stats"])
    cats = _cats(res)
    mat = [[pct(*res["ct"][(l, c)]) if (l, c) in res["ct"] else float("nan") for c in cats]
           for l in langs]
    fig, ax = plt.subplots(figsize=(1.1 * len(cats) + 3, 0.8 * len(langs) + 2))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, rotation=30, ha="right")
    ax.set_yticks(range(len(langs)))
    ax.set_yticklabels(langs)
    for i in range(len(langs)):
        for j in range(len(cats)):
            v = mat[i][j]
            if v == v:  # not NaN
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="black" if 25 < v < 85 else "white")
    fig.colorbar(im, ax=ax, label="recall@k %")
    ax.set_title(f"Recall@{res['k_max']}: audio language x entity category  ({res['list_key']})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_miss(res, out_path):
    langs = [l for l in sorted(res["miss_comp"]) if res["miss_comp"][l]["slots"] > 0]
    if not langs:
        return
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

    # Composition share.
    comp_series = [(b, [pct(res["miss_comp"][l][b], res["miss_comp"][l]["slots"]) for l in langs],
                    BUCKET_COLOR[b]) for b in BUCKETS]
    _stacked(ax1, langs, comp_series, "Miss-case top-k language mix", "% of top-k")

    # Enrichment (retrieved share / list base rate), reference line at 1.0.
    x = list(range(len(langs)))
    width = 0.25
    for i, b in enumerate(BUCKETS):
        vals = []
        for l in langs:
            mc = res["miss_comp"][l]
            base = base_shares(res["breakdown"], res["size"], l)[b]
            vals.append(safe_div(safe_div(mc[b], mc["slots"]), base) if base else 0.0)
        ax2.bar([xi + (i - 1) * width for xi in x], vals, width, label=b, color=BUCKET_COLOR[b])
    ax2.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_xticks(x)
    ax2.set_xticklabels(langs)
    ax2.set_ylabel("enrichment (x base rate)")
    ax2.set_title("Bucket enrichment vs list base rate")
    ax2.legend(fontsize=8)

    # Per-audio label distribution.
    label_series = [(lab, [pct(res["miss_labels"][l].get(lab, 0), sum(res["miss_labels"][l].values()))
                           for l in langs], LABEL_COLOR[lab]) for lab in LABELS]
    _stacked(ax3, langs, label_series, "Miss-case per-audio label", "% of misses")

    fig.suptitle(f"Miss-case language composition  (bias list {res['list_key']})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_score(res, out_path):
    langs = sorted(res["score"])
    x = list(range(len(langs)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    width = 0.38
    hit = [safe_div(res["score"][l]["hit_top1"], res["score"][l]["hit_n"]) for l in langs]
    miss = [safe_div(res["score"][l]["miss_top1"], res["score"][l]["miss_n"]) for l in langs]
    ax1.bar([xi - width / 2 for xi in x], hit, width, label="hit", color="#59A14F")
    ax1.bar([xi + width / 2 for xi in x], miss, width, label="miss", color="#E15759")
    ax1.set_xticks(x)
    ax1.set_xticklabels(langs)
    ax1.set_ylabel("mean top-1 similarity")
    ax1.set_title("Top-1 score: hit vs miss")
    ax1.legend(fontsize=8)

    margin = [safe_div(res["score"][l]["margin_sum"], res["score"][l]["margin_n"]) for l in langs]
    bars = ax2.bar(x, margin, color="#4C78A8")
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(langs)
    ax2.set_ylabel("correct - best distractor")
    ax2.set_title("Hit margin (higher = correct clearly on top)")
    for b, v in zip(bars, margin):
        ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center",
                 va="bottom" if v >= 0 else "top", fontsize=8)

    fig.suptitle(f"Score / confusability  (bias list {res['list_key']})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def make_plots(res, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)
    key = res["list_key"]
    plot_recall(res, os.path.join(plot_dir, f"{key}_recall.png"))
    plot_crosstab(res, os.path.join(plot_dir, f"{key}_crosstab.png"))
    plot_miss(res, os.path.join(plot_dir, f"{key}_miss.png"))
    plot_score(res, os.path.join(plot_dir, f"{key}_score.png"))
    print(f"[info] charts written to {plot_dir}/{key}_{{recall,crosstab,miss,score}}.png",
          file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", nargs="+", default=[DEFAULT_LOG],
                    help="One or more retrieval_log_bias_*.jsonl files (default: 19370).")
    ap.add_argument("--manifest", default=MANIFEST_PATH)
    ap.add_argument("--bias-lists-dir", default=BIAS_LISTS_DIR)
    ap.add_argument("--test-dir", default=TEST_DIR)
    ap.add_argument("--test-files", nargs="+", default=TEST_FILES)
    ap.add_argument("--list-key", default=None,
                    help="Bias-list key (e.g. 19370) if it cannot be inferred from the filename.")
    ap.add_argument("--per-sample-out", default=None,
                    help="Optional JSONL path for per-audio metrics.")
    ap.add_argument("--summary-out", default=None, help="Optional JSON path for the summary.")
    ap.add_argument("--plot-dir", default=None, help="Optional directory for charts.")
    args = ap.parse_args()

    if args.list_key and len(args.log) > 1:
        ap.error("--list-key can only be used with a single --log file.")

    with open(args.manifest) as fh:
        manifest = json.load(fh)
    gt = load_ground_truth(args.test_dir, args.test_files)
    print(f"[info] loaded {len(gt)} ground-truth samples", file=sys.stderr)

    multi = len(args.log) > 1
    summaries = []
    for log_path in args.log:
        ps_out = None
        if args.per_sample_out:
            base, ext = os.path.splitext(args.per_sample_out)
            ps_out = f"{base}_{infer_list_key(log_path) or 'log'}{ext}" if multi else args.per_sample_out
        res = analyze(log_path, manifest, args.bias_lists_dir, gt,
                      per_sample_out=ps_out, list_key=args.list_key)
        print_report(res)
        if ps_out:
            print(f"[info] per-sample metrics written to {ps_out}", file=sys.stderr)
        if args.plot_dir:
            make_plots(res, args.plot_dir)
        summaries.append(result_to_json(res))

    if args.summary_out:
        with open(args.summary_out, "w") as fh:
            json.dump(summaries if multi else summaries[0], fh, indent=2)
        print(f"[info] summary written to {args.summary_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
