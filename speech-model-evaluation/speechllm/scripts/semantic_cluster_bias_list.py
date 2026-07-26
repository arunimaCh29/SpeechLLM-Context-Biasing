#!/usr/bin/env python3
"""Semantic-overlap analysis of a multilingual bias list.

Embeds every ``named_entity`` with the SONAR text encoder (cross-lingual, so
e.g. English "cancer" and German "Krebs" land together), computes one GPU
k-nearest-neighbour graph, and from that single graph produces a panel of
charts built to answer *how semantically redundant / confusable is the list,
and where*:

  1. nn_similarity.png   -- nearest-neighbour cosine distribution (ECDF + hist),
                            overall and per language. "How many entities have a
                            semantic near-duplicate."
  2. confusability.png   -- per-entity count of neighbours with cosine >= tau.
                            The retrieval view: entities with many close
                            neighbours are the ones biasing will confuse.
  3. cluster_language_heatmap.png -- clusters x language (and x category). Where
                            overlap concentrates and which clusters are
                            cross-lingual.
  4. threshold_sweep.png -- distinct meanings (connected components) and
                            redundant entities as a function of the cosine
                            threshold. How much the list collapses under dedup.
  5. top_duplicate_groups.png -- the largest near-duplicate groups drawn as
                            graphs, nodes coloured by language, for eyeballing
                            the actual overlaps.
  6. density_facets.png  -- 2x2 UMAP density (hexbin) per language; overlap =
                            where languages' densities coincide.
  scatter_by_language.html -- interactive UMAP scatter (hover = entity/cat/cluster).

Data outputs: near_duplicates.csv, duplicate_groups.json, cluster_summary.json.

Run (from the speech-model-evaluation poetry env, which has SONAR + CUDA):
  poetry run python -m speechllm.scripts.semantic_cluster_bias_list
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Manifest breakdown order -> SONAR/FLORES-200 source language code.
# The bias list is laid out as consecutive blocks in exactly this order.
LANG_ORDER = ["test", "de", "es", "fr"]
SONAR_LANG = {
    "test": "eng_Latn",  # the shared English test core
    "de": "deu_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
}
# Stable, colour-blind-friendly colours for the four language blocks.
LANG_COLORS = {
    "test": "#4C78A8",  # blue
    "de": "#F58518",  # orange
    "es": "#54A24B",  # green
    "fr": "#E45756",  # red
}
DEFAULT_DATA_DIR = Path(
    "/home/vscode/speech-data-gen/data/split/bias_lists_multilingual"
)


# --------------------------------------------------------------------------- IO
def load_entities(list_path: Path) -> list[dict]:
    """Read the bias-list JSONL into a list of row dicts (order preserved)."""
    rows: list[dict] = []
    with open(list_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No entities found in {list_path}")
    return rows


def assign_languages(n_rows: int, manifest_path: Path, list_key: str) -> list[str]:
    """Per-row language label from the manifest block breakdown."""
    manifest = json.loads(manifest_path.read_text())
    if list_key not in manifest.get("lists", {}):
        raise KeyError(
            f"List key {list_key!r} not in manifest; available: "
            f"{list(manifest.get('lists', {}))}"
        )
    breakdown = manifest["lists"][list_key]["breakdown"]
    labels: list[str] = []
    for lang in LANG_ORDER:
        labels.extend([lang] * int(breakdown.get(lang, 0)))
    if len(labels) != n_rows:
        raise ValueError(
            f"Manifest breakdown sums to {len(labels)} but the list has "
            f"{n_rows} rows. Breakdown={breakdown}. Check --list-key."
        )
    return labels


# --------------------------------------------------------------------- embedding
def _cache_key(entities: list[str], model: str) -> str:
    h = hashlib.sha1(model.encode())
    for e in entities:
        h.update(e.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def embed_entities(
    entities: list[str],
    languages: list[str],
    model_name: str,
    device: str,
    cache_path: Path | None,
    recompute: bool,
    batch_size: int,
) -> np.ndarray:
    """SONAR text embeddings, batched per language for the correct src_lang."""
    if cache_path and cache_path.exists() and not recompute:
        cached = np.load(cache_path, allow_pickle=True).item()
        if cached.get("key") == _cache_key(entities, model_name):
            print(f"[embed] loaded cached embeddings from {cache_path}")
            return cached["emb"].astype(np.float32)
        print("[embed] cache key mismatch -> recomputing")

    import torch
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[embed] SONAR '{model_name}' on {device} ({dtype}) for {len(entities)}")

    pipeline = TextToEmbeddingModelPipeline(
        encoder=model_name, tokenizer=model_name,
        device=torch.device(device), dtype=dtype,
    )
    emb = np.zeros((len(entities), 1024), dtype=np.float32)
    by_lang: dict[str, list[int]] = defaultdict(list)
    for i, lang in enumerate(languages):
        by_lang[lang].append(i)
    for lang, idxs in by_lang.items():
        src = SONAR_LANG[lang]
        texts = [entities[i] for i in idxs]
        print(f"[embed]   {lang} ({src}): {len(texts)} entities")
        vecs = pipeline.predict(texts, source_lang=src, batch_size=batch_size)
        emb[idxs] = vecs.cpu().numpy().astype(np.float32)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, {"key": _cache_key(entities, model_name), "emb": emb},
                allow_pickle=True)
        print(f"[embed] cached embeddings to {cache_path}")
    return emb


def l2_normalize(emb: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return emb / norms


# --------------------------------------------------------------------------- kNN
def gpu_knn(
    emb_norm: np.ndarray, k: int, device: str, tile: int = 4096
) -> tuple[np.ndarray, np.ndarray]:
    """Top-``k`` cosine nearest neighbours on the GPU (falls back to CPU torch).

    ``emb_norm`` must be L2-normalized so a dot product is the cosine
    similarity. Returns ``(dist, idx)`` with ``dist = 1 - cosine``, shape
    ``(N, k)``; column 0 is the point itself. Row-tiled to bound memory.
    """
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(emb_norm)).to(
        device=device, dtype=torch.float32
    )
    n = x.shape[0]
    k = min(k, n)
    idx = np.empty((n, k), dtype=np.int64)
    dist = np.empty((n, k), dtype=np.float32)
    xt = x.T.contiguous()
    print(f"[knn] top-{k} cosine neighbours for {n} points on {device}")
    for s in range(0, n, tile):
        e = min(s + tile, n)
        sims = x[s:e] @ xt
        vals, cols = sims.topk(k, dim=1, largest=True)
        idx[s:e] = cols.cpu().numpy()
        dist[s:e] = (1.0 - vals).clamp_min_(0.0).cpu().numpy()
    del x, xt
    if device == "cuda":
        torch.cuda.empty_cache()
    return dist, idx


def _sparse_knn_distance(knn_dist: np.ndarray, knn_idx: np.ndarray, n: int):
    """Symmetric sparse cosine-distance graph from a kNN result (self dropped)."""
    from scipy.sparse import csr_matrix

    rows = np.repeat(np.arange(n), knn_idx.shape[1] - 1)
    cols = knn_idx[:, 1:].reshape(-1)
    data = np.maximum(knn_dist[:, 1:].reshape(-1), 1e-6).astype(np.float32)
    mat = csr_matrix((data, (rows, cols)), shape=(n, n))
    return mat.maximum(mat.T)


def cluster(
    emb_norm: np.ndarray,
    min_cluster_size: int,
    min_samples: int | None,
    knn: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """HDBSCAN -> labels (-1 = noise). Uses the GPU kNN graph when provided."""
    from sklearn.cluster import HDBSCAN

    if knn is not None:
        graph = _sparse_knn_distance(knn[0], knn[1], emb_norm.shape[0])
        labels = HDBSCAN(
            min_cluster_size=min_cluster_size, min_samples=min_samples,
            metric="precomputed",
        ).fit_predict(graph)
    else:
        labels = HDBSCAN(
            min_cluster_size=min_cluster_size, min_samples=min_samples,
            metric="euclidean",
        ).fit_predict(emb_norm)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"[cluster] {n_clusters} clusters, {int((labels == -1).sum())} noise")
    return labels


# ----------------------------------------------------------------- overlap stats
def near_duplicate_pairs(
    knn_dist: np.ndarray, knn_idx: np.ndarray, entities: list[str],
    languages: list[str], categories: list[str], threshold: float,
) -> list[dict]:
    """Unique entity pairs with cosine >= threshold, from the kNN graph."""
    seen: set[tuple[int, int]] = set()
    pairs: list[dict] = []
    n = len(entities)
    for i in range(n):
        for d, j in zip(knn_dist[i, 1:], knn_idx[i, 1:]):
            j = int(j)
            cos = 1.0 - float(d)
            if cos < threshold:
                break  # neighbours are sorted, rest are further
            a, b = (i, j) if i < j else (j, i)
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            pairs.append({
                "cosine": round(cos, 4),
                "cross_lingual": languages[a] != languages[b],
                "entity_a": entities[a], "lang_a": languages[a], "cat_a": categories[a],
                "entity_b": entities[b], "lang_b": languages[b], "cat_b": categories[b],
            })
    pairs.sort(key=lambda p: p["cosine"], reverse=True)
    n_x = sum(1 for p in pairs if p["cross_lingual"])
    print(f"[dups] {len(pairs)} pairs >= {threshold} ({n_x} cross-lingual)")
    return pairs


def confusability_counts(
    knn_dist: np.ndarray, threshold: float
) -> np.ndarray:
    """Per-entity number of neighbours (excl. self) with cosine >= threshold."""
    return ((1.0 - knn_dist[:, 1:]) >= threshold).sum(axis=1)


def duplicate_groups(
    knn_dist: np.ndarray, knn_idx: np.ndarray, threshold: float, n: int
) -> list[np.ndarray]:
    """Connected components of the cosine >= threshold graph (size >= 2)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    sims = 1.0 - knn_dist[:, 1:]
    mask = sims >= threshold
    rows = np.repeat(np.arange(n), knn_idx.shape[1] - 1)[mask.reshape(-1)]
    cols = knn_idx[:, 1:].reshape(-1)[mask.reshape(-1)]
    adj = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(adj, directed=False)
    groups = [np.where(labels == c)[0] for c in range(n_comp)]
    return [g for g in groups if len(g) >= 2]


def project_2d(emb_norm, seed, knn):
    """UMAP -> (N, 2). Reuses the precomputed kNN so it doesn't rebuild it."""
    import umap

    kw = dict(n_components=2, metric="cosine", random_state=seed, n_neighbors=15)
    if knn is not None:
        m = min(15, knn[1].shape[1])
        try:
            reducer = umap.UMAP(precomputed_knn=(knn[1][:, :m], knn[0][:, :m]), **kw)
            return reducer.fit_transform(emb_norm)
        except Exception as exc:  # pragma: no cover - version drift safety
            print(f"[umap] precomputed_knn failed ({exc}); recomputing on CPU")
    return umap.UMAP(**kw).fit_transform(emb_norm)


# -------------------------------------------------------------------------- plots
def _langs_array(languages):
    return np.asarray(languages)


def chart_nn_similarity(knn_dist, languages, threshold, out_path):
    import matplotlib.pyplot as plt

    nn_sim = 1.0 - knn_dist[:, 1]  # nearest *other* entity
    langs = _langs_array(languages)
    fig, (axh, axe) = plt.subplots(1, 2, figsize=(15, 6))

    bins = np.linspace(0, 1, 60)
    axh.hist(nn_sim, bins=bins, color="#888", alpha=0.35, label="all")
    for lang in LANG_ORDER:
        v = nn_sim[langs == lang]
        if len(v):
            axh.hist(v, bins=bins, histtype="step", linewidth=1.8,
                     color=LANG_COLORS[lang], label=f"{lang} (n={len(v)})")
    axh.axvline(threshold, color="k", ls="--", lw=1)
    axh.text(threshold, axh.get_ylim()[1] * 0.95, f" tau={threshold}", va="top")
    axh.set_title("Nearest-neighbour cosine similarity")
    axh.set_xlabel("cosine to nearest other entity")
    axh.set_ylabel("entities")
    axh.legend()

    for lang in ["all"] + LANG_ORDER:
        v = nn_sim if lang == "all" else nn_sim[langs == lang]
        if not len(v):
            continue
        xs = np.sort(v)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        axe.plot(xs, ys, label=lang,
                 color="#333" if lang == "all" else LANG_COLORS[lang],
                 lw=2 if lang == "all" else 1.5)
    axe.axvline(threshold, color="k", ls="--", lw=1)
    frac = float((nn_sim >= threshold).mean())
    axe.set_title(f"ECDF — {frac:.1%} of entities have a neighbour >= {threshold}")
    axe.set_xlabel("cosine to nearest other entity")
    axe.set_ylabel("cumulative fraction")
    axe.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[plot] {out_path}")


def chart_confusability(counts, languages, threshold, out_path):
    import matplotlib.pyplot as plt

    langs = _langs_array(languages)
    cap = int(counts.max())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    bins = np.arange(0, max(cap, 1) + 2) - 0.5
    ax1.hist(counts, bins=bins, color="#4C78A8")
    ax1.set_yscale("log")
    ax1.set_title(f"# neighbours with cosine >= {threshold} (per entity)")
    ax1.set_xlabel("neighbours in retrieval band")
    ax1.set_ylabel("entities (log)")
    n0 = int((counts == 0).sum())
    n1 = int((counts >= 1).sum())
    ax1.text(0.98, 0.95, f"0 neighbours: {n0}\n>=1 neighbour: {n1}",
             transform=ax1.transAxes, ha="right", va="top",
             bbox=dict(boxstyle="round", fc="w", alpha=0.8))

    # fraction of entities with >=1 confusable neighbour, per language
    fracs = [float((counts[langs == lang] >= 1).mean()) if (langs == lang).any()
             else 0.0 for lang in LANG_ORDER]
    ax2.bar(LANG_ORDER, fracs, color=[LANG_COLORS[l] for l in LANG_ORDER])
    ax2.set_ylim(0, 1)
    ax2.set_title(f"Fraction with >=1 neighbour >= {threshold}")
    ax2.set_ylabel("fraction of entities")
    for i, f in enumerate(fracs):
        ax2.text(i, f + 0.02, f"{f:.0%}", ha="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[plot] {out_path}")


def chart_cluster_heatmaps(clusters, languages, categories, out_path, top=40):
    import matplotlib.pyplot as plt

    ids = [c for c in sorted(set(int(c) for c in clusters)) if c != -1]
    sizes = {c: int((clusters == c).sum()) for c in ids}
    ids = sorted(ids, key=lambda c: sizes[c], reverse=True)[:top]
    if not ids:
        print("[plot] no clusters to draw heatmap")
        return

    cats = sorted(set(categories))
    lang_mat = np.zeros((len(ids), len(LANG_ORDER)))
    cat_mat = np.zeros((len(ids), len(cats)))
    langs = _langs_array(languages)
    cata = np.asarray(categories)
    for r, c in enumerate(ids):
        m = clusters == c
        for j, lang in enumerate(LANG_ORDER):
            lang_mat[r, j] = int((m & (langs == lang)).sum())
        for j, cat in enumerate(cats):
            cat_mat[r, j] = int((m & (cata == cat)).sum())

    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(16, max(6, len(ids) * 0.32)),
        gridspec_kw={"width_ratios": [len(LANG_ORDER), len(cats)]},
    )
    for ax, mat, cols, title in [
        (a1, lang_mat, LANG_ORDER, "cluster x language"),
        (a2, cat_mat, cats, "cluster x category"),
    ]:
        im = ax.imshow(np.log1p(mat), aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=45, ha="right")
        ax.set_yticks(range(len(ids)))
        ax.set_yticklabels([f"c{c} (n={sizes[c]})" for c in ids], fontsize=7)
        ax.set_title(title)
        for r in range(len(ids)):
            for j in range(len(cols)):
                if mat[r, j] > 0:
                    ax.text(j, r, int(mat[r, j]), ha="center", va="center",
                            fontsize=6, color="w")
        fig.colorbar(im, ax=ax, fraction=0.03, label="log(1+count)")
    fig.suptitle(f"Top {len(ids)} clusters by size")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[plot] {out_path}")


def chart_threshold_sweep(knn_dist, knn_idx, n, out_path):
    import matplotlib.pyplot as plt
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    sims_all = 1.0 - knn_dist[:, 1:]
    rows_all = np.repeat(np.arange(n), knn_idx.shape[1] - 1)
    cols_all = knn_idx[:, 1:].reshape(-1)
    sims_flat = sims_all.reshape(-1)
    taus = np.round(np.arange(0.70, 0.99, 0.02), 2)
    meanings, redundant = [], []
    for tau in taus:
        m = sims_flat >= tau
        adj = csr_matrix((np.ones(int(m.sum())), (rows_all[m], cols_all[m])),
                         shape=(n, n))
        n_comp, _ = connected_components(adj, directed=False)
        meanings.append(n_comp)
        redundant.append(n - n_comp)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(taus, meanings, "o-", color="#4C78A8", label="distinct meanings")
    ax1.set_xlabel("cosine threshold tau")
    ax1.set_ylabel("distinct meanings (connected components)", color="#4C78A8")
    ax1.axhline(n, color="#4C78A8", ls=":", alpha=0.5)
    ax1.text(taus[0], n, f" total = {n}", va="bottom", color="#4C78A8")
    ax2 = ax1.twinx()
    ax2.plot(taus, redundant, "s-", color="#E45756", label="redundant entities")
    ax2.set_ylabel("redundant entities (removed by dedup)", color="#E45756")
    ax1.set_title("List collapse under semantic dedup")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[plot] {out_path}")


def chart_top_duplicate_groups(groups, entities, languages, out_path, k=9):
    import matplotlib.pyplot as plt
    import networkx as nx

    # inspectable groups: size 2..25, largest first
    picks = sorted([g for g in groups if 2 <= len(g) <= 25],
                   key=len, reverse=True)[:k]
    if not picks:
        print("[plot] no small duplicate groups to draw")
        return
    ncol = 3
    nrow = int(np.ceil(len(picks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 4.5 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, g in zip(axes, picks):
        G = nx.complete_graph(len(g))
        pos = nx.spring_layout(G, seed=1)
        colors = [LANG_COLORS[languages[i]] for i in g]
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=350)
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.2)
        labels = {j: (entities[i][:22]) for j, i in enumerate(g)}
        nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=7)
        langs = "/".join(sorted({languages[i] for i in g}))
        ax.set_title(f"size {len(g)} — {langs}", fontsize=9)
        ax.axis("off")
    handles = [plt.Line2D([0], [0], marker="o", ls="", color=LANG_COLORS[l],
               label=l) for l in LANG_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=4)
    fig.suptitle("Largest near-duplicate groups (nodes = entities)")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[plot] {out_path}")


def chart_density_facets(xy, languages, out_path):
    import matplotlib.pyplot as plt

    langs = _langs_array(languages)
    xlim = (xy[:, 0].min(), xy[:, 0].max())
    ylim = (xy[:, 1].min(), xy[:, 1].max())
    fig, axes = plt.subplots(2, 2, figsize=(13, 12))
    for ax, lang in zip(axes.ravel(), LANG_ORDER):
        m = langs == lang
        ax.hexbin(xy[:, 0], xy[:, 1], gridsize=60, cmap="Greys",
                  bins="log", mincnt=1, alpha=0.25)
        if m.any():
            ax.hexbin(xy[m, 0], xy[m, 1], gridsize=60, cmap="viridis",
                      bins="log", mincnt=1)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(f"{lang} ({SONAR_LANG[lang]}) — n={int(m.sum())}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("UMAP density per language (grey = whole list)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[plot] {out_path}")


def plot_html(xy, languages, entities, categories, clusters, out_path, title):
    import plotly.graph_objects as go

    fig = go.Figure()
    langs = _langs_array(languages)
    for lang in LANG_ORDER:
        m = langs == lang
        if not m.any():
            continue
        idx = np.where(m)[0]
        fig.add_trace(go.Scattergl(
            x=xy[m, 0], y=xy[m, 1], mode="markers", name=f"{lang} ({SONAR_LANG[lang]})",
            marker=dict(size=5, color=LANG_COLORS[lang], opacity=0.6),
            customdata=np.stack([[entities[i] for i in idx],
                                 [categories[i] for i in idx],
                                 [int(clusters[i]) for i in idx]], axis=-1),
            hovertemplate=("<b>%{customdata[0]}</b><br>category: %{customdata[1]}"
                           "<br>cluster: %{customdata[2]}"
                           f"<br>lang: {lang}<extra></extra>"),
        ))
    fig.update_layout(title=title, xaxis_title="UMAP-1", yaxis_title="UMAP-2",
                      legend_title="language", width=1100, height=850)
    fig.write_html(str(out_path))
    print(f"[plot] {out_path}")


# ------------------------------------------------------------------------ outputs
def write_pairs_csv(pairs, out_path):
    fields = ["cosine", "cross_lingual", "entity_a", "lang_a", "cat_a",
              "entity_b", "lang_b", "cat_b"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(pairs)
    print(f"[out] {out_path} ({len(pairs)} pairs)")


def build_summary(entities, languages, categories, clusters, pairs, groups,
                  counts, threshold):
    ids = [c for c in sorted(set(int(c) for c in clusters)) if c != -1]
    cluster_info = []
    for c in ids:
        members = np.where(clusters == c)[0]
        mix = Counter(languages[i] for i in members)
        cluster_info.append({
            "cluster": c, "size": int(len(members)),
            "language_mix": dict(mix), "cross_lingual": len(mix) > 1,
            "sample_entities": [entities[i] for i in members[:8]],
        })
    cluster_info.sort(key=lambda c: c["size"], reverse=True)
    dup_entities = {p["entity_a"] for p in pairs} | {p["entity_b"] for p in pairs}
    return {
        "total_entities": len(entities),
        "language_counts": dict(Counter(languages)),
        "category_counts": dict(Counter(categories)),
        "near_duplicate": {
            "threshold": threshold,
            "n_pairs": len(pairs),
            "n_cross_lingual_pairs": sum(1 for p in pairs if p["cross_lingual"]),
            "n_entities_with_a_near_duplicate": len(dup_entities),
            "frac_entities_with_near_duplicate":
                round(len(dup_entities) / len(entities), 4),
            "n_duplicate_groups": len(groups),
            "largest_group": int(max((len(g) for g in groups), default=0)),
            "distinct_meanings_at_threshold": int(len(entities) - sum(
                len(g) - 1 for g in groups)),
        },
        "confusability": {
            "mean_neighbours": round(float(counts.mean()), 3),
            "max_neighbours": int(counts.max()),
            "n_with_no_neighbour": int((counts == 0).sum()),
        },
        "clustering": {
            "n_clusters": len(cluster_info),
            "n_noise": int((clusters == -1).sum()),
            "n_cross_lingual_clusters": sum(1 for c in cluster_info if c["cross_lingual"]),
            "clusters": cluster_info,
        },
    }


def write_groups_json(groups, entities, languages, categories, out_path):
    recs = []
    for g in sorted(groups, key=len, reverse=True):
        recs.append({
            "size": int(len(g)),
            "languages": sorted({languages[i] for i in g}),
            "cross_lingual": len({languages[i] for i in g}) > 1,
            "members": [{"entity": entities[i], "lang": languages[i],
                         "cat": categories[i]} for i in g],
        })
    out_path.write_text(json.dumps(recs, indent=2, ensure_ascii=False))
    print(f"[out] {out_path} ({len(recs)} groups)")


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list-path", type=Path, default=DEFAULT_DATA_DIR / "bias_list_19370.jsonl")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_DATA_DIR / "manifest.json")
    ap.add_argument("--list-key", default="19370")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_DIR / "semantic_clusters")
    ap.add_argument("--model", default="text_sonar_basic_encoder")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--knn", type=int, default=50, help="neighbours in the kNN graph")
    ap.add_argument("--min-cluster-size", type=int, default=5)
    ap.add_argument("--min-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_entities(args.list_path)
    entities = [r["named_entity"] for r in rows]
    categories = [r.get("entity_category", "") for r in rows]
    languages = assign_languages(len(rows), args.manifest, args.list_key)
    n = len(entities)
    print(f"[load] {n} entities; languages={dict(Counter(languages))}")

    emb = embed_entities(entities, languages, args.model, args.device,
                         args.out_dir / "embeddings.npy", args.recompute,
                         args.batch_size)
    emb_norm = l2_normalize(emb)

    knn = gpu_knn(emb_norm, args.knn, args.device)
    clusters = cluster(emb_norm, args.min_cluster_size, args.min_samples, knn)
    pairs = near_duplicate_pairs(*knn, entities, languages, categories, args.threshold)
    counts = confusability_counts(knn[0], args.threshold)
    groups = duplicate_groups(*knn, args.threshold, n)
    xy = project_2d(emb_norm, args.seed, knn)

    # charts
    d = args.out_dir
    chart_nn_similarity(knn[0], languages, args.threshold, d / "nn_similarity.png")
    chart_confusability(counts, languages, args.threshold, d / "confusability.png")
    chart_cluster_heatmaps(clusters, languages, categories, d / "cluster_language_heatmap.png")
    chart_threshold_sweep(*knn, n, d / "threshold_sweep.png")
    chart_top_duplicate_groups(groups, entities, languages, d / "top_duplicate_groups.png")
    chart_density_facets(xy, languages, d / "density_facets.png")
    title = f"Bias list semantic map — {args.list_path.name} ({n} entities)"
    plot_html(xy, languages, entities, categories, clusters, d / "scatter_by_language.html", title)

    # data
    write_pairs_csv(pairs, d / "near_duplicates.csv")
    write_groups_json(groups, entities, languages, categories, d / "duplicate_groups.json")
    summary = build_summary(entities, languages, categories, clusters, pairs,
                            groups, counts, args.threshold)
    (d / "cluster_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[out] {d / 'cluster_summary.json'}")

    nd = summary["near_duplicate"]
    print("\n=== SUMMARY ===")
    print(f"entities with >=1 near-duplicate (cos>={args.threshold}): "
          f"{nd['n_entities_with_a_near_duplicate']}/{n} "
          f"({nd['frac_entities_with_near_duplicate']:.1%})")
    print(f"near-duplicate pairs: {nd['n_pairs']} ({nd['n_cross_lingual_pairs']} cross-lingual)")
    print(f"duplicate groups: {nd['n_duplicate_groups']} (largest={nd['largest_group']}); "
          f"distinct meanings at tau: {nd['distinct_meanings_at_threshold']}")
    print(f"clusters: {summary['clustering']['n_clusters']} "
          f"({summary['clustering']['n_cross_lingual_clusters']} cross-lingual), "
          f"noise={summary['clustering']['n_noise']}")


if __name__ == "__main__":
    main()
