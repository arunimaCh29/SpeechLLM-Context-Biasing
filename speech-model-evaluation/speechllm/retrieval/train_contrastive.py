#!/usr/bin/env python3
"""
Contrastive training of the bias-retrieval projection heads

Usage:
    poetry run python speechllm/retrieval/train_contrastive.py --cache-dir /home/vscode/speech-data-gen/data/split/embedding_cache/ --out-dir /home/vscode/speech-data-gen/data/split/heads_ref --tune --n-trials 30 --storage sqlite:////home/vscode/speech-data-gen/data/split/optuna.db --export-negs --study-name optuna_retrieval_refactor
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import optuna
from speechllm.logger import get_logger
from speechllm.retrieval.projection import ProjectionHead
from speechllm.retrieval.sonar_model import SonarBiasModel

logger = get_logger(__name__, "train_contrastive.log")

NEG_PAD = -1
HARD_NEG_KMAX = 25  # upper bound of the hard_neg_k search space; mine once at this depth and slice per trial

def load_split_cache(cache_root: str, split: str) -> Dict:
    """Load one split's self-contained cache from ``<cache_root>/<split>``.

    ``entity_idx`` is row-aligned to ``utt`` and indexes this split's own ``ent_text`` /
    ``ent_audio`` tables. ``audio_group_idx`` is also row-aligned to ``utt``: rows that
    share the same underlying audio (a multi-entity sentence) share the same group id,
    even though they have different ``entity_idx`` (see embedding_cache.py). Caches
    built before ``audio_group`` existed fall back to a unique id per row (no grouping,
    i.e. today's behavior) with a warning.
    """
    d = Path(cache_root) / split
    with open(d / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    entity_idx = np.array([s["entity_idx"] for s in meta["samples"]], dtype=np.int64)
    if meta["samples"] and "audio_group" in meta["samples"][0]:
        groups = [s["audio_group"] for s in meta["samples"]]
        _, audio_group_idx = np.unique(groups, return_inverse=True)
        audio_group_idx = audio_group_idx.astype(np.int64)
    else:
        logger.warning(
            f"{d / 'meta.json'} has no 'audio_group' field (stale cache) -- "
            "same-audio rows will NOT be excluded from each other's in-batch negatives. "
            "Run patch_meta_audio_group.py to backfill it."
        )
        audio_group_idx = np.arange(len(meta["samples"]), dtype=np.int64)
    return {
        "meta": meta,
        "utt": np.load(d / "utt.npy"),
        "ent_text": np.load(d / "ent_text.npy"),
        "ent_audio": np.load(d / "ent_audio.npy"),
        "entity_idx": entity_idx,
        "audio_group_idx": audio_group_idx,
        "entities": meta["entities"],
    }


class _Split:
    """A split's tensors on the training device + (optional) its mined hard negatives."""

    def __init__(self, cache: Dict, dev: torch.device, hard_negs: Optional[torch.Tensor] = None):
        self.utt = torch.from_numpy(cache["utt"]).float().to(dev)
        self.ent_text = torch.from_numpy(cache["ent_text"]).float().to(dev)
        self.ent_audio = torch.from_numpy(cache["ent_audio"]).float().to(dev)
        self.entity_idx = torch.from_numpy(cache["entity_idx"]).long().to(dev)
        self.audio_group = torch.from_numpy(cache["audio_group_idx"]).long().to(dev)
        self.hard_negs = hard_negs  # (N_entities, k) local ids, or None
        self.n = self.utt.shape[0]
        self.n_entities = self.ent_text.shape[0]


# ----------------------------------------------------------------------------------------
# Hard-negative mining (frozen SONAR text space, split-local)
# ----------------------------------------------------------------------------------------
def mine_hard_negatives(text_embs: np.ndarray, k: int = 5) -> np.ndarray:
    """Return (N, k) int array of nearest non-self entities in SONAR text space. Missing slots are padded with ``NEG_PAD``.
    """
    n = text_embs.shape[0]
    x = text_embs.astype(np.float32)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)  # never pick self

    out = np.full((n, k), NEG_PAD, dtype=np.int64)
    for i in range(n):
        order = np.argsort(-sim[i])  # most similar first
        chosen = [int(j) for j in order if np.isfinite(sim[i, j])][:k]
        for slot, j in enumerate(chosen):
            out[i, slot] = int(j)
    return out


def load_or_mine_hard_negatives(
    cache_root: str, text_embs: np.ndarray, k_max: int = HARD_NEG_KMAX
) -> np.ndarray:
    """Mine ``(N, k_max)`` hard negatives once and cache to ``<cache_root>/train/hard_negs.npy``.

    Mining lives in frozen SONAR text space and is independent of the training
    hyperparameters, so every Optuna trial slices the same table (``[:, :hard_neg_k]``)
    instead of paying the O(n^2) mine again. Cached to disk so a resumed/parallel study
    skips it entirely.
    """
    path = Path(cache_root) / "train" / "hard_negs.npy"
    if path.exists():
        cached = np.load(path)
        if cached.shape[0] == text_embs.shape[0] and cached.shape[1] >= k_max:
            logger.info(f"Loaded cached hard negatives {cached.shape} from {path}")
            return cached
        logger.info(f"Cached hard negatives at {path} stale ({cached.shape}); re-mining at k={k_max}")
    hn = mine_hard_negatives(text_embs, k=k_max)
    np.save(path, hn)
    logger.info(f"Mined + cached hard negatives {hn.shape} to {path}")
    return hn


def export_hard_negatives_jsonl(
    entities: List[Dict], hard_negs: np.ndarray, out_path: str
) -> None:
    """Write one record per entity (name + its mined hard negatives) for human validation."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for i, e in enumerate(entities):
            negs = [
                {"name": entities[j]["name"], "type": entities[j]["type"]}
                for j in hard_negs[i].tolist()
                if j != NEG_PAD
            ]
            f.write(
                json.dumps(
                    {
                        "entity": e["name"],
                        "type": e["type"],
                        "hard_negatives": negs,
                        "validated": None,  # human sets true/false
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    logger.info(f"Wrote {len(entities)} hard-negative records to {out_path}")



def _info_nce(
    anchor: torch.Tensor,       # (B, d)  speech_proj(utt)
    pos: torch.Tensor,          # (B, d)  positive (per-row)
    same_entity_mask: torch.Tensor,  # (B, B) bool, True where col j is same entity as row i (j!=i)
    temp: torch.Tensor,         # scalar, learnable + clamped (see train())
    hard_neg: Optional[torch.Tensor] = None,  # (B, k, d) extra negatives for the anchor->pos dir
) -> torch.Tensor:
    """Symmetric InfoNCE with in-batch + (optional) per-anchor hard negatives.

    Off-diagonal columns that point to the *same* entity as the anchor are masked out so
    duplicate entities in a batch do not become false negatives.
    """
    B = anchor.shape[0]
    logits = anchor @ pos.T / temp                      # (B, B)
    logits = logits.masked_fill(same_entity_mask, float("-inf"))
    labels = torch.arange(B, device=anchor.device)

    if hard_neg is not None and hard_neg.shape[1] > 0:
        # (B, k): each anchor scored against its own mined hard negatives; temp used to scale it as logits are scaled prev
        hn = torch.bmm(hard_neg, anchor.unsqueeze(-1)).squeeze(-1) / temp
        a2p = F.cross_entropy(torch.cat([logits, hn], dim=1), labels)
    else:
        a2p = F.cross_entropy(logits, labels)

    # two directions of one similarity matrix == sum of logits along text and audio axes
    p2a = F.cross_entropy(logits.T.masked_fill(same_entity_mask.T, float("-inf")), labels)
    return 0.5 * (a2p + p2a)


def _gather_hard_neg(proj_embs: torch.Tensor, hn_idx: torch.Tensor) -> torch.Tensor:
    """proj_embs: (N_entities, d) projected; hn_idx: (B, k) local ids with NEG_PAD padding.
    Returns (B, k, d); padded slots get a zero vector (contributes ~uniform logit, harmless)."""
    safe = hn_idx.clamp(min=0)
    gathered = proj_embs[safe]                  # (B, k, d)
    mask = (hn_idx == NEG_PAD).unsqueeze(-1)    # (B, k, 1)
    return gathered.masked_fill(mask, 0.0)


def train(
    train_cache: Dict,
    val_cache: Dict,
    out_dir: str,
    epochs: int = 50,
    batch_size: int = 128,
    temp: float = 0.01,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    hard_neg_k: int = 5,
    combine_weight: float = 0.5,
    out_dim: int = 256,
    hidden: int = 512,
    num_layers: int = 1,
    dropout: float = 0.0,
    warmup_ratio: float = 0.1,
    patience: int = 5,
    min_delta: float = 0.0001,
    device: str = "cuda",
    seed: int = 0,
    trial: Optional["optuna.Trial"] = None,
    save: bool = True,
    hard_negs_full: Optional[np.ndarray] = None,
) -> Tuple[SonarBiasModel, float]:
    """Train the heads and return ``(model, best_val_recall@5)``.

    When ``trial`` is given (Optuna), the per-epoch recall@5 is reported and the trial
    is pruned early if unpromising. When ``save`` is False (hyperparameter search), no
    heads/plots/meta are written to disk.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    in_dim = train_cache["utt"].shape[1]

    # Hard negatives mined once, offline, in frozen SONAR text space. During a search the
    # caller passes the precomputed (N, k_max) table and each trial just slices it.
    if hard_neg_k > 0:
        hn_np = (
            hard_negs_full[:, :hard_neg_k]
            if hard_negs_full is not None
            else mine_hard_negatives(train_cache["ent_text"], k=hard_neg_k)
        )
        hard_negs = torch.from_numpy(np.ascontiguousarray(hn_np)).long().to(dev)
    else:
        hard_negs = None

    tr = _Split(train_cache, dev, hard_negs=hard_negs)
    va = _Split(val_cache, dev, hard_negs=None)  # val loss uses in-batch negatives only
    if tr.n < 2 or va.n < 2:
        raise ValueError(f"need >=2 samples per split (train={tr.n}, val={va.n})")

    logger.info(
        f"Training heads: {tr.n} train / {va.n} val samples; "
        f"{tr.n_entities} train / {va.n_entities} val entities (zero-shot val); "
        f"hard_neg_k={hard_neg_k}"
    )

    model = SonarBiasModel(device=device)
    speech_proj, text_proj = model.init_heads(
        in_dim=in_dim, hidden=hidden, out_dim=out_dim, num_layers=num_layers, dropout=dropout
    )

    init_temp = float(temp)  # tuned starting temperature (temp becomes a learnable param below)
    temp = torch.tensor(init_temp, device=dev, requires_grad=True)
    opt = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "weight_decay": weight_decay},
            {"params": [temp], "weight_decay": 0.0},
        ],
        lr=lr,
    )
    steps_per_epoch = max(1, math.ceil(tr.n / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress)) # cosine decay for epochs other than warmup 

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def run_batch(split: _Split, idx: torch.Tensor) -> torch.Tensor:
        a = speech_proj(split.utt[idx])                      # (B, d)
        ei = split.entity_idx[idx]                           # (B,) local entity ids
        ag = split.audio_group[idx]                          # (B,) local audio-group ids
        pos_t = text_proj(split.ent_text[ei])                # (B, d)
        pos_a = speech_proj(split.ent_audio[ei])             # (B, d)
        not_self = ~torch.eye(len(idx), dtype=torch.bool, device=dev)
        # Rows from the same multi-entity audio must not be each other's negatives: they
        # share the same anchor utterance, so a different row's entity is not a genuine
        # negative for it (see embedding_cache.py's audio_group / train_meta docs).
        same = ((ei.unsqueeze(0) == ei.unsqueeze(1)) | (ag.unsqueeze(0) == ag.unsqueeze(1))) & not_self

        hn_t = hn_a = None
        if split.hard_negs is not None:
            proj_text_all = text_proj(split.ent_text)        # (N_entities, d)
            proj_audio_all = speech_proj(split.ent_audio)    # (N_entities, d)
            hn_idx = split.hard_negs[ei]                     # (B, k) local ids
            hn_t = _gather_hard_neg(proj_text_all, hn_idx)
            hn_a = _gather_hard_neg(proj_audio_all, hn_idx)

        loss_t = _info_nce(a, pos_t, same, temp, hard_neg=hn_t)
        loss_a = _info_nce(a, pos_a, same, temp, hard_neg=hn_a)
        # combine_weight balances the text vs. audio positive
        return combine_weight * loss_t + (1.0 - combine_weight) * loss_a

    @torch.no_grad()
    def eval_val_loss() -> float:
        """Mean contrastive loss over the val split (same objective as training)."""
        model.eval_mode()
        total, nb = 0.0, 0
        for start in range(0, va.n, batch_size):
            batch = torch.arange(start, min(start + batch_size, va.n), device=dev)
            if len(batch) < 2:
                continue
            total += run_batch(va, batch).item()
            nb += 1
        return total / max(1, nb)

    val_ids = torch.arange(va.n, device=dev)

    best_r5 = -float("inf")
    best_epoch = -1
    epochs_no_improve = 0
    best_state = None
    history: List[Dict[str, float]] = []  # per-epoch {epoch, train_loss, val_loss, recall@5, recall@10}
    for epoch in range(epochs):
        model.train_mode()
        order = torch.randperm(tr.n, device=dev)
        running, nb_train = 0.0, 0
        for start in range(0, tr.n, batch_size):
            batch = order[start : start + batch_size]
            if len(batch) < 2:
                continue
            opt.zero_grad()
            loss = run_batch(tr, batch)
            loss.backward()
            opt.step(); sched.step()
            with torch.no_grad():
                temp.clamp_(0.01, 1.0)
            running += loss.item()
            nb_train += 1
        avg = running / max(1, nb_train)
        val_loss = eval_val_loss()
        
        recalls = recall_at_ks(
            speech_proj, text_proj, va.utt, val_ids, va.ent_text, va.entity_idx, dev, ks=(5, 10)
        )
        r5, r10 = recalls[5], recalls[10]
        multi_at_least_one, multi_entity_level = multi_entity_recall_at_ks(
            speech_proj, text_proj, va.utt, val_ids, va.ent_text, va.entity_idx, va.audio_group,
            dev, ks=(5, 10)
        )
        history.append(
            {"epoch": epoch, "train_loss": avg, "val_loss": val_loss,
             "recall@5": r5, "recall@10": r10,
             "multi_entity_at_least_one@5": multi_at_least_one[5],
             "multi_entity_at_least_one@10": multi_at_least_one[10],
             "multi_entity_entity_level@5": multi_entity_level[5],
             "multi_entity_entity_level@10": multi_entity_level[10]}
        )

        # Track the best (highest recall@5) heads.
        if r5 > best_r5 + min_delta:
            best_r5 = r5
            best_epoch = epoch
            epochs_no_improve = 0
            best_state = (
                {k: v.detach().cpu().clone() for k, v in speech_proj.state_dict().items()},
                {k: v.detach().cpu().clone() for k, v in text_proj.state_dict().items()},
            )
        else:
            epochs_no_improve += 1

        # Optuna: report recall@5 (the objective) and let the pruner cut lagging trials.
        if trial is not None:
            trial.report(r5, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if epoch % 5 == 0:
            logger.info(
                f"epoch {epoch:3d} | train loss {avg:.4f} | val loss {val_loss:.4f} "
                f"| val recall@5 {r5:.3f} | recall@10 {r10:.3f} | lr {sched.get_last_lr()[0]:.2e} "
                f"| multi-entity @5: >=1 {multi_at_least_one[5]:.3f} / own {multi_entity_level[5]:.3f}"
            )

        if patience > 0 and epochs_no_improve >= patience:
            logger.info(
                f"Early stopping at epoch {epoch}: recall@5 has not improved for "
                f"{patience} epochs (best {best_r5:.3f})."
            )
            break

    # Restore the highest-recall@5 heads rather than the (possibly overfit) last epoch.
    if best_state is not None:
        speech_proj.load_state_dict(best_state[0])
        text_proj.load_state_dict(best_state[1])
        logger.info(f"Restored best heads (recall@5 {best_r5:.3f}).")
    model.eval_mode()

    # During an Optuna search we only need the metric, so skip all disk artifacts.
    if not save:
        return model, best_r5

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    train_meta = {
        # architecture — needed to rebuild the heads
        "in_dim": in_dim,
        "out_dim": out_dim,
        "hidden": hidden,
        "num_layers": num_layers,
        "dropout": dropout,
        # full tuned training config — everything needed to reproduce this fit
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "init_temp": init_temp,
        "hard_neg_k": hard_neg_k,
        "combine_weight": combine_weight,
        "warmup_ratio": warmup_ratio,
        "epochs": epochs,
        "patience": patience,
        "min_delta": min_delta,
        "seed": seed,
        "device": device,
        # outcome
        "learned_temp": float(temp.item()),
        "best_recall_at_5": best_r5 if best_state is not None else None,
        "num_train_entities": int(tr.n_entities),
        "num_val_entities": int(va.n_entities),
        "num_train_samples": int(tr.n),
        "num_val_samples": int(va.n),
    }
    with open(out / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(train_meta, f, indent=2)

    # Persist the raw loss history + a train/val loss-vs-epoch plot for overfitting analysis.
    with open(out / "loss_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    plot_loss_curve(history, best_epoch, str(out / "loss_curve.png"))

    logger.info(f"Saved heads + train_meta.json + loss_curve.png to {out}")
    return model, best_r5


def plot_loss_curve(history: List[Dict[str, float]], best_epoch: int, out_path: str) -> None:
    """Plot train vs. val loss against epoch; mark the best (highest recall@5) epoch.

    The gap opening up between a falling train curve and a rising val curve is the
    overfitting signal — the dashed line is where the saved (best) heads come from.
    """
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")  # headless: write a file, never open a window
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    train = [h["train_loss"] for h in history]
    val = [h["val_loss"] for h in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train, label="train loss", marker="o", ms=3)
    ax.plot(epochs, val, label="val loss", marker="o", ms=3)
    if best_epoch >= 0:
        ax.axvline(best_epoch, color="gray", ls="--", lw=1,
                   label=f"best (epoch {best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("contrastive loss")
    ax.set_title("Training vs. validation loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info(f"Wrote loss curve to {out_path}")


@torch.no_grad()
def recall_at_ks(
    speech_proj: ProjectionHead,
    text_proj: ProjectionHead,
    utt: torch.Tensor,
    sample_ids: torch.Tensor,
    index_ent_text: torch.Tensor,
    gold_local: torch.Tensor,
    device: torch.device,
    ks: Tuple[int, ...] = (5, 10),
) -> Dict[int, float]:
    """Recall@k of the gold entity in the textual index, for each k in ``ks``.
    """
    speech_proj.eval()
    text_proj.eval()
    q = speech_proj(utt[sample_ids.to(device)])         # (M, d)
    keys = text_proj(index_ent_text)                    # (N_index, d)
    sims = q @ keys.T                                   # (M, N_index)
    gold = gold_local.to(device).unsqueeze(1)
    kmax = min(max(ks), keys.shape[0])
    topk = sims.topk(kmax, dim=1).indices               # (M, kmax)
    hits = topk == gold                                 # (M, kmax) bool
    return {
        k: float(hits[:, : min(k, kmax)].any(dim=1).float().mean().item())
        for k in ks
    }


@torch.no_grad()
def multi_entity_recall_at_ks(
    speech_proj: ProjectionHead,
    text_proj: ProjectionHead,
    utt: torch.Tensor,
    sample_ids: torch.Tensor,
    index_ent_text: torch.Tensor,
    gold_local: torch.Tensor,
    audio_group: torch.Tensor,
    device: torch.device,
    ks: Tuple[int, ...] = (5, 10),
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Recall@k restricted to rows whose audio has more than one distinct gold entity
    (a multi-entity sentence), in two views of the same top-k predictions:
      - "at least one": per audio-group, was ANY of its entities in the top-k?
      - "entity level": per row, was THIS row's own entity in the top-k?
    Rows that share an ``audio_group`` share the same query embedding (same underlying
    audio), so a gap between the two views is direct evidence the head favors one
    entity per utterance over the others.
    """
    speech_proj.eval()
    text_proj.eval()
    q = speech_proj(utt[sample_ids.to(device)])          # (M, d)
    keys = text_proj(index_ent_text)                     # (N_index, d)
    sims = q @ keys.T                                    # (M, N_index)
    gold = gold_local.to(device)
    kmax = min(max(ks), keys.shape[0])
    topk = sims.topk(kmax, dim=1).indices                # (M, kmax)
    hits = topk == gold.unsqueeze(1)                     # (M, kmax) bool

    ag = audio_group.to(device)
    uniq_groups, inverse = torch.unique(ag, return_inverse=True)
    n_groups = uniq_groups.shape[0]
    group_min = torch.full((n_groups,), torch.iinfo(torch.int64).max, dtype=torch.long, device=device)
    group_max = torch.full((n_groups,), -1, dtype=torch.long, device=device)
    group_min.scatter_reduce_(0, inverse, gold, reduce="amin", include_self=True)
    group_max.scatter_reduce_(0, inverse, gold, reduce="amax", include_self=True)
    is_multi_group = group_min != group_max              # (n_groups,) bool: >1 distinct entity
    row_in_multi = is_multi_group[inverse]                # (M,) bool

    at_least_one: Dict[int, float] = {}
    entity_level: Dict[int, float] = {}
    for k in ks:
        hit_row = hits[:, : min(k, kmax)].any(dim=1).float()  # (M,)

        group_hit = torch.zeros(n_groups, device=device)
        group_hit.scatter_reduce_(0, inverse, hit_row, reduce="amax", include_self=True)
        multi_group_hit = group_hit[is_multi_group]
        at_least_one[k] = float(multi_group_hit.mean().item()) if multi_group_hit.numel() else float("nan")

        multi_row_hit = hit_row[row_in_multi]
        entity_level[k] = float(multi_row_hit.mean().item()) if multi_row_hit.numel() else float("nan")

    return at_least_one, entity_level


# Constants shared by every search trial but not tuned by Optuna, so they never land
# in trial.params / study.best_params. Defined once and spliced into both suggest_params
# and retrain_best so the final retrain can never silently diverge from the search
# (see retrain_best: batch_size used to fall back to train()'s signature default).
SEARCH_CONSTANTS: Dict = {
    "batch_size": 1024,
    "num_layers": 1,
}


def suggest_params(trial: "optuna.Trial") -> Dict:
    """One sample from the search space. Edit ranges here to taste."""
    return {
        **SEARCH_CONSTANTS,
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-4, log=True),
        "temp": trial.suggest_float("temp", 0.001, 0.01, log=True),
        "hard_neg_k": trial.suggest_int("hard_neg_k", 15, 25),
        "out_dim": trial.suggest_categorical("out_dim", [256,512]),
        "hidden": trial.suggest_categorical("hidden", [512,1024]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "combine_weight": trial.suggest_float("combine_weight", 0.1, 0.9),
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.0, 0.3),
    }


def _fixed_train_kwargs(args: argparse.Namespace) -> Dict:
    """Run settings shared by every train() call (search trials and final fits)."""
    return {
        "epochs": args.epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "device": args.device,
        "seed": args.seed,
    }


def _cli_hparams(args: argparse.Namespace) -> Dict:
    """The tunable hyperparameters taken straight from the CLI (no Optuna search)."""
    return {
        "batch_size": args.batch_size,
        "temp": args.temp,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "hard_neg_k": args.hard_neg_k,
        "combine_weight": args.combine_weight,
        "out_dim": args.out_dim,
        "hidden": args.hidden,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "warmup_ratio": args.warmup_ratio,
    }


def make_storage(url: Optional[str]):
    """Optuna storage from a URL, with a 60s busy-timeout on SQLite so concurrent workers
    wait on a locked DB instead of erroring out. Non-SQLite URLs pass straight through."""
    if url and url.startswith("sqlite"):
        return optuna.storages.RDBStorage(
            url=url,
            engine_kwargs={"connect_args": {"timeout": 60}},
        )
    return url


def run_optuna(train_cache: Dict, val_cache: Dict, args: argparse.Namespace) -> Dict:
    """Run the study and return the best hyperparameters.

    Saving is a separate step (--retrain-best) so it runs once, after every worker has
    finished, on the true global best — never on a single worker's partial view.
    """
    # Mine once (or load the disk cache); every trial slices this instead of re-mining.
    hard_negs_full = load_or_mine_hard_negatives(args.cache_dir, train_cache["ent_text"])

    def objective(trial: "optuna.Trial") -> float:
        # save=False: a search trial only needs the metric, not disk artifacts.
        _, best_r5 = train(
            train_cache=train_cache,
            val_cache=val_cache,
            out_dir=args.out_dir or "/tmp/_optuna_trial",
            trial=trial,
            save=False,
            hard_negs_full=hard_negs_full,
            **_fixed_train_kwargs(args),
            **suggest_params(trial),
        )
        return best_r5

    # MedianPruner stops trials whose recall@5 is worse than the running median.
    study = optuna.create_study(
        study_name=args.study_name,
        storage=make_storage(args.storage),  # sqlite:///optuna.db to resume/parallelise
        load_if_exists=bool(args.storage),
        direction="maximize",            # objective is held-out recall@5
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )
    study.optimize(objective, n_trials=args.n_trials)

    logger.info(
        f"Best trial: recall@5={study.best_value:.4f} with params={study.best_params}"
    )
    logger.info("Search complete. Save the best heads with --retrain-best --out-dir ...")
    return study.best_params


def retrain_best(train_cache: Dict, val_cache: Dict, args: argparse.Namespace) -> None:
    """Load a finished study from storage and retrain+save its best config to --out-dir.

    The single post-search step when many workers ran the search in parallel (workers
    omit --out-dir, so only this call writes heads)."""
    if not (args.out_dir and args.storage):
        raise SystemExit("--retrain-best requires both --out-dir and --storage")
    study = optuna.load_study(study_name=args.study_name, storage=make_storage(args.storage))
    logger.info(
        f"Retraining best config (recall@5={study.best_value:.4f}) params={study.best_params}"
    )
    train(
        train_cache=train_cache,
        val_cache=val_cache,
        out_dir=args.out_dir,
        save=True,
        hard_negs_full=load_or_mine_hard_negatives(args.cache_dir, train_cache["ent_text"]),
        **_fixed_train_kwargs(args),
        **SEARCH_CONSTANTS,
        **study.best_params,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train bias-retrieval projection heads")
    p.add_argument("--cache-dir", required=True,
                   help="Per-split cache root from embedding_cache.py (contains train/ and val/)")
    p.add_argument("--out-dir", default=None, help="Where to write the trained heads")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--temp", type=float, default=0.01,
                   help="Initial temperature; becomes a learnable parameter clamped to [0.01, 1.0] during training")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--hard-neg-k", type=int, default=15)
    p.add_argument("--combine-weight", type=float, default=0.5)
    p.add_argument("--out-dim", type=int, default=1024)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--num-layers", type=int, default=1,
                   help="Number of hidden [Linear->GELU->LayerNorm] blocks in each projection head (1 = original)")
    p.add_argument("--dropout", type=float, default=0.0,
                   help="Dropout after each hidden block in the projection heads (0 disables)")
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=0,
                   help="Early-stop after this many epochs with no recall@5 improvement (0 disables)")
    p.add_argument("--min-delta", type=float, default=0.002,
                   help="Minimum recall@5 increase to count as an improvement")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=50)
    p.add_argument("--export-negs", action="store_true", help="Write hard-negative jsonl for human validation")
    p.add_argument("--export-only", action="store_true",
                   help="Mine+cache negatives (writes hard_negs.npy + jsonl), skip training; run once before fanning out workers")
    p.add_argument("--retrain-best", action="store_true",
                   help="Load the finished study from --storage and retrain+save its best config to --out-dir")
    # Optuna hyperparameter search
    p.add_argument("--tune", action="store_true",
                   help="Run an Optuna search over hyperparameters, then retrain the best to --out-dir")
    p.add_argument("--n-trials", type=int, default=30, help="Number of Optuna trials")
    p.add_argument("--study-name", default="bias_retrieval", help="Optuna study name")
    p.add_argument("--storage", default=None,
                   help="Optuna storage URL (e.g. sqlite:///optuna.db) to persist/resume/parallelise the study")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    train_cache = load_split_cache(args.cache_dir, "train")

    # Hard negatives are mined among TRAIN entities only, so export needs just the train cache.
    # This also persists the (N, k_max) hard_negs.npy cache that every trial slices, so a
    # single --export-only call warms the cache before parallel workers fan out.
    if args.export_negs or args.export_only:
        hn_full = load_or_mine_hard_negatives(args.cache_dir, train_cache["ent_text"])
        export_path = str(Path(args.cache_dir) / "train" / "hard_negatives.jsonl")
        export_hard_negatives_jsonl(
            train_cache["entities"], hn_full[:, : max(1, args.hard_neg_k)], export_path
        )
        if args.export_only:
            return 0

    val_cache = load_split_cache(args.cache_dir, "val")

    # Single post-search step: load the finished study and save its best config's heads.
    if args.retrain_best:
        retrain_best(train_cache, val_cache, args)
        return 0

    if args.tune:
        run_optuna(train_cache, val_cache, args)
        return 0

    if not args.out_dir:
        raise SystemExit("--out-dir is required for training (use --export-only to just mine negatives)")

    hard_negs_full = (
        load_or_mine_hard_negatives(
            args.cache_dir, train_cache["ent_text"], k_max=max(HARD_NEG_KMAX, args.hard_neg_k)
        )
        if args.hard_neg_k > 0 else None
    )
    train(
        train_cache=train_cache,
        val_cache=val_cache,
        out_dir=args.out_dir,
        hard_negs_full=hard_negs_full,
        **_fixed_train_kwargs(args),
        **_cli_hparams(args),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
