"""
Projection heads for BR-ASR-style bias retrieval on top of frozen SONAR.

Two instances are used with separate weights:
    - ``speech_proj``: applied to SONAR speech embeddings (query side + acoustic keys)
    - ``text_proj``:   applied to SONAR text embeddings   (textual keys)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """``num_layers`` x [Linear -> GELU -> LayerNorm] hidden blocks, then Linear(hidden->out_dim), L2-normalized.
    """

    def __init__(self, in_dim: int = 1024, hidden: int = 512, out_dim: int = 256,
                 num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.out_dim = out_dim
        self.num_layers = num_layers
        self.dropout = dropout
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden)]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, in_dim) -> L2-normalized (B, out_dim)."""
        return F.normalize(self.net(x), p=2, dim=-1)

    def save(self, path: str) -> None:
        """Persist weights and the dim config needed to reload."""
        torch.save(
            {
                "state_dict": self.state_dict(),
                "in_dim": self.in_dim,
                "hidden": self.hidden,
                "out_dim": self.out_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, map_location: str = "cpu", **overrides) -> "ProjectionHead":
        """Load a head saved with ``save``. Falls back to a raw state_dict for older files."""
        ckpt = torch.load(path, map_location=map_location)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            kwargs = {
                "in_dim": ckpt.get("in_dim", 1024),
                "hidden": ckpt.get("hidden", 512),
                "out_dim": ckpt.get("out_dim", 256),
                "num_layers": ckpt.get("num_layers", 1),  # old files default to the 1-block head
                "dropout": ckpt.get("dropout", 0.0),  # inference uses eval(); value is informational
            }
            kwargs.update(overrides)
            model = cls(**kwargs)
            model.load_state_dict(ckpt["state_dict"])
        else:
            # Raw state_dict (no dim metadata) — rely on overrides/defaults.
            model = cls(**overrides)
            model.load_state_dict(ckpt)
        model.eval()
        return model
