"""Material exemplar prototypes and dense prompt proposals.

This module is deliberately independent of the SAM3 checkout.  It turns one
or more exemplar embeddings into a normalized material prototype, then finds
the most similar locations in a dense image feature map.  The resulting
normalized boxes can be passed to SAM3's native geometric-prompt interface.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class MultiScalePrototype(nn.Module):
    """Fuse global exemplar tokens while retaining a light scale gate."""

    def __init__(self, dim: int = 256):
        super().__init__()
        self.scale_gate = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, exemplars: Tensor, exemplar_mask: Tensor | None = None) -> Tensor:
        if exemplars.ndim != 3:
            raise ValueError("exemplars must have shape [B,K,D]")
        valid = torch.ones(exemplars.shape[:2], device=exemplars.device, dtype=torch.bool)
        if exemplar_mask is not None:
            if exemplar_mask.shape != valid.shape:
                raise ValueError("exemplar_mask must have shape [B,K]")
            valid = exemplar_mask.to(torch.bool)
        if not valid.any(dim=1).all():
            raise ValueError("each batch item needs at least one valid exemplar")
        logits = self.scale_gate(exemplars).squeeze(-1).masked_fill(~valid, -torch.inf)
        weights = logits.softmax(dim=1).unsqueeze(-1)
        prototype = (weights * exemplars).sum(dim=1)
        return F.normalize(prototype, dim=-1)


class DensePrototypeProposer(nn.Module):
    """Match a material prototype to dense features and propose boxes."""

    def __init__(self, feature_dim: int = 256, prototype_dim: int = 256):
        super().__init__()
        self.feature_proj = nn.Identity() if feature_dim == prototype_dim else nn.Conv2d(feature_dim, prototype_dim, 1)

    def forward(self, dense_features: Tensor, prototype: Tensor, topk: int = 4,
                box_fraction: float = 0.08) -> tuple[Tensor, Tensor]:
        if dense_features.ndim != 4 or prototype.ndim != 2:
            raise ValueError("dense_features=[B,C,H,W], prototype=[B,D]")
        if dense_features.shape[0] != prototype.shape[0]:
            raise ValueError("batch size mismatch")
        feat = F.normalize(self.feature_proj(dense_features), dim=1)
        proto = F.normalize(prototype, dim=-1).view(prototype.shape[0], -1, 1, 1)
        heat = (feat * proto).sum(dim=1)
        b, h, w = heat.shape
        k = min(int(topk), h * w)
        scores, indices = heat.flatten(1).topk(k, dim=1)
        ys = torch.div(indices, w, rounding_mode="floor").float()
        xs = (indices % w).float()
        cx, cy = (xs + 0.5) / w, (ys + 0.5) / h
        bw = torch.full_like(cx, float(box_fraction)).clamp(max=1.0)
        bh = torch.full_like(cy, float(box_fraction)).clamp(max=1.0)
        boxes = torch.stack((cx, cy, bw, bh), dim=-1)
        return boxes, scores
