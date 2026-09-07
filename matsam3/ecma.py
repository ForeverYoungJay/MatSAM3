"""Exemplar-Conditioned Materials Alignment (ECMA)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def masked_mean_pool(tokens: Tensor, mask: Tensor | None = None) -> Tensor:
    """Pool ``[B, N, D]`` tokens, optionally using a ``[B, N]`` mask."""
    if mask is None:
        return tokens.mean(dim=1)
    weights = mask.to(dtype=tokens.dtype).unsqueeze(-1)
    return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class ECMA(nn.Module):
    """Align one text concept with K visual exemplars.

    Inputs have shapes ``text=[B,1,D]`` and ``exemplars=[B,K,D]``. The output
    has shape ``[B,1,D]`` and can replace the concept embedding at a SAM3
    256-dimensional interface.
    """

    def __init__(self, dim: int = 256, heads: int = 8, dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.norm_text = nn.LayerNorm(dim)
        self.norm_exemplars = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.Sigmoid())
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        # Warm-start as an identity adapter: before training, ECMA should not
        # destroy SAM3's pretrained text concept. The gate can learn to open
        # once exemplar alignment provides evidence.
        nn.init.zeros_(self.gate[0].weight)
        nn.init.constant_(self.gate[0].bias, -4.0)
        nn.init.eye_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, text: Tensor, exemplars: Tensor, exemplar_mask: Tensor | None = None) -> Tensor:
        if text.ndim != 3 or text.shape[1] != 1:
            raise ValueError(f"text must have shape [B,1,D], got {tuple(text.shape)}")
        if exemplars.ndim != 3 or exemplars.shape[0] != text.shape[0] or exemplars.shape[2] != text.shape[2]:
            raise ValueError("exemplars must have shape [B,K,D] matching text")
        q = self.norm_text(text)
        kv = self.norm_exemplars(exemplars)
        key_padding_mask = None if exemplar_mask is None else ~exemplar_mask.to(torch.bool)
        attended, _ = self.attn(q, kv, kv, key_padding_mask=key_padding_mask)
        gate = self.gate(torch.cat([q, attended], dim=-1))
        # Preserve the original pretrained concept exactly when the gate is
        # closed; only the exemplar-conditioned delta is normalized/projected.
        return text + gate * self.out(attended)
