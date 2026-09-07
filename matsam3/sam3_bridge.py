"""Shape-safe bridge between upstream SAM3 prompt tensors and ECMA."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .ecma import ECMA


class SAM3ECMABridge(nn.Module):
    """Create an aligned concept token using SAM3's sequence-first layout.

    Upstream ``SAM3Image._encode_prompt`` consumes prompt tokens in ``[L,B,D]``
    layout and masks in ``[B,L]`` layout. This bridge accepts text tokens in
    that format plus externally pooled exemplar tokens ``[K,B,D]`` and returns
    one aligned token and its valid-token mask.
    """

    def __init__(self, dim: int = 256, heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.ecma = ECMA(dim=dim, heads=heads, dropout=dropout)

    def forward(
        self,
        language_features: Tensor,
        language_mask: Tensor,
        exemplar_features: Tensor,
        exemplar_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if language_features.ndim != 3:
            raise ValueError("language_features must be [L,B,D]")
        if language_mask.shape != (language_features.shape[1], language_features.shape[0]):
            raise ValueError("language_mask must be [B,L]")
        if exemplar_features.ndim != 3 or exemplar_features.shape[1:] != language_features.shape[1:]:
            raise ValueError("exemplar_features must be [K,B,D]")

        text_bld = language_features.permute(1, 0, 2)
        valid_text = ~language_mask.to(torch.bool)
        weights = valid_text.to(text_bld.dtype).unsqueeze(-1)
        text_concept = (text_bld * weights).sum(1, keepdim=True) / weights.sum(1, keepdim=True).clamp_min(1.0)

        exemplars_bkd = exemplar_features.permute(1, 0, 2)
        aligned = self.ecma(text_concept, exemplars_bkd, exemplar_mask)
        aligned_lbd = aligned.permute(1, 0, 2)
        aligned_mask = torch.zeros(
            (language_features.shape[1], 1),
            dtype=torch.bool,
            device=language_features.device,
        )
        return aligned_lbd, aligned_mask
