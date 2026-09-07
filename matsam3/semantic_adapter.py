"""Minimal materials-to-SAM residual semantic adapter.

The module is intentionally independent of the materials encoder and the
upstream SAM3 checkout.  It only defines the trainable interface between a
pooled materials embedding ``[B, D_mat]`` and SAM3 language memory
``[L, B, D_sam]``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MaterialsSemanticAdapter(nn.Module):
    """Add a gated domain residual to valid SAM3 language tokens.

    The gate is initialized almost closed, so inserting an untrained adapter
    preserves the pretrained SAM3 representation.  ``language_mask`` follows
    the upstream SAM3 convention: ``True`` marks padded/invalid tokens.
    """

    def __init__(self, material_dim: int, sam_dim: int = 256, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = int(hidden_dim or sam_dim)
        self.material_dim = int(material_dim)
        self.sam_dim = int(sam_dim)
        self.adapter = nn.Sequential(
            nn.Linear(self.material_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.sam_dim),
            nn.LayerNorm(self.sam_dim),
        )
        self.gate = nn.Linear(self.material_dim, self.sam_dim)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -4.0)

    def forward(
        self,
        sam_tokens: Tensor,
        material_embedding: Tensor,
        language_mask: Tensor | None = None,
    ) -> Tensor:
        if sam_tokens.ndim != 3:
            raise ValueError("sam_tokens must have shape [L,B,D_sam]")
        length, batch, dim = sam_tokens.shape
        if dim != self.sam_dim:
            raise ValueError(f"expected SAM dimension {self.sam_dim}, got {dim}")
        if material_embedding.shape != (batch, self.material_dim):
            raise ValueError(
                f"material_embedding must have shape [{batch},{self.material_dim}]"
            )
        residual = torch.sigmoid(self.gate(material_embedding)) * self.adapter(material_embedding)
        residual = residual.unsqueeze(0).expand(length, -1, -1)
        if language_mask is not None:
            if language_mask.shape != (batch, length):
                raise ValueError("language_mask must have shape [B,L]")
            valid = (~language_mask.to(torch.bool)).transpose(0, 1).unsqueeze(-1)
            residual = residual * valid.to(residual.dtype)
        return sam_tokens + residual


__all__ = ["MaterialsSemanticAdapter"]
