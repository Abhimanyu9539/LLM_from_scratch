"""Absolute positional embeddings: one trainable vector per position."""

from __future__ import annotations

import torch
from torch import nn


class PositionalEmbedding(nn.Module):
    """Return one vector for each position 0 to seq_len - 1.

    The table has ``context_length`` rows, so ``seq_len`` can be at most
    ``context_length``.

    Input:  the sequence length ``seq_len``
    Output: positional embeddings of shape ``(seq_len, output_dim)``
    """

    def __init__(self, context_length: int, output_dim: int):
        super().__init__()
        # One row per position, 0 to context_length - 1
        self.pos_embedding_layer = nn.Embedding(context_length, output_dim)

    def forward(self, seq_len: int) -> torch.Tensor:
        positions = torch.arange(seq_len, device=self.pos_embedding_layer.weight.device)
        pos_embeddings = self.pos_embedding_layer(positions)
        return pos_embeddings
