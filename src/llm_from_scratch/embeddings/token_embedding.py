"""Token embeddings: one trainable vector per token ID."""

from __future__ import annotations

import torch
from torch import nn


class TokenEmbedding(nn.Module):
    """Replace every token ID with its row of the embedding table.

    Input:  token IDs of shape ``(batch, seq_len)``
    Output: token embeddings of shape ``(batch, seq_len, output_dim)``
    """

    def __init__(self, vocab_size: int, output_dim: int):
        super().__init__()
        # One row per token ID in the vocabulary
        self.token_embedding_layer = nn.Embedding(vocab_size, output_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        token_embeddings = self.token_embedding_layer(token_ids)
        return token_embeddings
