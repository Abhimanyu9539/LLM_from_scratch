"""Token and absolute positional embeddings, the input layer of a GPT model."""

from __future__ import annotations

import torch
from torch import nn


class GPTInputEmbedding(nn.Module):
    """Map token IDs to vectors and add a learned vector for each position.

    Input:  token IDs of shape ``(batch, seq_len)``
    Output: embeddings of shape ``(batch, seq_len, embed_dim)``
    """

    def __init__(self, vocab_size: int, embed_dim: int, context_length: int):
        super().__init__()
        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(context_length, embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[-1]
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds the context length {self.context_length}"
            )
        positions = torch.arange(seq_len, device=token_ids.device)
        # (batch, seq_len, dim) + (seq_len, dim) broadcasts across the batch.
        return self.token_embedding(token_ids) + self.position_embedding(positions)
