"""Input embeddings, the input layer of a GPT model: token plus positional embeddings."""

from __future__ import annotations

import torch
from torch import nn

from .positional_embedding import PositionalEmbedding
from .token_embedding import TokenEmbedding


class GPTInputEmbedding(nn.Module):
    """Turn token IDs into input embeddings: token embeddings plus positional embeddings.

    Input:  token IDs of shape ``(batch, seq_len)``
    Output: input embeddings of shape ``(batch, seq_len, output_dim)``
    """

    def __init__(self, vocab_size: int, output_dim: int, context_length: int):
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, output_dim)
        self.pos_embedding = PositionalEmbedding(context_length, output_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[1]

        token_embeddings = self.token_embedding(token_ids)
        pos_embeddings = self.pos_embedding(seq_len)

        # (batch, seq_len, output_dim) + (seq_len, output_dim): the same
        # position vectors are added to every sequence in the batch
        input_embeddings = token_embeddings + pos_embeddings
        return input_embeddings
