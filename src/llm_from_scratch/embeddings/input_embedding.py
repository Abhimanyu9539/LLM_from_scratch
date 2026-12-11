"""Token and positional embeddings, the input layer of a GPT model."""

from __future__ import annotations

import torch
from torch import nn


class GPTInputEmbedding(nn.Module):
    """Turn token IDs into input embeddings: token embeddings plus positional embeddings.

    Input:  token IDs of shape ``(batch, seq_len)``
    Output: input embeddings of shape ``(batch, seq_len, output_dim)``
    """

    def __init__(self, vocab_size: int, output_dim: int, context_length: int):
        super().__init__()
        # One trainable vector per token ID
        self.token_embedding_layer = nn.Embedding(vocab_size, output_dim)
        # One trainable vector per position, 0 to context_length - 1
        self.pos_embedding_layer = nn.Embedding(context_length, output_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[1]

        token_embeddings = self.token_embedding_layer(token_ids)
        pos_embeddings = self.pos_embedding_layer(torch.arange(seq_len, device=token_ids.device))

        # (batch, seq_len, output_dim) + (seq_len, output_dim): the same
        # position vectors are added to every sequence in the batch
        input_embeddings = token_embeddings + pos_embeddings
        return input_embeddings
