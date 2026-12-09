"""Sliding-window dataset and DataLoader for next-token prediction."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset

from ..tokenizer.bpe_tokenizer import get_bpe_tokenizer
from ..tokenizer.vocab import END_OF_TEXT


class GPTDatasetV1(Dataset):
    """Input/target pairs cut from one long token stream.

    A window of ``max_length`` tokens slides over the encoded text, moving
    ``stride`` tokens each step. The target for every window is the same
    window shifted one token to the right, so position ``i`` of the target is
    the token that follows position ``i`` of the input.

    Every window is cut out when the dataset is built and stored as its own
    pair of tensors.
    """

    def __init__(self, txt: str, tokenizer, max_length: int, stride: int):
        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []

        # Encode the full text once
        token_ids = tokenizer.encode(txt, allowed_special={END_OF_TEXT})

        # Each window of max_length tokens is one input; its target is the
        # same window shifted one token to the right
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self) -> int:
        # Number of examples
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # One (input, target) pair
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(
    txt: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Tokenize ``txt`` with the GPT-2 BPE tokenizer and return a DataLoader.

    Each batch is an (inputs, targets) pair of tensors, both of shape
    ``(batch_size, max_length)``.
    """
    # The GPT-2 BPE tokenizer from the tokenizer stage
    tokenizer = get_bpe_tokenizer("gpt2")

    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
    return dataloader
