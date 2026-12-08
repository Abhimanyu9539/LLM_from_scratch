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

    The token stream is stored once as a single tensor and windows are sliced
    on demand, instead of storing a separate tensor per window.
    """

    def __init__(self, txt: str, tokenizer, max_length: int, stride: int):
        if max_length < 1 or stride < 1:
            raise ValueError("max_length and stride must be positive integers")

        token_ids = tokenizer.encode(txt, allowed_special={END_OF_TEXT})
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.max_length = max_length
        # Every window needs max_length input tokens plus one more for the
        # last target, so a window may start at most at len - max_length - 1.
        self.starts = range(0, len(token_ids) - max_length, stride)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[idx]
        end = start + self.max_length
        return self.token_ids[start:end], self.token_ids[start + 1 : end + 1]


def create_dataloader_v1(
    txt: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    tokenizer=None,
) -> DataLoader:
    """Tokenize ``txt`` and return a DataLoader of (inputs, targets) batches.

    Both tensors in a batch have shape ``(batch_size, max_length)``. The GPT-2
    BPE tokenizer is used unless another tiktoken-style tokenizer is given.
    """
    if tokenizer is None:
        tokenizer = get_bpe_tokenizer("gpt2")

    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
