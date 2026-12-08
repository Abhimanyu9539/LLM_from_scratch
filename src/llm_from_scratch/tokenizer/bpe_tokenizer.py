"""Byte pair encoding (BPE) tokenizer, using OpenAI's tiktoken implementation."""

from __future__ import annotations

import tiktoken

from .vocab import END_OF_TEXT


def get_bpe_tokenizer(encoding_name: str = "gpt2") -> tiktoken.Encoding:
    """Return a tiktoken encoding, GPT-2 by default (50,257 tokens).

    The first call downloads the vocabulary files and caches them locally.
    """
    return tiktoken.get_encoding(encoding_name)


def encode_with_eot(tokenizer: tiktoken.Encoding, text: str) -> list[int]:
    """Encode text, treating ``<|endoftext|>`` in it as the special token.

    tiktoken refuses special tokens in input text unless they are explicitly
    allowed, to guard against special tokens smuggled in through user input.
    """
    return tokenizer.encode(text, allowed_special={END_OF_TEXT})
