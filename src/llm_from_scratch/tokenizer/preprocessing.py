"""Text loading and regex-based splitting used by the simple word-level tokenizers."""

from __future__ import annotations

import os
import re

# Split on common punctuation, the double dash, or any whitespace character.
# The capturing group keeps the separators in the result, so punctuation
# survives as its own token instead of being thrown away.
SPLIT_PATTERN = re.compile(r'([,.:;?_!"()\']|--|\s)')

# A run of whitespace directly in front of punctuation. Joining tokens with
# spaces puts a space before every punctuation mark; this pattern removes it.
SPACE_BEFORE_PUNCTUATION = re.compile(r'\s+([,.:;?!"()\'])')


def load_text(path: str | os.PathLike[str], encoding: str = "utf-8") -> str:
    """Read a whole text file into a single string."""
    with open(path, "r", encoding=encoding) as f:
        return f.read()


def split_text(text: str) -> list[str]:
    """Split text into word and punctuation tokens, dropping whitespace.

    >>> split_text("Hello, world. Is this-- a test?")
    ['Hello', ',', 'world', '.', 'Is', 'this', '--', 'a', 'test', '?']
    """
    return [piece.strip() for piece in SPLIT_PATTERN.split(text) if piece.strip()]


def join_tokens(tokens: list[str]) -> str:
    """Join tokens with spaces, then remove the space before punctuation.

    >>> join_tokens(['Hello', ',', 'world', '.'])
    'Hello, world.'
    """
    return SPACE_BEFORE_PUNCTUATION.sub(r"\1", " ".join(tokens))
