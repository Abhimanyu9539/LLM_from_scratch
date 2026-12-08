"""Vocabulary construction and special token definitions."""

from __future__ import annotations

from collections.abc import Iterable

# Separates unrelated documents that are concatenated into one training stream.
END_OF_TEXT = "<|endoftext|>"
# Stands in for any token that is not in the vocabulary.
UNKNOWN = "<|unk|>"

SPECIAL_TOKENS: tuple[str, ...] = (END_OF_TEXT, UNKNOWN)


def build_vocab(tokens: Iterable[str], special_tokens: Iterable[str] = ()) -> dict[str, int]:
    """Map every unique token to an integer ID.

    Regular tokens are sorted so that IDs are reproducible across runs.
    Special tokens are appended after them, in the order given, so they get
    the highest IDs. A special token that already occurs in ``tokens`` keeps
    its sorted position and is not added twice.
    """
    ordered = sorted(set(tokens))
    seen = set(ordered)
    for token in special_tokens:
        if token not in seen:
            ordered.append(token)
            seen.add(token)
    return {token: token_id for token_id, token in enumerate(ordered)}
