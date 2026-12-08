"""Word-level tokenizers backed by a fixed vocabulary."""

from __future__ import annotations

from .preprocessing import join_tokens, split_text
from .vocab import UNKNOWN


class SimpleTokenizerV1:
    """Encode text to token IDs and decode IDs back to text.

    Every token in the input must exist in the vocabulary; an unknown token
    raises ``KeyError``. Use :class:`SimpleTokenizerV2` to map unknown tokens
    to ``<|unk|>`` instead.
    """

    def __init__(self, vocab: dict[str, int]):
        self.str_to_int = vocab
        self.int_to_str = {token_id: token for token, token_id in vocab.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.str_to_int)

    def tokenize(self, text: str) -> list[str]:
        """Split text into the tokens that ``encode`` looks up."""
        return split_text(text)

    def encode(self, text: str) -> list[int]:
        ids = []
        for token in self.tokenize(text):
            try:
                ids.append(self.str_to_int[token])
            except KeyError:
                raise KeyError(
                    f"Token {token!r} is not in the vocabulary. "
                    f"Use SimpleTokenizerV2 to map unknown tokens to {UNKNOWN}."
                ) from None
        return ids

    def decode(self, ids: list[int]) -> str:
        return join_tokens([self.int_to_str[token_id] for token_id in ids])


class SimpleTokenizerV2(SimpleTokenizerV1):
    """Like :class:`SimpleTokenizerV1`, but unknown tokens become ``<|unk|>``.

    The vocabulary must contain the ``<|unk|>`` token; build it with
    ``build_vocab(tokens, special_tokens=SPECIAL_TOKENS)``.
    """

    def __init__(self, vocab: dict[str, int]):
        if UNKNOWN not in vocab:
            raise ValueError(
                f"SimpleTokenizerV2 needs {UNKNOWN} in the vocabulary. "
                "Build it with build_vocab(tokens, special_tokens=SPECIAL_TOKENS)."
            )
        super().__init__(vocab)

    def tokenize(self, text: str) -> list[str]:
        return [token if token in self.str_to_int else UNKNOWN for token in split_text(text)]
