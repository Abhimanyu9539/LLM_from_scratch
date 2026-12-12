"""Run the text-to-embeddings pipeline end to end.

    python main.py
    python main.py --max-length 8 --stride 8 --batch-size 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from llm_from_scratch.data import create_dataloader_v1
from llm_from_scratch.embeddings import GPTInputEmbedding
from llm_from_scratch.tokenizer import (
    END_OF_TEXT,
    SPECIAL_TOKENS,
    SimpleTokenizerV2,
    build_vocab,
    encode_with_eot,
    get_bpe_tokenizer,
    load_text,
    split_text,
)

DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "tinyshakespeare.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="training text file")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4, help="tokens per training sequence")
    parser.add_argument("--stride", type=int, default=4, help="tokens the window moves between sequences")
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    section("1. Load text")
    raw_text = load_text(args.data)
    print(f"File: {args.data}")
    print(f"Characters: {len(raw_text):,}")
    print(repr(raw_text[:100]))

    section("2. Word-level tokenizer")
    words = split_text(raw_text)
    vocab = build_vocab(words, special_tokens=SPECIAL_TOKENS)
    simple = SimpleTokenizerV2(vocab)
    print(f"Tokens: {len(words):,}   Vocabulary size: {simple.vocab_size:,}")
    sample = f"Hello, do you like tea? {END_OF_TEXT} In the sunlit terraces of the palace."
    ids = simple.encode(sample)
    print(f"Input:   {sample}")
    print(f"IDs:     {ids}")
    print(f"Decoded: {simple.decode(ids)}")

    section("3. BPE tokenizer (GPT-2)")
    bpe = get_bpe_tokenizer("gpt2")
    bpe_ids = encode_with_eot(bpe, sample)
    print(f"Vocabulary size: {bpe.n_vocab:,}")
    print(f"IDs:     {bpe_ids}")
    print(f"Decoded: {bpe.decode(bpe_ids)}")
    print(f"BPE tokens in the full text: {len(bpe.encode(raw_text)):,}")

    section("4. DataLoader")
    loader = create_dataloader_v1(
        raw_text,
        batch_size=args.batch_size,
        max_length=args.max_length,
        stride=args.stride,
        shuffle=False,
    )
    inputs, targets = next(iter(loader))
    print(f"Batches per epoch: {len(loader):,}")
    print(f"Inputs {tuple(inputs.shape)}:\n{inputs}")
    print(f"Targets {tuple(targets.shape)}:\n{targets}")

    embedding = GPTInputEmbedding(bpe.n_vocab, args.embed_dim, context_length=args.max_length)

    section("5. Token embeddings")
    token_embeddings = embedding.token_embedding(inputs)
    print(f"Token IDs {tuple(inputs.shape)} -> token embeddings {tuple(token_embeddings.shape)}")

    section("6. Positional embeddings")
    seq_len = inputs.shape[1]
    pos_embeddings = embedding.pos_embedding(seq_len)
    print(f"Positions 0-{seq_len - 1} -> positional embeddings {tuple(pos_embeddings.shape)}")

    section("7. Input embeddings")
    input_embeddings = embedding(inputs)
    print(f"Token IDs {tuple(inputs.shape)} -> input embeddings {tuple(input_embeddings.shape)}")
    print(f"Equal to token + positional embeddings: {torch.equal(input_embeddings, token_embeddings + pos_embeddings)}")


if __name__ == "__main__":
    main()
