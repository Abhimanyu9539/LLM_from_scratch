# LLM From Scratch

A GPT-style language model built step by step. This first stage covers the
input pipeline: tokenization, vocabulary, BPE, sliding-window data loading,
and token and positional embeddings. The training text is `data/tinyshakespeare.txt`.

## Layout

```
LLM_FROM_SCRATCH/
├── data/
│   └── tinyshakespeare.txt       Training text
├── notebooks/
│   ├── 01_Tokenizer.ipynb        Step-by-step walkthrough of the pipeline
│   ├── 02_Data_Loader_Input_Output_Pairs.ipynb
│   │                             Input-target pairs, Dataset and DataLoader in depth
│   ├── 03_Token_Embeddings.ipynb Token embeddings: from token IDs to vectors
│   └── 04_Positional_Embeddings.ipynb
│                                 Positional embeddings and input embeddings
├── main.py                       Runs the whole pipeline from the command line
├── src/llm_from_scratch/
│   ├── tokenizer/
│   │   ├── preprocessing.py      load_text, split_text, join_tokens
│   │   ├── vocab.py              build_vocab, special token constants
│   │   ├── simple_tokenizer.py   SimpleTokenizerV1, SimpleTokenizerV2
│   │   └── bpe_tokenizer.py      get_bpe_tokenizer (GPT-2 BPE via tiktoken)
│   ├── data/
│   │   └── dataset.py            GPTDatasetV1, create_dataloader_v1
│   └── embeddings/
│       ├── token_embedding.py    TokenEmbedding (one vector per token ID)
│       ├── positional_embedding.py
│       │                         PositionalEmbedding (one vector per position)
│       └── input_embedding.py    GPTInputEmbedding (token + position)
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The first call to `tiktoken.get_encoding("gpt2")` downloads the GPT-2 BPE
files, so it needs internet access once. After that they are cached. If that
download fails with `CERTIFICATE_VERIFY_FAILED` (common behind a proxy or
antivirus HTTPS scanning), run `pip install pip-system-certs` in the venv.

## Run

```
python main.py
python main.py --max-length 8 --stride 8 --batch-size 4
```

For the notebooks, open `notebooks/01_Tokenizer.ipynb`,
`notebooks/02_Data_Loader_Input_Output_Pairs.ipynb`,
`notebooks/03_Token_Embeddings.ipynb` or
`notebooks/04_Positional_Embeddings.ipynb` and select the project's `.venv` as
the kernel. Paths in the notebooks are relative to the `notebooks/`
folder.

## Usage

```python
from llm_from_scratch.tokenizer import (
    SPECIAL_TOKENS, SimpleTokenizerV2, build_vocab, load_text, split_text,
)
from llm_from_scratch.data import create_dataloader_v1
from llm_from_scratch.embeddings import GPTInputEmbedding, PositionalEmbedding, TokenEmbedding

text = load_text("data/tinyshakespeare.txt")
tokenizer = SimpleTokenizerV2(build_vocab(split_text(text), SPECIAL_TOKENS))

loader = create_dataloader_v1(text, batch_size=8, max_length=4, stride=4, shuffle=False)
inputs, targets = next(iter(loader))                     # (8, 4) each

tok = TokenEmbedding(vocab_size=50257, output_dim=256)(inputs)      # (8, 4, 256)
pos = PositionalEmbedding(context_length=4, output_dim=256)(4)       # (4, 256)

embed = GPTInputEmbedding(vocab_size=50257, output_dim=256, context_length=4)
x = embed(inputs)                                        # (8, 4, 256), token + position
```
