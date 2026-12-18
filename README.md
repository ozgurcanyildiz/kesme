# kesme

[![CI](https://github.com/ozgurcanyildiz/kesme/actions/workflows/ci.yml/badge.svg)](https://github.com/ozgurcanyildiz/kesme/actions/workflows/ci.yml)

A Turkish-aware BPE tokenizer toolkit. It includes:

* a **pre-tokenizer** that stops GPT-style regexes from cutting Turkish suffixes in half;
* **kesme-tr-32k**, a 32k byte-level BPE tokenizer trained on Turkish web text with some English and code. It ships in both Hugging Face and tiktoken format;
* a **benchmark** that scores any tokenizer on Turkish. It covers efficiency plus two linguistic checks: whether suffixes survive and whether cuts land on morpheme boundaries.

*Kesme* is Turkish for "apostrophe", and the whole project started from one.

![Tokens per word on Turkish text](docs/tokens-per-word.svg)

On held-out Turkish web text, kesme-tr-32k needs **26% fewer tokens than GPT-4o's o200k**, **36% fewer than Qwen3**
and **45% fewer than GPT-4's cl100k**, with a vocabulary 3–6× smaller. For a model, that means more Turkish
in every context window and fewer forward passes per answer.

## The bug that started it

Byte-level BPE tokenizers (GPT-2, GPT-4, Llama 3, nanochat, …) first split text with a regex and only merge bytes
inside a chunk. That regex opens with an English contraction rule, `'(?i:[sdmt]|ll|ve|re)`, so `it's` becomes `it`+`'s`.

Turkish writes case suffixes on proper nouns after an apostrophe. The English rule grabs the suffix's first letter
and strands the rest:

```console
$ kesme split "Ankara'da Türkiye'mizde don't" --pattern cl100k
Ankara | 'd | a |  Türkiye | 'm | izde |  don | 't

$ kesme split "Ankara'da Türkiye'mizde don't"          # kesme's pattern
Ankara | 'da |  Türkiye | 'mizde |  don | 't
```

The fix replaces that rule with a single one, `'\p{L}+`. An apostrophe plus letters becomes one chunk, so `'da`, `'dan`
and `'nın` become shared tokens across every proper noun, and English contractions split exactly as before
(`patterns.py`). How the change plays out (it helps less than you might expect) is covered under
[What the regex change is worth](#what-the-regex-change-is-worth).

## Install & use

```bash
git clone https://github.com/ozgurcanyildiz/kesme && cd kesme   # the tokenizer files live in the repo
pip install -e .                                                # add [parquet,hub] for the benchmark
```

```console
$ kesme tokens "Ankara'dan İstanbul'a gidiyoruz." -t tokenizers/kesme-tr-32k -t tiktoken:o200k_base
kesme-tr-32k (6 tokens): Ankara | 'dan |  İstanbul | 'a |  gidiyoruz | .
o200k_base (9 tokens): An | kara | 'd | an |  İstanbul | 'a |  gid | iyoruz | .

$ kesme eval -c turkish.parquet -t tokenizers/kesme-tr-32k -t hf:Qwen/Qwen3-0.6B -t tiktoken:cl100k_base
$ kesme train corpus.txt -o my-tok --vocab 32768 --pattern tr      # Rust trainer (HF tokenizers)
$ kesme train corpus.txt -o my-tok --vocab 4096 --backend ref      # the readable pure-Python trainer
```

To load the tokenizer from Python:

```python
from transformers import PreTrainedTokenizerFast  # Hugging Face

tok = PreTrainedTokenizerFast(tokenizer_file="tokenizers/kesme-tr-32k/tokenizer.json")

from kesme.bpe import load_dir  # tiktoken

enc = load_dir("tokenizers/kesme-tr-32k")
enc.encode("Türkiye'mizde", allowed_special="all")
```

`tokenizer.json` and `kesme.tiktoken` produce **identical ids**. The converter rebuilds Hugging Face merge lists from
tiktoken ranks. The tests check id-for-id equality on GPT-2's real 50k vocabulary, on random Unicode and on the shipped
tokenizer. A one-off check on 4,000 Turkish and English documents found 0 differences.

## Benchmark

`python bench/run.py --tr <fineweb2 tur_Latn test parquet> --en <english parquet>` regenerates everything below
(`bench/results/`). The evaluation text is the FineWeb-2 `tur_Latn` **test** split (`bench/fetch_corpus.py`), and
kesme was trained only on the train split. CI repeats a smaller run on every push.

| tokenizer | vocab | tokens/word ↓ | bytes/token ↑ | 3+ tokens ↓ | `'ek` intact ↑ | morph cut precision ↑ | morph recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| ytu-ce-cosmos/turkish-gpt2 | 50,257 | 1.553 | 5.41 | 4.8% | 85.0% | 0.804 | 0.143 |
| **kesme-tr-32k** | 32,727 | **1.651** | 5.09 | 7.3% | **96.7%** | **0.824** | 0.236 |
| TURKCELL/Turkcell-LLM-7b-v1 | 48,351 | 1.935 | 4.34 | 15.8% | 98.2% | 0.504 | 0.224 |
| gemma-3 | 262,144 | 2.202 | 3.82 | 23.5% | 96.3% | 0.449 | 0.344 |
| Llama-3.2 | 128,000 | 2.225 | 3.78 | 27.5% | 79.0% | 0.370 | 0.340 |
| o200k_base (GPT-4o) | 200,019 | 2.233 | 3.76 | 27.5% | 75.8% | 0.413 | 0.359 |
| Mistral-Nemo | 131,072 | 2.504 | 3.35 | 35.8% | 80.5% | 0.365 | 0.429 |
| Qwen3 | 151,643 | 2.590 | 3.24 | 39.2% | 58.1% | 0.369 | 0.402 |
| cl100k_base (GPT-4) | 100,277 | 2.986 | 2.81 | 51.5% | 57.9% | 0.297 | 0.452 |
| DeepSeek-V3 | 128,000 | 3.140 | 2.68 | 54.9% | 77.0% | 0.286 | 0.479 |
| gpt2 | 50,257 | 3.780 | 2.22 | 64.9% | 59.2% | 0.272 | 0.575 |

**What the columns mean** (`src/kesme/metrics.py`):

* **tokens/word** is fertility, and lower is better. **3+ tokens** is the share of words shattered into three or more pieces.
* **`'ek` intact** checks every `Name'suffix` in the corpus. The writer's apostrophe marks the stem/suffix boundary, so
  each occurrence is a free, exact gold label. The suffix counts as intact if it starts at a token boundary and is not
  split further (`'dan`, or `'` + `dan`).
* **morph cut precision** answers this: when a tokenizer cuts *inside* a word, how often is the cut at a real morpheme
  boundary (`ev|ler|imiz|den`)? It is scored against 145 hand-segmented words (`src/kesme/data/morph_gold_tr.tsv`).
  Recall is shown but should not be ranked on. A tokenizer that keeps `evlerimizden` as one token makes no cut and
  scores recall 0, which is a compression win, not a linguistic failure.

**Reading it honestly:**

* The Turkish-only Cosmos GPT-2 tokenizer is more compact on Turkish (1.55 vs 1.65), but it has a larger vocabulary
  and **1.97 tokens/word on English**. kesme-tr-32k keeps English at 1.59 because ~10% of its training text was English
  and ~5% code. Every tokenizer's English/Turkish trade-off is in `bench/results/results.md`. OpenAI's and Meta's
  tokenizers pay 1.72–2.82× more tokens for Turkish than for English. kesme pays 1.04×.
* Morph precision tracks Turkish-specific training (0.80–0.82) much more than vocabulary size. Gemma's 262k
  vocabulary only reaches 0.45.
* The gold list is small, hand-made by one annotator, and mostly inflection. It is also sensitive to small vocabulary
  changes: retraining the same recipe with a different English source moved morph precision by about ±0.05
  (0.770 → 0.824 for kesme-tr-32k, 0.826 → 0.761 for the ablation pair), while every other column moved by under
  0.3%. Read the morph columns as tiers (Turkish-trained ≈ 0.8, multilingual ≈ 0.3–0.45), not as a ranking.

## What the regex change is worth

Two 32k tokenizers were trained on identical data and differ **only** in the pre-tokenizer regex (`bench/ablation/`):

| | tokens/word | `'ek` intact | morph cut precision |
|---|---:|---:|---:|
| nanochat / GPT-4 regex | 1.635 | 82.6% | 0.761 |
| kesme regex | 1.633 | **96.8%** | 0.761 |

Each tokenizer was then used to train the same small GPT from scratch (nanochat, depth 6, 49M Turkish tokens, one
RTX 4050 laptop GPU, 9 min per run). Validation is the held-out FineWeb-2 test split, and bits-per-byte keeps the
comparison independent of the tokenizer. (These runs used the first version of the ablation tokenizers, whose 8%
English came from ClimbMix. The data was otherwise the same; efficiency and suffix integrity of the two versions agree
within 0.2%.)

| tokenizer used for pre-training | val bpb ↓ | XCOPA-tr (n=500) | Belebele-tr (n=900) |
|---|---:|---:|---:|
| nanochat's English tokenizer | 1.272 | 52.6% | 26.9% |
| Turkish-trained, GPT-4 regex | 1.115 (−12.4%) | 56.4% | 28.2% |
| Turkish-trained, kesme regex | 1.112 (−12.6%) | 55.0% | 28.2% |

XCOPA and Belebele are scored by option log-likelihood (chance is 50% / 25%; standard errors ≈ 2.2 / 1.5 points). The
d6 logs are in `bench/results/d6-logs/`.

The conclusions:

1. **The tokenizer's training language matters a lot.** Switching from an English to a Turkish-trained tokenizer cut
   bits-per-byte by 12.5% at equal compute.
2. **The regex fix matters for the tokens, not (yet) for the loss.** It makes Turkish suffixes intact (83% → 97%) at
   no efficiency cost. The bpb gain is 0.2%, from a single seed per arm, which is inside run-to-run noise. I report
   it as "no measurable effect at this scale", not as a win. The benefit I expect is consistency: one `'dan` token
   shared by every proper noun instead of `'d` + `an` glued to whatever follows. That should matter more for
   generation quality than for loss, and it is the next thing to measure (3+ seeds, longer runs).

The first version of kesme-tr-32k (the same recipe with ClimbMix English) was also used to pre-train a depth-12 model
on 2.46B tokens on Kaggle's free 2×T4. It reached **0.797 val bpb, 58.2% XCOPA-tr and 30.1% Belebele-tr**. That model
is not distributed here.

## How it is built

```
src/kesme/
  patterns.py    pre-tokenization regexes (GPT-2, GPT-4, nanochat, kesme) + split()
  bpe.py         reference byte-level BPE trainer (heap + incremental pair counts), .tiktoken I/O
  convert.py     tiktoken ranks -> Hugging Face tokenizer.json (merge reconstruction, id-for-id equal)
  tokenizer.py   one interface over tiktoken / HF / local tokenizers: token count + char boundaries
  metrics.py     efficiency, apostrophe-suffix integrity, morpheme-boundary precision/recall
  normalize.py   Turkish case mapping (I/ı, İ/i) and safe normalization
  data/morph_gold_tr.tsv   145 hand-segmented words (CC0)
bench/           run.py (tables), plot.py (chart), fetch_corpus.py, ablation tokenizers, results
tokenizers/kesme-tr-32k/   tokenizer.json + kesme.tiktoken + kesme.json (pattern, special tokens, training mix)
```

Some details that took the most care:

* **Character boundaries across libraries.** tiktoken returns bytes, and Hugging Face returns character offsets that
  overlap when a token ends halfway through `ğ`. Both are mapped to the same "a token starts at character *i*" set,
  and a test checks that the two paths agree.
* **Rebuilding merges from ranks.** tiktoken stores no merge list. For every token, `convert.py` emits each split into
  two lower-ranked tokens, ordered by the merged token's rank, and sets `ignore_merges` to mirror tiktoken's
  whole-chunk shortcut.
* **The reference trainer** keeps pair counts incrementally and uses a lazy max-heap. It breaks ties by token id, so
  the result does not depend on document order (a test checks this).

## Training data and licence

kesme-tr-32k was trained by the author on about 1.94B characters: 84% FineWeb-2 `tur_Latn` (train split; ODC-By 1.0),
10% English from FineWeb (`sample-10BT`; ODC-By 1.0), and 5% Godot/GDScript code: godot-dodo (MIT-licensed
repositories), Godot demo projects and class reference (MIT) and the Godot docs (CC BY 3.0).
The exact mix is in `tokenizers/kesme-tr-32k/kesme.json`. The 32 `<|rezerv_N|>` special tokens are reserved for
later fine-tuning (tool calls, roles) so the embedding matrix never needs resizing.

Every source permits commercial use. An earlier version used English from Nemotron-ClimbMix (CC BY-NC 4.0). It was
retrained with FineWeb on the same recipe before release, and the benchmark numbers barely moved
(tokens/word 1.652 → 1.651, suffix integrity 97.0% → 96.7%).

Code and tokenizer files: MIT (attribution for the training data as listed above). Gold morphology list: CC0.
