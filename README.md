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

**[Try it in your browser →](https://ozgurcanyildiz.github.io/kesme/demo/)** Type Turkish and watch kesme, GPT-4o and
GPT-4 tokenize it side by side. The page runs a dependency-free JavaScript BPE (`demo/bpe.js`); a test checks that it
matches tiktoken id for id.

[![The in-browser demo](docs/demo.jpg)](https://ozgurcanyildiz.github.io/kesme/demo/)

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
pip install https://github.com/ozgurcanyildiz/kesme/releases/download/v0.3.0/kesme-0.3.0-py3-none-any.whl
pip install "kesme[parquet,hub] @ git+https://github.com/ozgurcanyildiz/kesme"   # extras for the benchmark
```

The tokenizer ships inside the package, so no clone is needed:

```python
import kesme

enc = kesme.load_tokenizer()  # tiktoken.Encoding
enc.encode("Türkiye'mizde", allowed_special="all")

tok = kesme.load_tokenizer(backend="hf")  # tokenizers.Tokenizer
from transformers import PreTrainedTokenizerFast

hf = PreTrainedTokenizerFast(tokenizer_object=tok)
```

```console
$ kesme tokens "Ankara'dan İstanbul'a gidiyoruz." -t kesme:kesme-tr-32k -t tiktoken:o200k_base
kesme-tr-32k (6 tokens): Ankara | 'dan |  İstanbul | 'a |  gidiyoruz | .
o200k_base (9 tokens): An | kara | 'd | an |  İstanbul | 'a |  gid | iyoruz | .

$ kesme eval -c turkish.parquet -t kesme:kesme-tr-32k -t hf:Qwen/Qwen3-0.6B -t tiktoken:cl100k_base
$ kesme train corpus.txt -o my-tok --vocab 32768 --pattern tr      # Rust trainer (HF tokenizers)
$ kesme train corpus.txt -o my-tok --vocab 4096 --backend ref      # the readable pure-Python trainer
```

`tokenizer.json` and `kesme.tiktoken` produce **identical ids**. The converter rebuilds Hugging Face merge lists from
tiktoken ranks. The tests check id-for-id equality on GPT-2's real 50k vocabulary, on random Unicode and on the shipped
tokenizer. A one-off check on 4,000 Turkish and English documents found 0 differences.

## Benchmark

`python bench/run.py --tr <fineweb2 tur_Latn test parquet> --en <english parquet>` regenerates everything below
(`bench/results/`). The evaluation text is the FineWeb-2 `tur_Latn` **test** split (`bench/fetch_corpus.py`), and
kesme was trained only on the train split. CI repeats a smaller run on every push.

| tokenizer | vocab | tokens/word ↓ | 3+ tokens ↓ | `'ek` intact ↑ | morph cut precision ↑ | MB/s ↑ |
|---|---:|---:|---:|---:|---:|---:|
| ytu-ce-cosmos/turkish-gpt2 | 50,257 | 1.553 ±0.013 | 4.8% | 85.0% ±1.6% | 0.727 ±0.016 | 3.2 |
| **kesme-tr-32k** | 32,768 | 1.651 ±0.015 | 7.3% | 96.7% ±0.4% | 0.713 ±0.015 | 19.1 |
| TURKCELL/Turkcell-LLM-7b-v1 | 48,351 | 1.935 ±0.017 | 15.8% | 98.2% ±0.4% | 0.565 ±0.014 | 4.0 |
| gemma-3 | 262,144 | 2.202 ±0.017 | 23.5% | 96.3% ±0.6% | 0.490 ±0.012 | 4.4 |
| Llama-3.2 | 128,000 | 2.225 ±0.015 | 27.5% | 79.0% ±1.7% | 0.436 ±0.012 | 3.3 |
| o200k_base (GPT-4o) | 200,019 | 2.233 ±0.016 | 27.5% | 75.8% ±1.6% | 0.472 ±0.011 | 17.0 |
| Mistral-Nemo | 131,072 | 2.504 ±0.018 | 35.8% | 80.5% ±1.2% | 0.363 ±0.008 | 3.2 |
| Qwen3 | 151,643 | 2.590 ±0.016 | 39.2% | 58.1% ±1.5% | 0.406 ±0.010 | 3.0 |
| cl100k_base (GPT-4) | 100,277 | 2.986 ±0.019 | 51.5% | 57.9% ±1.5% | 0.354 ±0.008 | 13.3 |
| DeepSeek-V3 | 128,000 | 3.140 ±0.020 | 54.9% | 77.0% ±1.3% | 0.329 ±0.007 | 2.9 |
| gpt2 | 50,257 | 3.780 ±0.026 | 64.9% | 59.2% ±1.6% | 0.303 ±0.005 | 14.0 |

± is the half-width of a paired 95% bootstrap interval (1,000 resamples of the 2,000 documents, or of the 4,222 gold
words). Morph recall, bytes/token, the hand-made gold list's scores and the English control are in
`bench/results/results.md`.

**What the columns mean** (`src/kesme/metrics.py`):

* **tokens/word** is fertility, and lower is better. **3+ tokens** is the share of words shattered into three or more pieces.
* **MB/s** is single-thread encoding speed (one call per document, best of three). It mostly measures the *library*:
  tiktoken-backed tokenizers run at 13–21 MB/s and Hugging Face `tokenizers` at about 3–4 MB/s, kesme included (4.8 MB/s
  through `tokenizer.json`). Repeated runs vary by about ±15%.
* **`'ek` intact** checks every `Name'suffix` in the corpus. The writer's apostrophe marks the stem/suffix boundary, so
  each occurrence is a free, exact gold label. The suffix counts as intact if it starts at a token boundary and is not
  split further (`'dan`, or `'` + `dan`).
* **morph cut precision** answers this: when a tokenizer cuts *inside* a word, how often is the cut at a real morpheme
  boundary (`ev|ler|imiz|den`)? It is scored against 4,222 attested Turkish word forms with known boundaries (see
  [the gold set](#a-gold-set-that-builds-itself)). Recall is shown but should not be ranked on. A tokenizer that keeps
  `evlerimizden` as one token makes no cut and scores recall 0, which is a compression win, not a linguistic failure.

**Reading it honestly:**

* The Turkish-only Cosmos GPT-2 tokenizer is more compact on Turkish (1.55 vs 1.65), but it has a 50k vocabulary.
  At **equal size the two are tied**: kesme's 48k sweep point scores 1.564 ±0.014 against Cosmos's 1.553 ±0.013 (see
  the sweep below), while keeping suffixes intact (97.6% vs 85.0%) and costing far less on English (Cosmos needs
  **1.97 tokens/word on English**). kesme-tr-32k keeps English at 1.59 because ~10% of its training text was English
  and ~5% code. Every tokenizer's English/Turkish trade-off is in `bench/results/results.md`. OpenAI's and Meta's
  tokenizers pay 1.72–2.82× more tokens for Turkish than for English. kesme pays 1.04×.
* Morph precision tracks Turkish-specific training much more than vocabulary size. The two Turkish-trained
  tokenizers are tied (0.727 ±0.016 vs 0.713 ±0.015), Turkcell's Turkish-extended Mistral vocabulary reaches 0.565,
  and the multilingual tokenizers sit at 0.30–0.49. Gemma's 262k vocabulary reaches only 0.49.

## A gold set that builds itself

The first version of the morph metric used 145 hand-segmented words, and its intervals were ±0.08–0.12, too wide
to rank anything. Retraining a tokenizer with a different English source moved it by ±0.05. Writing hundreds more by
hand would be slow and error-prone, so `kesme.morph` *generates* them instead:

* a small rule engine for regular Turkish inflection: two- and four-way vowel harmony, `d/t` assimilation, buffer
  letters (`kapı+yı`, `aile+si+ne`), the future `k → ğ` (`gel+eceğ+im`), and stem softening and vowel loss from
  explicit alternates (`kitap → kitab+ı`, `ağız → ağz+ı`), never from guesses;
* 76 noun and 37 verb stems through plural × possessive × case and tense × negation × person paradigms produce
  6,863 forms, and their boundaries are known by construction;
* 682 forms that the paradigms reach with *two* different segmentations (`kitabını` = `kitab+ın+ı` "your book" or
  `kitab+ı+nı` "his book") are dropped, because no single answer is right;
* the rest are kept only if they occur ≥ 5 times in 168k FineWeb-2 **train** documents, which also filters out any
  form a rule over-generates. 4,222 remain: 3,260 noun forms and 962 verb forms.

A test checks that the generator agrees with every hand-segmented word it can also produce. The intervals shrank
6–7× (to ±0.005–0.016), and the noisy 48k outlier of the old list (0.88) disappeared into a smooth trend. The
generated set covers regular inflection only (no derivation, no irregular stems), so it measures a well-defined
slice of Turkish morphology rather than all of it.

## How vocabulary size trades off

Same data and regex, five sizes (`bench/sweep/`, special tokens included in the count):

| vocab | tokens/word ↓ | 3+ tokens ↓ | `'ek` intact ↑ | morph cut precision ↑ | morph recall |
|---:|---:|---:|---:|---:|---:|
| 16k | 1.835 ±0.016 | 12.3% | 93.7% | 0.695 ±0.013 | 0.384 ±0.008 |
| 24k | 1.723 ±0.015 | 9.1% | 96.3% | 0.704 ±0.014 | 0.354 ±0.007 |
| **32k (released)** | 1.651 ±0.015 | 7.3% | 96.7% | 0.713 ±0.015 | 0.325 ±0.007 |
| 48k | 1.564 ±0.014 | 5.4% | 97.6% | 0.719 ±0.015 | 0.295 ±0.007 |
| 64k | 1.514 ±0.013 | 4.3% | 97.7% | 0.729 ±0.016 | 0.270 ±0.007 |

Each doubling buys less: 16k → 32k saves 10.0% of tokens, 32k → 64k saves 8.3%, and the embedding and output layers
grow in proportion. Morph precision rises steadily with size (0.695 → 0.729) because larger vocabularies make fewer,
better-placed cuts, while recall falls as more whole words become single tokens. 32k stays the release size because it was the size the small models in this project could afford
(the d12 model's embedding + unembedding at 64k would be 2× larger). A larger model should take 48k or 64k. At 64k
kesme beats the Turkish-only tokenizer outright (1.514 vs 1.553).

## What the regex change is worth

Two 32k tokenizers were trained on identical data and differ **only** in the pre-tokenizer regex (`bench/ablation/`):

| | tokens/word | `'ek` intact | morph cut precision |
|---|---:|---:|---:|
| nanochat / GPT-4 regex | 1.635 ±0.015 | 82.6% ±1.6% | 0.703 ±0.016 |
| kesme regex | 1.633 ±0.015 | **96.8%** ±0.4% | 0.703 ±0.016 |

The intervals do not overlap for suffix integrity, and they overlap entirely for efficiency: the regex buys correct
suffixes for free.

Why "only" 83% → 97%? The English rule fires on suffixes that start with *s, d, m* or *t* after a **straight**
apostrophe. In raw Turkish web text 58% of these apostrophes are curly (`’`), which the rule ignores. Among
straight-apostrophe suffixes it breaks **34%**. Any pipeline that normalizes `’` to `'` (as `kesme.normalize` and
most cleaning scripts do) therefore makes the GPT-4 regex roughly twice as harmful.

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

## Swapping it into a pretrained model

The kesme vocabulary was transplanted into Qwen3-0.6B-Base (embeddings initialised from Qwen's own sub-tokens), and both models were then trained on the same 160 MB of Turkish:

| | Qwen tokenizer | kesme |
|---|---|---|
| params | 596M | 474M |
| tokens per byte | 0.307 | 0.195 |
| time for the same text | 8.8 h | 5.0 h |
| val bits/byte | 1.046 | 1.066 |
| Belebele tr | 36.0 | 33.2 |

The transplanted model gets within 2% of the original on bits per byte while training 1.77× faster. Details: [experiments/transplant/RESULTS.md](experiments/transplant/RESULTS.md).

## How it is built

```
src/kesme/
  patterns.py    pre-tokenization regexes (GPT-2, GPT-4, nanochat, kesme) + split()
  bpe.py         reference byte-level BPE trainer (heap + incremental pair counts), .tiktoken I/O
  convert.py     tiktoken ranks -> Hugging Face tokenizer.json (merge reconstruction, id-for-id equal)
  tokenizer.py   one interface over tiktoken / HF / local tokenizers: token count + char boundaries
  metrics.py     efficiency, apostrophe-suffix integrity, morpheme-boundary precision/recall
  normalize.py   Turkish case mapping (I/ı, İ/i) and safe normalization
  morph.py       rule-based Turkish inflection generator with known morpheme boundaries
  data/morph_paradigm_tr.tsv  4,222 generated + corpus-attested forms (CC0)
  data/morph_gold_tr.tsv      145 hand-segmented words (CC0)
  stats.py       paired percentile bootstrap (the same resamples for every tokenizer)
  tokenizers/kesme-tr-32k/  tokenizer.json + kesme.tiktoken + kesme.json (pattern, special tokens, training mix)
bench/           run.py (tables), plot.py (chart), make_paradigm_gold.py, fetch_corpus.py, ablation/, sweep/, results
demo/            in-browser comparison page; bpe.js is a dependency-free BPE encoder (tested id-equal to tiktoken)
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
The exact mix is in `src/kesme/tokenizers/kesme-tr-32k/kesme.json`. The 32 `<|rezerv_N|>` special tokens are reserved for
later fine-tuning (tool calls, roles) so the embedding matrix never needs resizing.

Every source permits commercial use. An earlier version used English from Nemotron-ClimbMix (CC BY-NC 4.0). It was
retrained with FineWeb on the same recipe before release, and the benchmark numbers barely moved
(tokens/word 1.652 → 1.651, suffix integrity 97.0% → 96.7%).

Code and tokenizer files: MIT (attribution for the training data as listed above). Gold morphology lists: CC0.

## Roadmap

Next steps, including the GPU experiments that would settle the regex question, are in [ROADMAP.md](ROADMAP.md).
