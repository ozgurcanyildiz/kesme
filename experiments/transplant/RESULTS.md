# Can kesme replace a pretrained model's tokenizer?

Qwen3-0.6B-Base, two arms, same data (160 MB of unseen FineWeb-2 Turkish), same budget, one Kaggle T4 each.

- **qwen**: original 151k tokenizer, continued pretraining (lr 5e-5).
- **kesme**: vocabulary swapped for kesme's 32k. Each new embedding is the mean of the Qwen sub-token embeddings (FVT). Embeddings were trained alone for the first 10% of steps, then the whole model.

| | qwen (control) | kesme transplant |
|---|---|---|
| parameters | 596M | **474M** (-20%) |
| tokens per byte | 0.307 | **0.195** (-36%) |
| train time for 160 MB | 8.8 h | **5.0 h** (1.77× faster) |
| val bits/byte, start → end | 1.276 → **1.046** | 2.162 → 1.066 |
| Belebele tr (900 q, chance 25%) | 37.0 → **36.0** | 27.3 → 33.2 |
| XCOPA tr (500 q, chance 50%) | 51.6 → **55.0** | 50.4 → 53.4 |

Bits per byte is comparable across tokenizers. Both evals are log-likelihood scored and normalised per byte.

**Reading.**
- **Recovery after the transplant.** The transplant starts badly (2.16 bpb), but 160 MB is enough to come within 2% of the control (1.066 vs 1.046).
- **Speed.** The transplanted model reads Turkish with 36% fewer tokens, so it saw the same text 1.77× faster. Every later forward pass gets the same saving.
- **Gap on the evals.** Belebele is 2.8 points behind (≈1.7 SE), and XCOPA is within noise; both arms are close to chance on XCOPA at this size.
- **Bits/byte curve.** The kesme curve was still falling at the end (1.070 → 1.066 over the last 16 MB), while the control's had nearly flattened.
- **Open question.** It is untested whether more data closes the gap or the control keeps its lead.

The logs (`results/*.jsonl`, events `eval` and `curve`) are the raw output of `kaggle_run.py`.
