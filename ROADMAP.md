# Roadmap

What to build next, in order: each item makes the claims stronger or the tool easier to use. Items marked
*needs GPU* or *needs an account* wait for an explicit go-ahead.

## v0.2: make the numbers trustworthy and the tokenizer easy to get

- [x] **Bundle the tokenizer in the package.** `pip install kesme` alone is enough: `kesme.load_tokenizer()` returns
      the tiktoken or Hugging Face version, and the CLI accepts `kesme:kesme-tr-32k`. No clone needed.
- [x] **Confidence intervals.** Every benchmark number gets a 95% bootstrap interval (documents are resampled for
      corpus metrics, words for the gold list). This answers "is 1.65 vs 1.55 real?" and makes the morph column's
      instability visible instead of only described.
- [x] **Vocabulary-size sweep.** Same data and regex at 16k / 24k / 32k / 48k / 64k. This shows where returns
      diminish and gives an equal-vocabulary comparison with Turkish GPT-2 (50k).
- [x] **Encoding speed.** Throughput (MB/s, one thread) for every tokenizer, so efficiency is not bought with latency.
- [x] **CI upkeep.** Actions on Node 24 versions (pinned SHAs), Python 3.14 in the matrix.

## v0.3: a gold set that scales, and a demo

- [x] **Generated morphology gold set.** A rule-based inflection generator (`kesme.morph`) plus corpus attestation
      gives 4,222 forms with known boundaries, 29× the hand list. Morph intervals shrank 6–7×.
- [x] **In-browser demo** (`demo/`): kesme vs GPT-4o vs GPT-4 side by side, with a dependency-free JS BPE that is
      tested id-for-id against tiktoken. Needs GitHub Pages switched on to go live.
- [x] **Apostrophe analysis.** 58% of Turkish web apostrophes are curly and escape GPT-4's rule; among straight ones,
      34% of suffixes break.

## v0.4: from tokens to model quality

- [ ] *needs GPU* **Multi-seed regex ablation.** 3 seeds × 2 regexes × d6 (≈ 1 h on the laptop GPU) to settle
      whether the 0.2% bpb difference is real.
- [ ] *needs GPU* **Re-run the d6 tokenizer ablation with the released (FineWeb) tokenizers**, so every model number
      in the README comes from a published tokenizer.
- [ ] **Generation-level check.** Score suffix agreement in model samples (does `Ankara'` get a valid case suffix?)
      to test the "consistency" hypothesis directly.

## v0.5: reach

- [ ] *needs an account* **Hugging Face Hub release** of kesme-tr-32k with a model card, loadable via
      `AutoTokenizer.from_pretrained`.
- [ ] *needs an account* **PyPI release**, so `pip install kesme` works without a URL.
- [ ] **Derivational morphology** in the generator (-lık, -cı, -sız, -laş, causatives), with attestation as before.
- [ ] **Second-annotator check** of a random 300-form sample of the generated set, to report an error rate.
