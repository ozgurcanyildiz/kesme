"""Build src/kesme/data/morph_paradigm_tr.tsv: generated forms that are attested in real Turkish text.

    python bench/make_paradigm_gold.py <fineweb-2 tur_Latn TRAIN parquet>... [--min-count 5]

Use training-split text, never the evaluation split. A form is kept when it appears at least
``--min-count`` times (case-folded with Turkish rules). Attestation guards against forms that the
rules over-generate; ambiguous forms (two possible segmentations) are already excluded by the generator.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import regex

from kesme import corpus, morph
from kesme.normalize import tr_lower

OUT = Path(__file__).resolve().parent.parent / "src/kesme/data/morph_paradigm_tr.tsv"
WORD = regex.compile(r"\p{L}+")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("corpus", nargs="+")
    p.add_argument("--min-count", type=int, default=5)
    p.add_argument("--max-docs", type=int, default=None)
    a = p.parse_args()

    gen = dict(morph.generate())
    counts: Counter[str] = Counter()
    n_docs = 0
    for path in a.corpus:
        for doc in corpus.iter_docs(path):
            counts.update(w for w in WORD.findall(tr_lower(doc)) if w in gen)
            n_docs += 1
            if a.max_docs and n_docs >= a.max_docs:
                break
    kept = sorted(w for w in gen if counts[w] >= a.min_count)
    lines = [
        "# Turkish forms from kesme.morph (rule-based, boundaries known by construction),",
        f"# kept if attested >= {a.min_count} times in {n_docs:,} FineWeb-2 tur_Latn train documents.",
        f"# {len(gen):,} unambiguous generated forms ({len(morph.ambiguous()):,} ambiguous ones excluded), "
        f"{len(kept):,} attested. Regenerate: bench/make_paradigm_gold.py. License: CC0.",
    ]
    lines += [f"{w}\t{'+'.join(gen[w])}" for w in kept]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    nouns = {s.form for s in morph.NOUNS}
    n_noun = sum(1 for w in kept if gen[w][0] in nouns or any(s.before_vowel == gen[w][0] for s in morph.NOUNS))
    print(
        f"{n_docs} docs, {len(gen)} generated, {len(kept)} attested ({n_noun} noun / {len(kept) - n_noun} verb forms)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
