"""Tokenizer quality metrics for Turkish.

Efficiency (``efficiency``)
    tokens per word ("fertility"), bytes per token, share of words that stay a single
    token and share split into 3+ tokens. Lower fertility = longer effective context and
    cheaper inference for the same text.

Apostrophe suffixes (``apostrophe``)
    Turkish marks the boundary between a proper noun and its suffixes with an apostrophe
    (``Ankara'da``). That boundary is given by the writer, so it is a free, exact gold
    label in any corpus. ``boundary`` = share of occurrences where a token starts at the
    apostrophe; ``clean`` = additionally, the suffix part ``'da`` is not split again
    (one token, or ``'`` + one token).

Morpheme boundaries (``morphology``)
    precision / recall / F1 of word-internal token boundaries against a hand-segmented
    gold list (``data/morph_gold_tr.tsv``), plus exact-match rate. *Precision* is the
    number to read: when a tokenizer cuts inside a word, how often is the cut at a
    morpheme boundary? Recall (and so F1) is confounded with compression: a tokenizer
    that keeps ``evlerimizden`` as one token makes no cut at all and scores recall 0.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from importlib import resources

import regex

from .tokenizer import Segmenter

_WORD = regex.compile(r"\p{L}+")
_APOS = regex.compile(r"(?<=\p{L})['’](\p{L}+)")


@dataclass
class Efficiency:
    tokens: int
    words: int
    bytes: int
    tokens_per_word: float
    bytes_per_token: float
    single_token_words: float
    words_3plus_tokens: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def efficiency(seg: Segmenter, texts: Iterable[str]) -> Efficiency:
    n_tok = n_word = n_bytes = single = three = 0
    for text in texts:
        count, starts = seg.segment(text)
        n_tok += count
        n_bytes += len(text.encode("utf-8"))
        start_set = starts
        si = 0
        for m in _WORD.finditer(text):
            n_word += 1
            # boundaries strictly inside the word
            while si < len(start_set) and start_set[si] <= m.start():
                si += 1
            j = si
            while j < len(start_set) and start_set[j] < m.end():
                j += 1
            pieces = 1 + (j - si)
            single += pieces == 1
            three += pieces >= 3
    return Efficiency(
        tokens=n_tok,
        words=n_word,
        bytes=n_bytes,
        tokens_per_word=n_tok / max(1, n_word),
        bytes_per_token=n_bytes / max(1, n_tok),
        single_token_words=single / max(1, n_word),
        words_3plus_tokens=three / max(1, n_word),
    )


@dataclass
class Apostrophe:
    occurrences: int
    boundary: float
    clean: float


def apostrophe(seg: Segmenter, texts: Iterable[str]) -> Apostrophe:
    n = ok_boundary = ok_clean = 0
    for text in texts:
        if "'" not in text and "’" not in text:
            continue
        _, starts = seg.segment(text)
        start_set = set(starts)
        for m in _APOS.finditer(text):
            n += 1
            a = m.start()  # index of the apostrophe (the lookbehind letter is not part of the match)
            end = m.end()
            if a not in start_set:
                continue
            ok_boundary += 1
            inside = [p for p in range(a + 1, end) if p in start_set]
            ends_clean = end >= len(text) or end in start_set
            if ends_clean and (not inside or inside == [a + 1]):
                ok_clean += 1
    return Apostrophe(occurrences=n, boundary=ok_boundary / max(1, n), clean=ok_clean / max(1, n))


def load_gold() -> list[tuple[str, list[int]]]:
    """Gold segmentations as ``(word, internal boundary offsets)``."""
    out = []
    text = resources.files("kesme").joinpath("data/morph_gold_tr.tsv").read_text(encoding="utf-8")
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        word, seg = line.split("\t")
        parts = seg.split("+")
        if "".join(parts) != word:
            raise ValueError(f"gold segmentation {seg!r} does not spell {word!r}")
        cuts, pos = [], 0
        for p in parts[:-1]:
            pos += len(p)
            cuts.append(pos)
        out.append((word, cuts))
    return out


@dataclass
class Morphology:
    words: int
    precision: float
    recall: float
    f1: float
    exact: float


def morphology(seg: Segmenter, gold: list[tuple[str, list[int]]] | None = None) -> Morphology:
    """Each word is tokenized the way it appears mid-sentence: with a leading space."""
    gold = gold if gold is not None else load_gold()
    tp = fp = fn = exact = 0
    for word, cuts in gold:
        _, starts = seg.segment(" " + word)
        pred = {s - 1 for s in starts if 1 < s < len(word) + 1}
        g = set(cuts)
        tp += len(pred & g)
        fp += len(pred - g)
        fn += len(g - pred)
        exact += pred == g
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return Morphology(
        words=len(gold), precision=p, recall=r, f1=2 * p * r / max(1e-12, p + r), exact=exact / max(1, len(gold))
    )
