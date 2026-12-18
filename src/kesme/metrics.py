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

import time
from collections.abc import Iterable, Sequence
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


def efficiency_units(seg: Segmenter, texts: Iterable[str]) -> list[tuple[int, int, int, int, int]]:
    """Per document: (tokens, words, bytes, single-token words, words split into 3+ tokens)."""
    units = []
    for text in texts:
        count, starts = seg.segment(text)
        n_word = single = three = si = 0
        for m in _WORD.finditer(text):
            n_word += 1
            # boundaries strictly inside the word
            while si < len(starts) and starts[si] <= m.start():
                si += 1
            j = si
            while j < len(starts) and starts[j] < m.end():
                j += 1
            pieces = 1 + (j - si)
            single += pieces == 1
            three += pieces >= 3
        units.append((count, n_word, len(text.encode("utf-8")), single, three))
    return units


def efficiency_from(sums: Sequence[float]) -> Efficiency:
    n_tok, n_word, n_bytes, single, three = sums
    return Efficiency(
        tokens=int(n_tok),
        words=int(n_word),
        bytes=int(n_bytes),
        tokens_per_word=n_tok / max(1, n_word),
        bytes_per_token=n_bytes / max(1, n_tok),
        single_token_words=single / max(1, n_word),
        words_3plus_tokens=three / max(1, n_word),
    )


def efficiency(seg: Segmenter, texts: Iterable[str]) -> Efficiency:
    return efficiency_from(column_sums(efficiency_units(seg, texts)))


@dataclass
class Apostrophe:
    occurrences: int
    boundary: float
    clean: float


def apostrophe_units(seg: Segmenter, texts: Iterable[str]) -> list[tuple[int, int, int]]:
    """Per document that contains ``Name'suffix``: (occurrences, boundary ok, clean)."""
    units = []
    for text in texts:
        if "'" not in text and "\u2019" not in text:
            continue
        matches = list(_APOS.finditer(text))
        if not matches:
            continue
        _, starts = seg.segment(text)
        start_set = set(starts)
        ok_boundary = ok_clean = 0
        for m in matches:
            a = m.start()  # index of the apostrophe (the lookbehind letter is not part of the match)
            end = m.end()
            if a not in start_set:
                continue
            ok_boundary += 1
            inside = [p for p in range(a + 1, end) if p in start_set]
            ends_clean = end >= len(text) or end in start_set
            if ends_clean and (not inside or inside == [a + 1]):
                ok_clean += 1
        units.append((len(matches), ok_boundary, ok_clean))
    return units


def apostrophe_from(sums: Sequence[float]) -> Apostrophe:
    n, ok_boundary, ok_clean = sums
    return Apostrophe(occurrences=int(n), boundary=ok_boundary / max(1, n), clean=ok_clean / max(1, n))


def apostrophe(seg: Segmenter, texts: Iterable[str]) -> Apostrophe:
    return apostrophe_from(column_sums(apostrophe_units(seg, texts), 3))


GOLD_FILES = {"hand": "morph_gold_tr.tsv", "paradigm": "morph_paradigm_tr.tsv"}


def load_gold(name: str = "paradigm") -> list[tuple[str, list[int]]]:
    """Gold segmentations as ``(word, internal boundary offsets)``.

    ``hand``: 145 hand-segmented words. ``paradigm``: words from the rule-based generator in
    ``kesme.morph`` that are attested in Turkish web text (``bench/make_paradigm_gold.py``).
    """
    out = []
    text = resources.files("kesme").joinpath("data", GOLD_FILES[name]).read_text(encoding="utf-8")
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


def morphology_units(
    seg: Segmenter, gold: list[tuple[str, list[int]]] | None = None
) -> list[tuple[int, int, int, int]]:
    """Per gold word: (true positive cuts, false positive cuts, missed cuts, exact match).

    Each word is tokenized the way it appears mid-sentence: with a leading space.
    """
    gold = gold if gold is not None else load_gold()
    units = []
    for word, cuts in gold:
        _, starts = seg.segment(" " + word)
        pred = {s - 1 for s in starts if 1 < s < len(word) + 1}
        g = set(cuts)
        units.append((len(pred & g), len(pred - g), len(g - pred), int(pred == g)))
    return units


def morphology_from(sums: Sequence[float], words: int) -> Morphology:
    tp, fp, fn, exact = sums
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return Morphology(words=words, precision=p, recall=r, f1=2 * p * r / max(1e-12, p + r), exact=exact / max(1, words))


def morphology(seg: Segmenter, gold: list[tuple[str, list[int]]] | None = None) -> Morphology:
    units = morphology_units(seg, gold)
    return morphology_from(column_sums(units, 4), len(units))


def column_sums(units: Sequence[Sequence[int]], width: int = 5) -> list[float]:
    return [float(sum(u[i] for u in units)) for i in range(width)] if units else [0.0] * width


def throughput(seg: Segmenter, texts: Sequence[str], repeats: int = 3) -> float:
    """Encoding speed in MB of UTF-8 per second, one call per document (best of ``repeats``).

    Both tiktoken's ``encode_ordinary`` and Hugging Face's single ``encode`` run on one thread, so this
    is per-core speed; batch APIs scale it with cores.
    """
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    for t in texts[:20]:  # warm up caches / lazy init
        seg.encode(t)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        for t in texts:
            seg.encode(t)
        best = min(best, time.perf_counter() - t0)
    return n_bytes / 1e6 / max(best, 1e-9)
