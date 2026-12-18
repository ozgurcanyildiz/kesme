"""Reference byte-level BPE trainer (pure Python) and tiktoken-format I/O.

This trainer exists to make the algorithm readable and testable; for corpora above a
few hundred MB use ``kesme train --backend hf`` (Hugging Face ``tokenizers``, Rust).

The result is a ``mergeable_ranks`` table (token bytes -> rank) in tiktoken's format:
ranks 0-255 are the single bytes, every later rank is one learned merge. Encoding with
tiktoken then reproduces exactly the merges learned here, because tiktoken always
merges the adjacent pair whose concatenation has the lowest rank.
"""

from __future__ import annotations

import base64
import heapq
import itertools
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import regex

from . import patterns

Ranks = dict[bytes, int]


def train(texts: Iterable[str], vocab_size: int, pattern: str = patterns.TR) -> Ranks:
    """Learn ``vocab_size - 256`` merges from ``texts``.

    Ties between equally frequent pairs are broken by the smaller (left id, right id),
    so the result depends only on the chunk counts, not on document order.
    """
    if vocab_size < 256:
        raise ValueError("vocab_size must be >= 256 (the byte alphabet)")
    pat = regex.compile(patterns.get(pattern))
    chunk_counts: Counter[bytes] = Counter()
    for text in texts:
        chunk_counts.update(m.encode("utf-8") for m in pat.findall(text))

    words: list[list[int]] = [list(c) for c in chunk_counts]
    freqs: list[int] = list(chunk_counts.values())
    vocab: list[bytes] = [bytes([i]) for i in range(256)]

    pair_count: defaultdict[tuple[int, int], int] = defaultdict(int)
    where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, w in enumerate(words):
        for p in itertools.pairwise(w):
            pair_count[p] += freqs[wi]
            where[p].add(wi)

    heap: list[tuple[int, int, int]] = [(-c, a, b) for (a, b), c in pair_count.items()]
    heapq.heapify(heap)

    while len(vocab) < vocab_size and heap:
        neg, a, b = heapq.heappop(heap)
        if pair_count.get((a, b), 0) != -neg or neg == 0:
            continue  # stale heap entry
        new_id = len(vocab)
        vocab.append(vocab[a] + vocab[b])
        changed: set[tuple[int, int]] = set()
        for wi in where.pop((a, b)):
            w, f = words[wi], freqs[wi]
            if len(w) < 2:
                continue
            for p in itertools.pairwise(w):
                pair_count[p] -= f
                changed.add(p)
            merged: list[int] = []
            i = 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(w[i])
                    i += 1
            words[wi] = merged
            for p in itertools.pairwise(merged):
                pair_count[p] += f
                where[p].add(wi)
                changed.add(p)
        pair_count.pop((a, b), None)
        for p in changed:
            c = pair_count.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p[0], p[1]))
            else:
                pair_count.pop(p, None)

    return {tok: rank for rank, tok in enumerate(vocab)}


def encoding(
    ranks: Ranks, pattern: str = patterns.TR, special_tokens: dict[str, int] | None = None, name: str = "kesme"
):
    """Wrap ``ranks`` in a ``tiktoken.Encoding``."""
    import tiktoken

    return tiktoken.Encoding(
        name=name, pat_str=patterns.get(pattern), mergeable_ranks=ranks, special_tokens=special_tokens or {}
    )


def save_tiktoken(ranks: Ranks, path: str | Path) -> None:
    """Write ranks in tiktoken's ``.tiktoken`` text format (``base64(token) rank`` per line)."""
    lines = [f"{base64.b64encode(tok).decode()} {rank}" for tok, rank in sorted(ranks.items(), key=lambda x: x[1])]
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")


def load_tiktoken(path: str | Path) -> Ranks:
    ranks: Ranks = {}
    for line in Path(path).read_text(encoding="ascii").splitlines():
        if line:
            tok, rank = line.split()
            ranks[base64.b64decode(tok)] = int(rank)
    return ranks


def load_dir(path: str | Path):
    """Load a kesme tokenizer directory (``kesme.tiktoken`` + ``kesme.json``) as a ``tiktoken.Encoding``."""
    import json

    d = Path(path)
    info = json.loads((d / "kesme.json").read_text(encoding="utf-8"))
    return encoding(load_tiktoken(d / "kesme.tiktoken"), info["pattern"], info.get("special_tokens") or {}, name=d.name)
