"""Pre-tokenization regexes.

Every byte-level BPE tokenizer first splits text into chunks with a regex and only
merges bytes *inside* a chunk. The chunking therefore decides which token boundaries
are even possible.

The GPT-2 / GPT-4 patterns start with an English contraction rule,
``'(?i:[sdmt]|ll|ve|re)``, so ``it's`` becomes ``it`` + ``'s``. Turkish writes case
suffixes on proper nouns after an apostrophe (``Ankara'da``, ``İstanbul'dan``,
``Türkiye'mizde``). The English rule grabs the first suffix letter and leaves the
rest stranded:

    Ankara'da      -> Ankara | 'd | a
    Türkiye'mizde  -> Türkiye | 'm | izde

``TR`` replaces that rule with a single one, ``'\\p{L}+``: an apostrophe followed by
letters is one chunk. ``'da``, ``'dan`` and ``'nın`` then become shared tokens across
every proper noun, and English contractions still split the same way
(``don't`` -> ``don`` | ``'t``).
"""

from __future__ import annotations

import regex

GPT2 = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
"""GPT-2 (r50k) pattern."""

CL100K = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)
"""GPT-4 (cl100k_base) pattern."""

NANOCHAT = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)
"""nanochat's pattern: cl100k with 1-2 digit numbers (tuned for a 32k vocabulary)."""

TR = r"""'\p{L}+|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
"""Turkish-aware pattern: identical to NANOCHAT except the contraction rule."""

PATTERNS: dict[str, str] = {"gpt2": GPT2, "cl100k": CL100K, "nanochat": NANOCHAT, "tr": TR}


def get(name_or_regex: str) -> str:
    """Return a named pattern, or the argument itself if it is not a known name."""
    return PATTERNS.get(name_or_regex, name_or_regex)


def split(text: str, pattern: str = TR) -> list[str]:
    """Split ``text`` into pre-tokenization chunks. ``"".join(result) == text`` always holds."""
    return regex.findall(get(pattern), text)
