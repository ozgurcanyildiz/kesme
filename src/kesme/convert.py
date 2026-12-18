"""Convert a tiktoken-style tokenizer (ranks + regex) to a Hugging Face ``tokenizer.json``.

tiktoken stores only ranks; Hugging Face BPE needs an explicit merge list. For every
multi-byte token we emit each split ``(left, right)`` whose halves are both lower-ranked
tokens, with priority = the rank of the merged token. tiktoken merges the adjacent pair
whose concatenation has the lowest rank, so applying merges in that priority order gives
the same segmentation. ``ignore_merges=True`` mirrors tiktoken's shortcut of returning a
whole chunk as one token when it is in the vocabulary. ``tests/test_convert.py`` checks
id-for-id equality.
"""

from __future__ import annotations

from functools import lru_cache

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

from . import patterns
from .bpe import Ranks


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable unicode mapping used by ByteLevel BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs), strict=True))


def _u(tok: bytes) -> str:
    m = bytes_to_unicode()
    return "".join(m[b] for b in tok)


def merges_from_ranks(ranks: Ranks) -> list[tuple[bytes, bytes]]:
    out: list[tuple[int, int, int, bytes, bytes]] = []
    for tok, rank in ranks.items():
        if len(tok) < 2:
            continue
        for i in range(1, len(tok)):
            a, b = tok[:i], tok[i:]
            ra, rb = ranks.get(a), ranks.get(b)
            if ra is not None and rb is not None and ra < rank and rb < rank:
                out.append((rank, ra, rb, a, b))
    out.sort()
    return [(a, b) for _, _, _, a, b in out]


def to_hf(ranks: Ranks, pattern: str = patterns.TR, special_tokens: dict[str, int] | None = None) -> Tokenizer:
    vocab = {_u(tok): rank for tok, rank in ranks.items()}
    merges = [(_u(a), _u(b)) for a, b in merges_from_ranks(ranks)]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, fuse_unk=False, byte_fallback=False, ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(patterns.get(pattern)), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    for name, idx in sorted((special_tokens or {}).items(), key=lambda x: x[1]):
        if idx != tok.get_vocab_size():
            raise ValueError(
                f"special token {name!r} has id {idx}, expected {tok.get_vocab_size()} (must be contiguous)"
            )
        tok.add_special_tokens([AddedToken(name, special=True, normalized=False)])
    return tok
