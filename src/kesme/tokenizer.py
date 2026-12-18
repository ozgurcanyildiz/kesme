"""Uniform access to tokenizers from different libraries.

Every metric only needs two things from a tokenizer: how many tokens a text becomes and
where the token boundaries fall, as character offsets. ``load`` accepts:

* ``kesme:<name>``                a tokenizer bundled with this package (tiktoken backend), e.g. ``kesme:kesme-tr-32k``
* ``tiktoken:<name>``             e.g. ``tiktoken:cl100k_base``
* ``hf:<repo>``                   a Hugging Face Hub repo with a ``tokenizer.json``
* a path to ``tokenizer.json`` or to a directory containing one (or a kesme ``kesme.tiktoken`` + ``kesme.json``)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class Segmenter(Protocol):
    name: str

    @property
    def vocab_size(self) -> int: ...

    def segment(self, text: str) -> tuple[int, list[int]]:
        """Return ``(n_tokens, sorted character offsets where a token starts)``."""
        ...

    def encode(self, text: str) -> list[int]:
        """Token ids only (the fast path, used for speed measurements)."""
        ...


@dataclass
class TiktokenSegmenter:
    name: str
    enc: Any

    @property
    def vocab_size(self) -> int:
        return int(self.enc.n_vocab)

    def encode(self, text: str) -> list[int]:
        return list(self.enc.encode_ordinary(text))

    def segment(self, text: str) -> tuple[int, list[int]]:
        ids = self.enc.encode_ordinary(text)
        # byte offset -> char offset, only defined at character starts
        char_at: dict[int, int] = {}
        pos = 0
        for i, ch in enumerate(text):
            char_at[pos] = i
            pos += len(ch.encode("utf-8"))
        char_at[pos] = len(text)
        starts: list[int] = []
        pos = 0
        for t in ids:
            ci = char_at.get(pos)
            if ci is not None and (not starts or starts[-1] != ci):
                starts.append(ci)
            pos += len(self.enc.decode_single_token_bytes(t))
        return len(ids), starts


@dataclass
class HFSegmenter:
    name: str
    tok: Any

    @property
    def vocab_size(self) -> int:
        return int(self.tok.get_vocab_size(with_added_tokens=False))

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def segment(self, text: str) -> tuple[int, list[int]]:
        enc = self.tok.encode(text, add_special_tokens=False)
        starts: list[int] = []
        prev_end = 0
        for s, e in enc.offsets:
            # A token that starts inside a character (byte-level split of a multi-byte char) overlaps the
            # previous token's span; like the tiktoken path, it does not open a new character boundary.
            if e > s and s >= prev_end and (not starts or s > starts[-1]):
                starts.append(s)
            prev_end = max(prev_end, e)
        return len(enc.ids), starts


def load(spec: str, name: str | None = None) -> Segmenter:
    if spec.startswith("tiktoken:"):
        import tiktoken

        enc_name = spec.split(":", 1)[1]
        return TiktokenSegmenter(name or enc_name, tiktoken.get_encoding(enc_name))

    if spec.startswith("kesme:"):  # bundled; tiktoken backend (same ids as tokenizer.json, faster)
        from . import load_tokenizer

        bundled = spec.split(":", 1)[1]
        return TiktokenSegmenter(name or bundled, load_tokenizer(bundled))

    from tokenizers import Tokenizer

    if spec.startswith("hf:"):
        repo = spec.split(":", 1)[1]
        return HFSegmenter(name or repo, Tokenizer.from_pretrained(repo))
    p = Path(spec)
    if p.is_dir() and not (p / "tokenizer.json").exists() and (p / "kesme.tiktoken").exists():
        from .bpe import load_dir

        return TiktokenSegmenter(name or p.name, load_dir(p))
    if p.is_dir():
        p = p / "tokenizer.json"
    if not p.exists():
        raise FileNotFoundError(spec)
    return HFSegmenter(name or p.parent.name, Tokenizer.from_file(str(p)))
