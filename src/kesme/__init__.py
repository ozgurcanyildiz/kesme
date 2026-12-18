"""kesme: Turkish-aware tokenizer toolkit and benchmark."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

__version__ = "0.3.0"
__all__ = ["__version__", "available", "load_tokenizer", "tokenizer_path"]


def _root() -> Path:
    return Path(str(resources.files("kesme").joinpath("tokenizers")))


def available() -> list[str]:
    """Names of the tokenizers bundled with the package."""
    return sorted(p.name for p in _root().iterdir() if (p / "kesme.json").exists())


def tokenizer_path(name: str = "kesme-tr-32k") -> Path:
    p = _root() / name
    if not (p / "kesme.json").exists():
        raise ValueError(f"unknown bundled tokenizer {name!r}; available: {available()}")
    return p


def load_tokenizer(name: str = "kesme-tr-32k", backend: str = "tiktoken") -> Any:
    """Load a bundled tokenizer.

    ``backend="tiktoken"`` returns a ``tiktoken.Encoding``; ``backend="hf"`` returns a
    ``tokenizers.Tokenizer`` (wrap it with ``transformers.PreTrainedTokenizerFast(tokenizer_object=...)``).
    Both produce identical ids.
    """
    path = tokenizer_path(name)
    if backend == "tiktoken":
        from .bpe import load_dir

        return load_dir(path)
    if backend == "hf":
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(path / "tokenizer.json"))
    raise ValueError("backend must be 'tiktoken' or 'hf'")
