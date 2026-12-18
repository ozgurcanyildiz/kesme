"""Read documents from .txt (one per line), .jsonl (``text`` field) or .parquet (``text`` column)."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from pathlib import Path


def iter_docs(path: str | Path, field: str = "text") -> Iterator[str]:
    p = Path(path)
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq

        f = pq.ParquetFile(p)
        for rg in range(f.num_row_groups):
            yield from f.read_row_group(rg, columns=[field]).column(field).to_pylist()
    elif p.suffix == ".jsonl":
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)[field]
    else:
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line:
                    yield line


def sample(paths: list[str], limit: int | None = None, seed: int = 1, field: str = "text") -> list[str]:
    """All documents from ``paths``; with ``limit``, a seeded random sample of that size."""
    docs = [d for p in paths for d in iter_docs(p, field)]
    if limit is not None and limit < len(docs):
        docs = random.Random(seed).sample(docs, limit)
    return docs
