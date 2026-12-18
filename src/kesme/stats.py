"""Percentile bootstrap over independent units (documents, gold words).

A metric is a ratio of column sums (tokens / words, clean / occurrences, ...). Resampling the units with
replacement and recomputing the ratio gives its sampling distribution without assuming normality. The
same resampled indices are reused for every tokenizer (``Resampler``), so intervals are paired and
differences between tokenizers can be read off directly.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence


class Resampler:
    def __init__(self, n_units: int, rounds: int = 1000, seed: int = 0) -> None:
        rng = random.Random(seed)
        self.n_units = n_units
        self.draws = [rng.choices(range(n_units), k=n_units) for _ in range(rounds)] if n_units else []

    def interval(
        self, units: Sequence[Sequence[int]], stat: Callable[[list[float]], float], alpha: float = 0.05
    ) -> tuple[float, float]:
        """``(low, high)`` percentile interval of ``stat(column sums)``."""
        if not units or not self.draws:
            return (float("nan"), float("nan"))
        if len(units) != self.n_units:
            raise ValueError(f"resampler built for {self.n_units} units, got {len(units)}")
        cols = list(zip(*units, strict=True))
        values = sorted(stat([float(sum(c[i] for i in idx)) for c in cols]) for idx in self.draws)
        lo = values[int(alpha / 2 * (len(values) - 1))]
        hi = values[int((1 - alpha / 2) * (len(values) - 1))]
        return lo, hi
