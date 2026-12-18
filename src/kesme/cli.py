"""``kesme`` command line."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

from . import __version__, bpe, convert, corpus, metrics, patterns
from .stats import Resampler
from .tokenizer import load


def _cmd_split(a: argparse.Namespace) -> int:
    print(" | ".join(repr(c)[1:-1] for c in patterns.split(a.text, a.pattern)))
    return 0


def _cmd_tokens(a: argparse.Namespace) -> int:
    for spec in a.tokenizer:
        seg = load(spec)
        n, starts = seg.segment(a.text)
        cuts = [*starts, len(a.text)]
        pieces = [a.text[s:e] for s, e in itertools.pairwise(cuts)]
        print(f"{seg.name} ({n} tokens): " + " | ".join(repr(p)[1:-1] for p in pieces))
    return 0


def evaluate(specs: list[str], docs: list[str], rounds: int = 1000, seed: int = 0) -> list[dict[str, object]]:
    """Score tokenizers; every metric gets a paired 95% bootstrap interval (``<name>_ci``)."""
    gold = metrics.load_gold("paradigm")
    hand = metrics.load_gold("hand")
    apo_docs = sum(1 for d in docs if metrics._APOS.search(d))
    rs_docs, rs_apo, rs_gold = (Resampler(n, rounds, seed) for n in (len(docs), apo_docs, len(gold)))
    rows: list[dict[str, object]] = []
    for spec in specs:
        try:
            seg = load(spec)
        except Exception as e:  # network / gated repos: report, keep going
            print(f"skip {spec}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        t0 = time.perf_counter()
        eu = metrics.efficiency_units(seg, docs)
        au = metrics.apostrophe_units(seg, docs)
        mu = metrics.morphology_units(seg, gold)
        eff = metrics.efficiency_from(metrics.column_sums(eu))
        apo = metrics.apostrophe_from(metrics.column_sums(au, 3))
        mor = metrics.morphology_from(metrics.column_sums(mu, 4), len(mu))
        mor_hand = metrics.morphology(seg, hand)
        row: dict[str, object] = {
            "tokenizer": seg.name,
            "vocab": seg.vocab_size,
            "tokens_per_word": eff.tokens_per_word,
            "bytes_per_token": eff.bytes_per_token,
            "single_token_words": eff.single_token_words,
            "words_3plus": eff.words_3plus_tokens,
            "apostrophe_boundary": apo.boundary,
            "apostrophe_clean": apo.clean,
            "apostrophe_n": apo.occurrences,
            "morph_precision": mor.precision,
            "morph_recall": mor.recall,
            "morph_f1": mor.f1,
            "morph_exact": mor.exact,
            "morph_hand_precision": mor_hand.precision,
            "morph_hand_recall": mor_hand.recall,
            "mb_per_s": metrics.throughput(seg, docs),
        }
        if rounds:
            row["tokens_per_word_ci"] = rs_docs.interval(eu, lambda c: metrics.efficiency_from(c).tokens_per_word)
            row["words_3plus_ci"] = rs_docs.interval(eu, lambda c: metrics.efficiency_from(c).words_3plus_tokens)
            row["apostrophe_clean_ci"] = rs_apo.interval(au, lambda c: metrics.apostrophe_from(c).clean)
            row["morph_precision_ci"] = rs_gold.interval(mu, lambda c: metrics.morphology_from(c, len(gold)).precision)
            row["morph_recall_ci"] = rs_gold.interval(mu, lambda c: metrics.morphology_from(c, len(gold)).recall)
        row["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
    return rows


def _pm(r: dict[str, object], key: str, fmt: str) -> str:
    """``value ±half-width`` of the bootstrap interval, or just the value."""
    v = float(r[key])  # type: ignore[arg-type]
    ci = r.get(key + "_ci")
    if not ci:
        return format(v, fmt)
    lo, hi = (float(x) for x in ci)  # type: ignore[attr-defined]
    return f"{format(v, fmt)} ±{format((hi - lo) / 2, fmt)}"


def markdown(rows: list[dict[str, object]]) -> str:
    head = (
        "| tokenizer | vocab | tokens/word ↓ | bytes/token ↑ | 3+ tokens ↓ "
        "| `'ek` intact ↑ | morph cut precision ↑ | morph recall | MB/s ↑ |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [head, sep]
    for r in rows:
        lines.append(
            f"| {r['tokenizer']} | {r['vocab']:,} | {_pm(r, 'tokens_per_word', '.3f')} | {r['bytes_per_token']:.2f} "
            f"| {_pm(r, 'words_3plus', '.1%')} | {_pm(r, 'apostrophe_clean', '.1%')} "
            f"| {_pm(r, 'morph_precision', '.3f')} | {_pm(r, 'morph_recall', '.3f')} | {r['mb_per_s']:.1f} |"
        )
    lines.append("")
    lines.append(
        "± = half-width of a paired 95% bootstrap interval (1,000 resamples of documents / gold words). "
        "Morph columns use the 4,222-word paradigm gold set."
    )
    return "\n".join(lines)


def _cmd_eval(a: argparse.Namespace) -> int:
    docs = corpus.sample(a.corpus, a.limit, a.seed)
    rows = evaluate(a.tokenizer, docs, a.bootstrap)
    print(json.dumps(rows, ensure_ascii=False, indent=1) if a.format == "json" else markdown(rows))
    return 0 if rows else 1


def write_tokenizer(
    out: Path, ranks: bpe.Ranks, pattern: str, meta: dict[str, object], special_tokens: dict[str, int] | None = None
) -> None:
    """Write ``tokenizer.json`` (Hugging Face), ``kesme.tiktoken`` (ranks) and ``kesme.json`` (pattern, specials)."""
    out.mkdir(parents=True, exist_ok=True)
    convert.to_hf(ranks, pattern, special_tokens).save(str(out / "tokenizer.json"))
    bpe.save_tiktoken(ranks, out / "kesme.tiktoken")
    info = {
        **meta,
        "pattern": patterns.get(pattern),
        "mergeable_tokens": len(ranks),
        "special_tokens": special_tokens or {},
    }
    (out / "kesme.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


_write = write_tokenizer


def _cmd_train(a: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    docs = corpus.sample(a.corpus, a.limit, a.seed)
    ranks = bpe.train(docs, a.vocab, a.pattern) if a.backend == "ref" else _train_hf(docs, a.vocab, a.pattern)
    _write(
        Path(a.out),
        ranks,
        a.pattern,
        {
            "backend": a.backend,
            "documents": len(docs),
            "seconds": round(time.perf_counter() - t0, 1),
            "kesme": __version__,
        },
    )
    print(f"wrote {a.out} ({len(ranks)} tokens, {time.perf_counter() - t0:.1f}s)")
    return 0


def _train_hf(docs: list[str], vocab: int, pattern: str) -> bpe.Ranks:
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(patterns.get(pattern)), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    alphabet = [convert.bytes_to_unicode()[b] for b in range(256)]
    trainer = trainers.BpeTrainer(vocab_size=vocab, initial_alphabet=alphabet, min_frequency=2, show_progress=False)
    tok.train_from_iterator(docs, trainer)
    inv = {v: k for k, v in convert.bytes_to_unicode().items()}
    vocab_map = tok.get_vocab()
    # HF assigns ids in merge order after the alphabet: id order is a valid tiktoken rank order.
    return {bytes(inv[c] for c in t): i for t, i in sorted(vocab_map.items(), key=lambda x: x[1])}


def _cmd_convert(a: argparse.Namespace) -> int:
    ranks = bpe.load_tiktoken(a.input)
    _write(Path(a.out), ranks, a.pattern, {"converted_from": Path(a.input).name, "kesme": __version__})
    print(f"wrote {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kesme", description="Turkish-aware tokenizer toolkit and benchmark.")
    p.add_argument("--version", action="version", version=f"kesme {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("split", help="show pre-tokenization chunks")
    s.add_argument("text")
    s.add_argument("--pattern", default="tr", help=f"one of {sorted(patterns.PATTERNS)} or a regex")
    s.set_defaults(fn=_cmd_split)

    s = sub.add_parser("tokens", help="show how tokenizers segment a text")
    s.add_argument("text")
    s.add_argument("-t", "--tokenizer", action="append", required=True)
    s.set_defaults(fn=_cmd_tokens)

    s = sub.add_parser("eval", help="benchmark tokenizers on a Turkish corpus")
    s.add_argument(
        "-t",
        "--tokenizer",
        action="append",
        required=True,
        help="tiktoken:<name>, hf:<repo> or path to tokenizer.json (repeatable)",
    )
    s.add_argument("-c", "--corpus", action="append", required=True, help=".txt / .jsonl / .parquet (repeatable)")
    s.add_argument("--limit", type=int, default=2000)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--format", choices=["md", "json"], default="md")
    s.add_argument("--bootstrap", type=int, default=1000, help="resampling rounds for 95%% intervals (0 = off)")
    s.set_defaults(fn=_cmd_eval)

    s = sub.add_parser("train", help="train a byte-level BPE tokenizer")
    s.add_argument("corpus", nargs="+")
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--vocab", type=int, default=32768)
    s.add_argument("--pattern", default="tr")
    s.add_argument("--backend", choices=["hf", "ref"], default="hf", help="hf = fast Rust trainer, ref = pure Python")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(fn=_cmd_train)

    s = sub.add_parser("convert", help="convert a .tiktoken rank file into tokenizer.json")
    s.add_argument("input")
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--pattern", default="tr")
    s.set_defaults(fn=_cmd_convert)

    a = p.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
