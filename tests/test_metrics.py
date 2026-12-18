from dataclasses import dataclass

import pytest

from kesme import metrics
from kesme.bpe import encoding, train
from kesme.tokenizer import HFSegmenter, TiktokenSegmenter


@dataclass
class FixedSegmenter:
    """Segments by a fixed list of pieces per text (for exact metric checks)."""

    pieces: dict[str, list[str]]
    name: str = "fixed"
    vocab_size: int = 0

    def encode(self, text):
        return list(range(self.segment(text)[0]))

    def segment(self, text):
        starts, pos = [], 0
        for p in self.pieces[text]:
            starts.append(pos)
            pos += len(p)
        assert pos == len(text)
        return len(starts), starts


def test_apostrophe_boundary_and_clean():
    text = "Ankara'da İstanbul'dan"
    good = FixedSegmenter({text: ["Ankara", "'da", " İstanbul", "'", "dan"]})
    split = FixedSegmenter({text: ["Ankara", "'d", "a", " İstanbul", "'dan"]})
    glued = FixedSegmenter({text: ["Ankara'", "da", " İstanbul", "'dan"]})
    assert metrics.apostrophe(good, [text]) == metrics.Apostrophe(2, 1.0, 1.0)
    assert metrics.apostrophe(split, [text]) == metrics.Apostrophe(2, 1.0, 0.5)
    assert metrics.apostrophe(glued, [text]) == metrics.Apostrophe(2, 0.5, 0.5)


def test_efficiency_counts():
    text = "evlerimizden geldik"
    seg = FixedSegmenter({text: ["ev", "ler", "imizden", " geldik"]})
    e = metrics.efficiency(seg, [text])
    assert (e.tokens, e.words) == (4, 2)
    assert e.tokens_per_word == 2.0
    assert e.single_token_words == 0.5 and e.words_3plus_tokens == 0.5


def test_morphology_perfect_and_none():
    gold = [("evlerimizden", [2, 5, 9]), ("geldi", [3])]
    perfect = FixedSegmenter({" evlerimizden": [" ev", "ler", "imiz", "den"], " geldi": [" gel", "di"]})
    whole = FixedSegmenter({" evlerimizden": [" evlerimizden"], " geldi": [" geldi"]})
    m = metrics.morphology(perfect, gold)
    assert (m.precision, m.recall, m.f1, m.exact) == (1.0, 1.0, 1.0, 1.0)
    m = metrics.morphology(whole, gold)
    assert (m.recall, m.exact) == (0.0, 0.0)


@pytest.mark.parametrize(("name", "minimum"), [("hand", 140), ("paradigm", 1000)])
def test_gold_file_is_valid(name, minimum):
    gold = metrics.load_gold(name)
    assert len(gold) >= minimum
    assert len({w for w, _ in gold}) == len(gold)
    if name == "hand":
        assert all(cuts for _, cuts in gold)
    else:  # uninflected stems are kept on purpose: cutting them is a false positive
        assert sum(1 for _, cuts in gold if cuts) > 0.9 * len(gold)


@pytest.fixture(scope="module")
def tiny():
    texts = ["Ankara'da yaşıyorum, Ankara'dan geliyorum. ğüşiöç 🎮"] * 20
    ranks = train(texts, 320)
    return texts, ranks


def test_tiktoken_and_hf_segmenters_agree(tiny):
    from kesme.convert import to_hf

    texts, ranks = tiny
    a = TiktokenSegmenter("t", encoding(ranks))
    b = HFSegmenter("h", to_hf(ranks))
    for t in [*texts, "çok ğüzel ş 🎮x"]:
        assert a.segment(t) == b.segment(t)


def test_bootstrap_interval_contains_estimate_and_narrows():
    from kesme.stats import Resampler

    rng = __import__("random").Random(3)
    units = [(rng.randint(5, 15), 10) for _ in range(400)]  # ~1.0 tokens per word

    def ratio(c):
        return c[0] / c[1]

    point = ratio([sum(u[0] for u in units), sum(u[1] for u in units)])
    lo, hi = Resampler(400, 300, 1).interval(units, ratio)
    assert lo < point < hi
    lo2, hi2 = Resampler(100, 300, 1).interval(units[:100], ratio)
    assert (hi2 - lo2) > (hi - lo)  # fewer units -> wider interval


def test_bootstrap_rejects_mismatched_units():
    from kesme.stats import Resampler

    with pytest.raises(ValueError):
        Resampler(10, 5).interval([(1, 1)] * 9, lambda c: c[0])


def test_throughput_positive(tiny):
    texts, ranks = tiny
    assert metrics.throughput(TiktokenSegmenter("t", encoding(ranks)), texts, repeats=1) > 0
