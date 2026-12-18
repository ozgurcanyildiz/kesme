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


def test_gold_file_is_valid():
    gold = metrics.load_gold()
    assert len(gold) >= 140
    assert len({w for w, _ in gold}) == len(gold)
    assert all(cuts for _, cuts in gold)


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
