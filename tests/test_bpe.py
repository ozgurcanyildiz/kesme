import pytest

from kesme import bpe

TEXT = [
    "Ankara'da yaşıyorum. Ankara'dan İstanbul'a gidiyorum. İstanbul'da kalıyorum.",
    "Evlerimizden çıktık, evlerimize döndük. Okullarımızda okuyoruz.",
    "gidiyoruz geliyoruz okuyoruz yazıyoruz çalışıyoruz " * 5,
]


@pytest.fixture(scope="module")
def ranks():
    return bpe.train(TEXT, 400)


def test_vocab_size_and_bytes(ranks):
    assert 300 < len(ranks) <= 400  # training stops early when no pairs are left
    assert all(ranks[bytes([i])] == i for i in range(256))
    assert sorted(ranks.values()) == list(range(len(ranks)))
    assert len(bpe.train(TEXT, 300)) == 300


def test_merges_are_built_from_earlier_tokens(ranks):
    for tok, r in ranks.items():
        if len(tok) > 1:
            assert any(ranks.get(tok[:i], r) < r and ranks.get(tok[i:], r) < r for i in range(1, len(tok)))


def test_deterministic(ranks):
    assert bpe.train(list(reversed(TEXT)), 400) == ranks


def test_frequent_suffix_learned(ranks):
    assert b" gidiyoruz" in ranks or b"iyoruz" in ranks
    assert b"'da" in ranks  # TR pattern keeps the suffix as one chunk


def test_tiktoken_roundtrip(ranks, tmp_path):
    enc = bpe.encoding(ranks)
    for t in [*TEXT, "hiç görülmemiş kelime 🎮 Москва"]:
        assert enc.decode(enc.encode_ordinary(t)) == t
    assert len(enc.encode_ordinary(TEXT[2])) < len(TEXT[2].encode()) / 3
    bpe.save_tiktoken(ranks, tmp_path / "x.tiktoken")
    assert bpe.load_tiktoken(tmp_path / "x.tiktoken") == ranks


def test_rejects_tiny_vocab():
    with pytest.raises(ValueError):
        bpe.train(TEXT, 100)
