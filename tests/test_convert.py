import random

import pytest
import tiktoken

from kesme import bpe, convert, patterns

SAMPLES = [
    "Ankara'da 2026'ya kadar! func _ready():\n\tpass\n",
    "Türkiye'mizdeki üniversitelerde okuyorum; it's fine, don't worry.",
    "emoji 🎮🎮 ve Москва, 中文, عربى  \r\n\r\n   çok   boşluk",
    "'Gönül Sultanları' 1234567 3.14 aaaa aaaaaaa",
]


def _random_texts(n=200, seed=0):
    rng = random.Random(seed)
    alphabet = "abcçdefgğhıijklmnoöprsştuüvyzİIĞŞÇÖÜ '’.,!?\n\t0123456789🎮ж"
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 80))) for _ in range(n)]


@pytest.mark.parametrize("pat", ["tr", "cl100k", "gpt2"])
def test_trained_ranks_identical_ids(pat):
    ranks = bpe.train(SAMPLES * 3 + _random_texts(50, 1), 600, pat)
    enc = bpe.encoding(ranks, pat)
    hf = convert.to_hf(ranks, pat)
    for t in SAMPLES + _random_texts():
        assert hf.encode(t, add_special_tokens=False).ids == enc.encode_ordinary(t), t
        assert hf.decode(enc.encode_ordinary(t)) == t


def test_gpt2_real_vocabulary():
    try:
        enc = tiktoken.get_encoding("gpt2")
    except Exception:  # offline
        pytest.skip("gpt2 encoding not available")
    hf = convert.to_hf(enc._mergeable_ranks, patterns.GPT2)
    for t in SAMPLES + _random_texts(300, 2):
        assert hf.encode(t, add_special_tokens=False).ids == enc.encode_ordinary(t)


def test_special_tokens_must_be_contiguous():
    ranks = bpe.train(SAMPLES, 300)
    tok = convert.to_hf(ranks, "tr", {"<|bos|>": 300, "<|eos|>": 301})
    assert tok.token_to_id("<|eos|>") == 301
    with pytest.raises(ValueError):
        convert.to_hf(ranks, "tr", {"<|bos|>": 305})


def test_bytes_to_unicode_is_bijective():
    m = convert.bytes_to_unicode()
    assert sorted(m) == list(range(256)) and len(set(m.values())) == 256
