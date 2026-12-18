"""The tokenizer shipped in tokenizers/ loads both ways and the two agree."""

from pathlib import Path

import pytest

from kesme import bpe, metrics
from kesme.tokenizer import TiktokenSegmenter, load

DIR = Path(__file__).resolve().parent.parent / "src" / "kesme" / "tokenizers" / "kesme-tr-32k"
TEXTS = [
    "Ankara'dan İstanbul'a gidiyoruz. Türkiye'mizdeki üniversitelerde okuyorum.",
    'func _ready() -> void:\n\tvar hız := 3.5\n\tprint("Merhaba, dünya!")\n',
    "Tokenization is where multilingual models lose most of their efficiency. 🎮 2026'da",
]


@pytest.fixture(scope="module")
def both():
    return load(str(DIR)), bpe.load_dir(DIR)


def test_vocab_and_specials(both):
    hf, enc = both
    assert enc.n_vocab == 32768
    assert hf.vocab_size == 32727  # mergeable tokens; specials on top
    assert enc.encode("<|bos|>", allowed_special="all") == [32727]
    assert hf.tok.token_to_id("<|assistant_end|>") == 32731


def test_hf_equals_tiktoken(both):
    hf, enc = both
    for t in TEXTS:
        assert hf.tok.encode(t, add_special_tokens=False).ids == enc.encode_ordinary(t)
        assert TiktokenSegmenter("t", enc).segment(t) == hf.segment(t)


def test_suffix_tokens(both):
    hf, _ = both
    _, starts = hf.segment("Ankara'dan")
    assert starts == [0, 6]  # Ankara | 'dan
    assert metrics.apostrophe(hf, ["Ankara'dan İstanbul'a"]).clean == 1.0
    # long suffix chains are not in a 32k vocabulary and get split: the metric must see that
    assert metrics.apostrophe(hf, ["Türkiye'mizdeki"]).clean == 0.0


def test_package_api():
    import kesme

    assert kesme.available() == ["kesme-tr-32k"]
    enc = kesme.load_tokenizer()
    hf = kesme.load_tokenizer(backend="hf")
    t = "Ankara'dan geldim"
    assert enc.encode_ordinary(t) == hf.encode(t, add_special_tokens=False).ids
    assert load("kesme:kesme-tr-32k").segment(t) == load(str(DIR)).segment(t)
    with pytest.raises(ValueError):
        kesme.load_tokenizer("nope")


def test_tiktoken_only_dirs_load():
    root = Path(__file__).resolve().parent.parent / "bench"
    for d in [root / "ablation" / "tr-regex-tr", root / "sweep" / "kesme-tr-16k"]:
        seg = load(str(d))
        assert isinstance(seg, TiktokenSegmenter)
        assert seg.segment("Ankara'dan")[1] == [0, 6]
