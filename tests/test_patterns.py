import pytest

from kesme import patterns
from kesme.patterns import CL100K, GPT2, NANOCHAT, TR, split


def test_english_rule_breaks_turkish_suffixes():
    assert split("Ankara'da", NANOCHAT) == ["Ankara", "'d", "a"]
    assert split("Türkiye'mizde", CL100K) == ["Türkiye", "'m", "izde"]
    assert split("İstanbul'dan", GPT2) == ["İstanbul", "'d", "an"]


def test_tr_keeps_suffix_whole():
    assert split("Ankara'da buluşalım") == ["Ankara", "'da", " buluşalım"]
    assert split("İstanbul'dan") == ["İstanbul", "'dan"]
    assert split("Türkiye'mizde") == ["Türkiye", "'mizde"]
    assert split("Godot'nun Node'u") == ["Godot", "'nun", " Node", "'u"]
    assert split("2026'ya") == ["20", "26", "'ya"]


def test_tr_english_contractions_unchanged():
    assert split("don't") == ["don", "'t"]
    assert split("it's fine") == ["it", "'s", " fine"]


def test_tr_quotes_unchanged():
    assert split("'Gönül Sultanları'") == ["'Gönül", " Sultanları", "'"]


def test_code_indentation():
    assert split("func _ready():\n\t\tvar x = 42") == [
        "func",
        " _",
        "ready",
        "():\n",
        "\t",
        "\tvar",
        " x",
        " =",
        " ",
        "42",
    ]


@pytest.mark.parametrize("pat", sorted(patterns.PATTERNS))
@pytest.mark.parametrize(
    "s",
    [
        "Ankara'da 2026'ya kadar!",
        "func _ready():\n\tpass\n",
        "emoji 🎮 ve Москва",
        "  çok   boşluk  ",
        "İıĞğŞşÇçÖöÜü\r\n\r\n",
        "",
    ],
)
def test_lossless(pat, s):
    assert "".join(split(s, pat)) == s


def test_get_accepts_raw_regex():
    assert patterns.get("tr") == TR
    assert patterns.get(r"\w+") == r"\w+"
