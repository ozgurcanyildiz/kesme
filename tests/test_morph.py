import pytest

from kesme import metrics, morph
from kesme.morph import Stem, build, harmonize


@pytest.mark.parametrize(
    ("template", "before", "out"),
    [
        ("lAr", "ev", "ler"),
        ("lAr", "okul", "lar"),
        ("(I)m", "göz", "üm"),
        ("(I)m", "masa", "m"),
        ("(y)I", "kapı", "yı"),
        ("(y)I", "ev", "i"),
        ("DA", "kitap", "ta"),
        ("DA", "ev", "de"),
        ("DAn", "sokak", "tan"),
        ("(n)In", "araba", "nın"),
        ("(n)In", "köy", "ün"),
        ("DI", "git", "ti"),
        ("DI", "gel", "di"),
        ("(y)AcAk", "oku", "yacak"),
        ("mIş", "gör", "müş"),
    ],
)
def test_harmonize(template, before, out):
    assert harmonize(template, before) == out


@pytest.mark.parametrize(
    ("stem", "path", "seg"),
    [
        (Stem("ev"), ["lAr", "(I)mIz", "DAn"], "ev+ler+imiz+den"),
        (Stem("kitap", "kitab"), ["(I)n", "(y)I"], "kitab+ın+ı"),
        (Stem("kitap", "kitab"), ["lAr"], "kitap+lar"),
        (Stem("aile"), ["(s)I", "nA"], "aile+si+ne"),
        (Stem("ağız", "ağz"), ["(s)I"], "ağz+ı"),
        (Stem("çocuk", "çocuğ"), ["lAr", "(I)n", "(y)A"], "çocuk+lar+ın+a"),
        (Stem("gel"), ["mA", "DI", "lAr"], "gel+me+di+ler"),
        (Stem("git", "gid"), ["Iyor", "uz"], "gid+iyor+uz"),
        (Stem("başla"), ["(y)AcAk", "Iz"], "başla+yacağ+ız"),
        (Stem("al"), ["mA", "(y)AcAk"], "al+ma+yacak"),
        (Stem("yaz"), ["(y)Abil", "Ir"], "yaz+abil+ir"),
        (Stem("konuş"), ["Iyor", "uz"], "konuş+uyor+uz"),
    ],
)
def test_build(stem, path, seg):
    assert "+".join(build(stem, path)) == seg


def test_generate_is_unique_and_consistent():
    words = list(morph.generate())
    assert len(words) == len({w for w, _ in words}) > 5000
    for w, ms in words:
        assert "".join(ms) == w and all(ms)


def test_ambiguous_words_are_excluded():
    amb = morph.ambiguous()
    assert "kitabını" in amb  # kitab+ın+ı (your) vs kitab+ı+nı (his)
    assert "kitabını" not in {w for w, _ in morph.generate()}
    assert "kitabını" in {w for w, _ in morph.generate(include_ambiguous=True)}


def test_agrees_with_hand_gold_on_overlap():
    """Where the generator and the hand-made list produce the same word, the boundaries must match."""
    gen = dict(morph.generate())
    overlap = 0
    for word, cuts in metrics.load_gold("hand"):
        if word in gen:
            overlap += 1
            pos, gcuts = 0, []
            for m in gen[word][:-1]:
                pos += len(m)
                gcuts.append(pos)
            assert gcuts == cuts, (word, gen[word])
    assert overlap >= 25
