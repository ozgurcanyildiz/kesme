"""A small rule-based Turkish inflection generator that knows its own morpheme boundaries.

It builds surface forms such as ``ev+ler+imiz+den`` or ``gel+me+di+ler`` from a stem and a list
of suffix templates, applying the regular sound rules:

* vowel harmony: ``A`` -> a/e (two-way), ``I`` -> ı/i/u/ü (four-way), decided by the last vowel so far;
* consonant assimilation: ``D`` -> t after a voiceless consonant (fıstıkçı şahap), else d;
* buffer letters in parentheses: a buffer consonant only after a vowel (``(y)I`` -> ``yı`` / ``ı``), a buffer
  vowel only after a consonant (``(I)m`` -> ``üm`` after göz, ``m`` after masa);
* stem softening (kitap -> kitab-ı) and vowel loss (ağız -> ağz-ı) come from an explicit alternate stem,
  never from a guess, because both have many lexical exceptions;
* future ``-(y)AcAk`` turns its final k into ğ before a vowel (gel-eceğ-im).

Boundary conventions (the same as the hand-made list): buffer letters belong to the suffix (kapı+yı,
aile+si+ne), the softened consonant stays on the stem (kitab+ı).

The generator over-generates on purpose; ``bench/make_paradigm_gold.py`` keeps only forms that are
attested in real text, which also filters out any rule the generator gets wrong.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

VOWELS = "aeıioöuü"
FRONT = set("eiöü")
ROUNDED = set("oöuü")
VOICELESS = set("çfhkpsşt")


def last_vowel(s: str) -> str | None:
    for ch in reversed(s):
        if ch in VOWELS:
            return ch
    return None


def harmonize(template: str, before: str) -> str:
    """Resolve one suffix template against the word built so far."""
    out = ""
    i = 0
    while i < len(template):
        ch = template[i]
        so_far = before + out
        if ch == "(":
            # buffer letters: a buffer consonant (y, n, s) appears only after a vowel,
            # a buffer vowel (I, A) only after a consonant
            j = template.index(")", i)
            inner = template[i + 1 : j]
            after_vowel = bool(so_far) and so_far[-1] in VOWELS
            keep = (not after_vowel) if inner in ("I", "A") else after_vowel
            template = template[:i] + (inner if keep else "") + template[j + 1 :]
            continue
        v = last_vowel(so_far) or "e"
        if ch == "A":
            out += "e" if v in FRONT else "a"
        elif ch == "I":
            out += {(False, False): "ı", (True, False): "i", (False, True): "u", (True, True): "ü"}[
                (v in FRONT, v in ROUNDED)
            ]
        elif ch == "D":
            out += "t" if so_far and so_far[-1] in VOICELESS else "d"
        else:
            out += ch
        i += 1
    return out


@dataclass(frozen=True)
class Stem:
    form: str
    before_vowel: str | None = None  # softened / vowel-dropped stem used before a vowel-initial suffix

    def surface(self, next_suffix: str) -> str:
        if self.before_vowel and next_suffix and next_suffix[0] in VOWELS:
            return self.before_vowel
        return self.form


def build(stem: Stem, templates: list[str]) -> list[str]:
    """Return the morphs of ``stem`` + ``templates`` (``"".join`` gives the word)."""
    # resolve suffixes left to right against the plain stem, then fix the stem for the first suffix
    morphs = [stem.form]
    for t in templates:
        so_far = "".join(morphs)
        morphs.append(harmonize(t, so_far))
    if len(morphs) > 1:
        morphs[0] = stem.surface(morphs[1])
    # the future suffix's final k softens before a vowel-initial person marker
    for k in range(1, len(morphs) - 1):
        if morphs[k].endswith(("acak", "ecek")) and morphs[k + 1][:1] in VOWELS:
            morphs[k] = morphs[k][:-1] + "ğ"
    return [m for m in morphs if m]


# -- paradigms -------------------------------------------------------------------------------------

POSSESSIVE = ["(I)m", "(I)n", "(s)I", "(I)mIz", "(I)nIz"]
CASE_AFTER_CONSONANT_OR_VOWEL = ["(y)I", "(y)A", "DA", "DAn", "(n)In", "(y)lA"]
CASE_AFTER_POSS3 = ["nI", "nA", "nDA", "nDAn", "nIn", "(y)lA"]


def noun_paths() -> Iterator[list[str]]:
    for plural in ([], ["lAr"]):
        yield plural
        for case in CASE_AFTER_CONSONANT_OR_VOWEL:
            yield [*plural, case]
        yield [*plural, "DA", "ki"]
        for poss in POSSESSIVE:
            yield [*plural, poss]
            cases = CASE_AFTER_POSS3 if poss == "(s)I" else CASE_AFTER_CONSONANT_OR_VOWEL
            for case in cases:
                yield [*plural, poss, case]


PAST_PERSON = ["m", "n", "", "k", "nIz", "lAr"]
PROG_PERSON = ["um", "sun", "", "uz", "sunuz", "lar"]  # -Iyor never harmonizes further
FUT_PERSON = ["Im", "sIn", "", "Iz", "sInIz", "lAr"]


def verb_paths(consonant_final: bool) -> Iterator[list[str]]:
    for neg in ([], ["mA"]):
        for p in PAST_PERSON:
            yield [*neg, "DI", p]
        for p in FUT_PERSON:
            yield [*neg, "(y)AcAk", p]
        yield [*neg, "mIş"]
        yield [*neg, "mAlI"]
    if consonant_final:  # -Iyor after a vowel deletes it (bekle -> bekliyor): no clean surface boundary
        for p in PROG_PERSON:
            yield ["Iyor", p]
    yield ["(y)Abil", "Ir"]
    yield ["(y)Abil", "DI"]


# Hand-picked stems with regular behaviour (no harmony exceptions); alternates are explicit.
NOUNS: list[Stem] = [
    Stem(w)
    for w in [
        "ev",
        "okul",
        "masa",
        "araba",
        "kapı",
        "yol",
        "deniz",
        "dil",
        "göz",
        "el",
        "kız",
        "gün",
        "yıl",
        "ay",
        "hafta",
        "insan",
        "kadın",
        "erkek",
        "anne",
        "baba",
        "kardeş",
        "aile",
        "köy",
        "ülke",
        "dünya",
        "para",
        "iş",
        "ses",
        "söz",
        "bilgi",
        "sorun",
        "çözüm",
        "öğrenci",
        "öğretmen",
        "hastane",
        "belediye",
        "toplantı",
        "şirket",
        "proje",
        "oyun",
        "film",
        "bahçe",
        "oda",
        "pencere",
        "duvar",
        "kalem",
        "defter",
        "telefon",
        "bilgisayar",
        "haber",
        "soru",
        "dost",
        "komşu",
        "doktor",
        "hayvan",
        "kuş",
    ]
] + [
    Stem("kitap", "kitab"),
    Stem("ağaç", "ağac"),
    Stem("çocuk", "çocuğ"),
    Stem("renk", "reng"),
    Stem("kanat", "kanad"),
    Stem("dolap", "dolab"),
    Stem("sokak", "sokağ"),
    Stem("ayak", "ayağ"),
    Stem("ekmek", "ekmeğ"),
    Stem("bıçak", "bıçağ"),
    Stem("ağız", "ağz"),
    Stem("burun", "burn"),
    Stem("oğul", "oğl"),
    Stem("akıl", "akl"),
    Stem("cevap", "cevab"),
    Stem("müzik", "müziğ"),
    Stem("balık", "balığ"),
    Stem("resim", "resm"),
    Stem("şehir", "şehr"),
    Stem("fikir", "fikr"),
]

VERBS: list[Stem] = [
    Stem(w)
    for w in [
        "gel",
        "bil",
        "bul",
        "al",
        "ver",
        "sor",
        "kal",
        "bak",
        "çalış",
        "konuş",
        "düşün",
        "öğren",
        "anlat",
        "başla",
        "yaz",
        "oku",
        "söyle",
        "bekle",
        "hazırla",
        "temizle",
        "dinle",
        "izle",
        "anla",
        "sev",
        "gör",
        "iç",
        "koş",
        "otur",
        "yürü",
        "sat",
        "aç",
        "kapat",
        "kır",
        "sil",
        "seç",
    ]
] + [Stem("git", "gid"), Stem("et", "ed")]


def _all() -> Iterator[tuple[str, tuple[str, ...]]]:
    paths = list(noun_paths())
    for stem in NOUNS:
        for p in paths:
            ms = build(stem, p)
            yield "".join(ms), tuple(ms)
    for stem in VERBS:
        for p in verb_paths(stem.form[-1] not in VOWELS):
            ms = build(stem, p)
            yield "".join(ms), tuple(ms)


def generate(include_ambiguous: bool = False) -> Iterator[tuple[str, list[str]]]:
    """Every ``(word, morphs)`` the paradigms produce, once per word.

    A word the paradigms reach with *different* boundaries (kitabını = kitab+ın+ı "your book" or
    kitab+ı+nı "his book") has no single right answer, so it is skipped unless ``include_ambiguous``.
    """
    segs: dict[str, set[tuple[str, ...]]] = {}
    order: list[str] = []
    for w, ms in _all():
        if w not in segs:
            segs[w] = set()
            order.append(w)
        segs[w].add(tuple(m for m in ms if m))
    for w in order:
        if len(segs[w]) == 1 or include_ambiguous:
            yield w, list(min(segs[w]))


def ambiguous() -> list[str]:
    """Words the paradigms produce with more than one segmentation."""
    segs: dict[str, set[tuple[str, ...]]] = {}
    for w, ms in _all():
        segs.setdefault(w, set()).add(tuple(m for m in ms if m))
    return sorted(w for w, s in segs.items() if len(s) > 1)


def count() -> int:
    return sum(1 for _ in generate())


__all__ = ["NOUNS", "VERBS", "Stem", "ambiguous", "build", "count", "generate", "harmonize"]
