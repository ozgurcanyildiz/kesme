"""Turkish text normalization.

Principle: training text stays as raw as possible. We only merge differences that do
not change meaning but would needlessly fragment the tokenizer. Case is never touched.
"""

from __future__ import annotations

import re
import unicodedata

_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
_TR_UPPER = str.maketrans({"i": "İ", "ı": "I"})


def tr_lower(s: str) -> str:
    """Turkish lowercase. ``str.lower`` maps I->i and İ->i̇ (two code points)."""
    return s.translate(_TR_LOWER).lower()


def tr_upper(s: str) -> str:
    """Turkish uppercase. ``str.upper`` maps i->I instead of İ."""
    return s.translate(_TR_UPPER).upper()


# Zero-width / invisible characters: ZWSP, ZWNJ, ZWJ, word joiner, BOM, soft hyphen.
_INVISIBLE = re.compile("[​‌‍⁠﻿­]")
# Apostrophe look-alikes *between* two word characters become a plain apostrophe
# (Ankara’da -> Ankara'da). Quote usage (‘Gönül Sultanları’) is left alone.
_APOSTROPHE = re.compile(r"(?<=\w)[’ʼ´`](?=\w)")
# Broken İ: "i" + combining dot above (U+0307), the output of Python's "İ".lower().
_BROKEN_I = re.compile("i̇")
_CRLF = re.compile(r"\r\n?")
_MANY_BLANK = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = _BROKEN_I.sub("i", s)
    s = _INVISIBLE.sub("", s)
    s = _CRLF.sub("\n", s)
    s = _APOSTROPHE.sub("'", s)
    s = _TRAILING_WS.sub("\n", s)
    s = _MANY_BLANK.sub("\n\n", s)
    return s.strip()
