"""The browser demo's JavaScript BPE must give the same ids and boundaries as Python tiktoken."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

import kesme
from kesme import patterns
from kesme.tokenizer import TiktokenSegmenter

ROOT = Path(__file__).resolve().parent.parent
NODE = shutil.which("node")

TEXTS = [
    "Ankara'dan İstanbul'a gidiyoruz. Türkiye'mizdeki üniversitelerde okuyorum.",
    'func _ready() -> void:\n\tvar hız := 3.5\n\tprint("Merhaba, dünya!")\n',
    "It's 2026'da, don't WORRY — 🎮🎮 ve Москва, 中文 \r\n\r\n   çok   boşluk  ",
    "'Gönül Sultanları' 1234567 3.14 aaaa aaaaaaa İıĞğŞşÇçÖöÜü",
    "",
]


def _random(n=150, seed=4):
    rng = random.Random(seed)
    alphabet = "abcçdefgğhıijklmnoöprsştuüvyzİIĞŞÇÖÜ '’.,!?\n\t0123456789🎮жé-"
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 120))) for _ in range(n)]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_js_matches_tiktoken(tmp_path):
    texts = TEXTS + _random()
    (tmp_path / "t.json").write_text(json.dumps(texts), encoding="utf-8")
    ranks = kesme.tokenizer_path() / "kesme.tiktoken"
    res = subprocess.run(
        [NODE, str(ROOT / "demo/encode_cli.mjs"), str(ranks), str(tmp_path / "t.json")],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout)
    enc = kesme.load_tokenizer()
    seg = TiktokenSegmenter("t", enc)
    for t, o in zip(texts, out, strict=True):
        assert o["ids"] == enc.encode_ordinary(t), t
        # JS offsets are UTF-16 indices; they equal Python's code-point offsets when no astral chars precede
        if all(ord(c) < 0x10000 for c in t):
            assert o["starts"] == seg.segment(t)[1], t
        assert o["split_tr"] == patterns.split(t, "tr"), t
        assert o["split_cl100k"] == patterns.split(t, "cl100k"), t
