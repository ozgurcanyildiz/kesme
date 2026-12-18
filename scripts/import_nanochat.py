"""Import a nanochat-format tokenizer (tokenizer.pkl from tok_egit.py) into kesme's format.

Only run this on pickles you produced yourself: unpickling executes code.
  python scripts/import_nanochat.py ~/…/tok-v2/tokenizer.pkl src/kesme/tokenizers/kesme-tr-32k \
      --meta ~/…/tok-v2/meta.json
"""

import argparse
import json
import pickle
from pathlib import Path

from kesme.cli import write_tokenizer

p = argparse.ArgumentParser()
p.add_argument("pkl")
p.add_argument("out")
p.add_argument("--meta", help="training meta.json to carry over (paths are stripped)")
p.add_argument("--no-special", action="store_true")
p.add_argument("--source", action="append", default=[], help="training data source line for kesme.json (repeatable)")
a = p.parse_args()

with open(a.pkl, "rb") as f:
    enc = pickle.load(f)
meta: dict[str, object] = {"trainer": "rustbpe via nanochat-format tok_egit.py", "training_data": a.source}
if a.meta:
    m = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    meta["training"] = {
        k: m[k]
        for k in ("karakter", "tr_oran_hedef", "kod_oran_hedef", "belge_sinir", "sure_sn", "sha256_16", "tarih")
        if k in m
    }
write_tokenizer(
    Path(a.out), enc._mergeable_ranks, enc._pat_str, meta, None if a.no_special else dict(enc._special_tokens)
)
print(a.out, enc.n_vocab)
