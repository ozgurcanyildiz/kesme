"""Swap Qwen3-0.6B-Base's vocabulary for kesme-tr-32k and continue pre-training on Turkish.

Two arms see the same Turkish text (counted in bytes) with the same schedule:

* qwen   - the original 151k vocabulary (control)
* kesme  - the 32k kesme vocabulary. Each new embedding starts as the mean of the Qwen embeddings of the
           Qwen tokens that spell the same bytes (FVT, Gee et al. 2022), so the transformer body sees familiar
           input from step 0.

Schedule: the first `--embed-frac` of steps trains only the (tied) embedding matrix with the body frozen,
then everything trains. Metrics before and after: bits per byte on held-out FineWeb-2 (comparable across
tokenizers), Belebele-tr and XCOPA-tr accuracy, and tokens per byte.

Runs on one GPU per arm; on Kaggle's 2×T4 both arms run side by side (`--device cuda:0` / `cuda:1`).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import random
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

BASE = "Qwen/Qwen3-0.6B-Base"


# ---------------------------------------------------------------- tokenizers


class Tok:
    """Common interface: encode(text) -> ids, doc separator id, vocabulary size."""

    name: str
    sep: int
    vocab: int

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError


class QwenTok(Tok):
    def __init__(self) -> None:
        from transformers import AutoTokenizer

        self.hf = AutoTokenizer.from_pretrained(BASE)
        self.name, self.sep, self.vocab = "qwen", self.hf.convert_tokens_to_ids("<|endoftext|>"), 151936

    def encode(self, text: str) -> list[int]:
        return self.hf.encode(text, add_special_tokens=False)


class KesmeTok(Tok):
    def __init__(self, tok_dir: Path) -> None:
        import tiktoken

        meta = json.loads((tok_dir / "kesme.json").read_text())
        ranks = {}
        for line in (tok_dir / "kesme.tiktoken").read_text().splitlines():
            if line:
                b64, r = line.split()
                ranks[base64.b64decode(b64)] = int(r)
        self.enc = tiktoken.Encoding(
            "kesme", pat_str=meta["pattern"], mergeable_ranks=ranks, special_tokens=meta["special_tokens"]
        )
        self.ranks = ranks
        self.name, self.sep = "kesme", meta["special_tokens"]["<|bos|>"]
        self.vocab = max(*ranks.values(), *meta["special_tokens"].values()) + 1
        self.special = meta["special_tokens"]

    def encode(self, text: str) -> list[int]:
        return self.enc.encode_ordinary(text)


# ---------------------------------------------------------------- vocabulary transplant


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs), strict=True))


def transplant(model, qwen: QwenTok, kesme: KesmeTok) -> dict:
    """Replace the tied embedding with one row per kesme token (FVT init). Returns coverage stats."""
    old = model.get_input_embeddings().weight.data.float()
    b2u = bytes_to_unicode()
    bpe = qwen.hf.backend_tokenizer.model
    new = torch.empty(kesme.vocab, old.shape[1])
    new.normal_(0, 0.02)
    parts = []
    for tok_bytes, rank in kesme.ranks.items():
        pieces = [bpe.token_to_id(t.value) for t in bpe.tokenize("".join(b2u[b] for b in tok_bytes))]
        new[rank] = old[pieces].mean(0)
        parts.append(len(pieces))
    for _name, i in kesme.special.items():
        new[i] = old[qwen.sep]  # specials (bos, chat markers) start as Qwen's <|endoftext|>
    emb = torch.nn.Embedding(kesme.vocab, old.shape[1])
    emb.weight.data.copy_(new)
    model.set_input_embeddings(emb)
    model.lm_head.weight = emb.weight  # keep the tie
    model.config.vocab_size = kesme.vocab
    model.config.bos_token_id = model.config.eos_token_id = kesme.sep
    p = np.array(parts)
    return {"kesme_tokens_one_qwen_token": float((p == 1).mean()), "mean_qwen_pieces": float(p.mean())}


# ---------------------------------------------------------------- data


def texts(path: Path, limit_bytes: int, skip_docs: int = 0) -> Iterator[str]:
    used = 0
    pf = pq.ParquetFile(path)
    seen = 0
    for batch in pf.iter_batches(columns=["text"], batch_size=4096):
        for t in batch.column(0).to_pylist():
            seen += 1
            if seen <= skip_docs:
                continue
            yield t
            used += len(t.encode())
            if used >= limit_bytes:
                return


def packed(tok: Tok, docs: Iterator[str], seq: int) -> Iterator[torch.Tensor]:
    """Concatenate [sep] + doc tokens and cut into seq+1 blocks (inputs and shifted targets)."""
    buf: list[int] = []
    for d in docs:
        buf.append(tok.sep)
        buf.extend(tok.encode(d))
        while len(buf) >= seq + 1:
            yield torch.tensor(buf[: seq + 1])
            buf = buf[seq + 1 :]


# ---------------------------------------------------------------- evaluation


@torch.no_grad()
def bits_per_byte(model, tok: Tok, docs: list[str], seq: int, device: str) -> dict:
    model.eval()
    nll, n_bytes, n_tokens = 0.0, 0, 0
    for d in docs:
        ids = [tok.sep, *tok.encode(d)]
        n_bytes += len(d.encode())
        n_tokens += len(ids) - 1
        for s in range(0, len(ids) - 1, seq):
            x = torch.tensor(ids[s : s + seq + 1], device=device)[None]
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                logits = model(x[:, :-1]).logits.float()
            nll += F.cross_entropy(logits[0], x[0, 1:], reduction="sum").item()
    return {"bpb": nll / n_bytes / math.log(2), "tokens_per_byte": n_tokens / n_bytes}


@torch.no_grad()
def choice_logprob(model, tok: Tok, prompt: str, choice: str, device: str) -> float:
    p = [tok.sep, *tok.encode(prompt)]
    c = tok.encode(choice)
    x = torch.tensor(p + c, device=device)[None]
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        logits = model(x[:, :-1]).logits.float()
    lp = logits.log_softmax(-1)[0, len(p) - 1 :].gather(1, x[0, len(p) :, None]).sum().item()
    return lp / max(1, len(choice.encode()))  # per byte, so tokenizers with longer tokens are not favoured


def multiple_choice(model, tok: Tok, items: list[tuple[str, list[str], int]], device: str) -> float:
    model.eval()
    right = 0
    for prompt, choices, gold in items:
        scores = [choice_logprob(model, tok, prompt, c, device) for c in choices]
        right += int(int(np.argmax(scores)) == gold)
    return right / len(items)


def load_tasks(data: Path) -> dict[str, list[tuple[str, list[str], int]]]:
    tasks = {}
    rows = [json.loads(line) for line in (data / "belebele_tur_Latn.jsonl").open(encoding="utf-8")]
    tasks["belebele"] = [
        (
            f"Metin: {r['flores_passage']}\nSoru: {r['question']}\nCevap:",
            [" " + r[f"mc_answer{i}"] for i in range(1, 5)],
            int(r["correct_answer_num"]) - 1,
        )
        for r in rows
    ]
    xc = pq.read_table(data / "xcopa_tr_test.parquet").to_pylist()
    tasks["xcopa"] = [
        (
            r["premise"].rstrip(".") + (", çünkü" if r["question"] == "cause" else ", bu yüzden"),
            [" " + r["choice1"][0].lower() + r["choice1"][1:], " " + r["choice2"][0].lower() + r["choice2"][1:]],
            int(r["label"]),
        )
        for r in xc
    ]
    return tasks


def evaluate(model, tok: Tok, val_docs: list[str], tasks: dict, seq: int, device: str) -> dict:
    t0 = time.time()
    out = bits_per_byte(model, tok, val_docs, seq, device)
    for name, items in tasks.items():
        out[name] = multiple_choice(model, tok, items, device)
    out["eval_seconds"] = time.time() - t0
    return out


# ---------------------------------------------------------------- training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["qwen", "kesme"], required=True)
    ap.add_argument(
        "--data", type=Path, required=True, help="dir with train.parquet, val.parquet, eval tasks, tokenizer"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--train-bytes", type=float, default=120e6)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--embed-lr", type=float, default=1e-3)
    ap.add_argument("--embed-frac", type=float, default=0.1)
    ap.add_argument("--val-docs", type=int, default=500)
    ap.add_argument("--curve-docs", type=int, default=150, help="val docs for the cheap mid-training bpb curve")
    ap.add_argument("--curve-points", type=int, default=10)
    ap.add_argument("--task-limit", type=int, default=0, help="evaluate on the first N items per task (0 = all)")
    ap.add_argument("--time-limit", type=float, default=10.5 * 3600)
    ap.add_argument("--save", action="store_true", help="save the final model (fp16)")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    random.seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "log.jsonl").open("a")

    def record(**kw) -> None:
        kw["time"] = time.time()
        log.write(json.dumps(kw) + "\n")
        log.flush()
        print(json.dumps(kw), flush=True)

    qwen = QwenTok()
    tok: Tok = qwen if args.arm == "qwen" else KesmeTok(args.data / "kesme-tr-32k")
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    info = {"arm": args.arm, "params_before": sum(p.numel() for p in model.parameters())}
    if args.arm == "kesme":
        info.update(transplant(model, qwen, tok))  # type: ignore[arg-type]
    info["params"] = sum(p.numel() for p in model.parameters())
    model.to(args.device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    record(event="setup", **info, args={k: str(v) for k, v in vars(args).items()})

    val_docs = list(texts(args.data / "val.parquet", limit_bytes=10**12))[: args.val_docs]
    tasks = load_tasks(args.data)
    if args.task_limit:
        tasks = {k: v[: args.task_limit] for k, v in tasks.items()}
    record(event="eval", step=0, **evaluate(model, tok, val_docs, tasks, args.seq, args.device))

    # count steps up front so the schedule is the same for both arms in bytes
    t0 = time.time()
    blocks = list(packed(tok, texts(args.data / "train.parquet", int(args.train_bytes)), args.seq))
    random.shuffle(blocks)
    per_step = args.batch * args.accum
    steps = len(blocks) // per_step
    embed_steps = int(steps * args.embed_frac)
    train_tokens = len(blocks) * (args.seq + 1)
    bytes_per_token = args.train_bytes / train_tokens
    curve_at = {int(steps * (i + 1) / args.curve_points) - 1 for i in range(args.curve_points)}
    record(
        event="data",
        blocks=len(blocks),
        tokens=train_tokens,
        steps=steps,
        embed_steps=embed_steps,
        bytes_per_token=bytes_per_token,
        tokenize_seconds=time.time() - t0,
    )

    emb = model.get_input_embeddings().weight
    body = [p for p in model.parameters() if p is not emb]
    opt = torch.optim.AdamW(
        [
            {"params": [emb], "lr": args.embed_lr, "base": args.embed_lr},
            {"params": body, "lr": args.lr, "base": args.lr},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.0,
        fused=args.device.startswith("cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.device.startswith("cuda"))
    for p in body:
        p.requires_grad_(False)

    def lr_scale(step: int) -> float:
        # warmup 2% then cosine to 10%, restarted when the body unfreezes
        start, length = (0, embed_steps) if step < embed_steps else (embed_steps, steps - embed_steps)
        i = step - start
        warm = max(1, int(0.02 * steps))
        if i < warm:
            return (i + 1) / warm
        return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, i / max(1, length))))

    model.train()
    t_start = time.time()
    for step in range(steps):
        if step == embed_steps:
            for p in body:
                p.requires_grad_(True)
            # the embedding learning rate drops to the body's once everything trains
            opt.param_groups[0]["base"] = args.lr * 4
        for g in opt.param_groups:
            g["lr"] = g["base"] * lr_scale(step)
        total = 0.0
        for micro in range(args.accum):
            b = torch.stack(
                blocks[(step * args.accum + micro) * args.batch : (step * args.accum + micro + 1) * args.batch]
            )
            b = b.to(args.device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.device.startswith("cuda")):
                logits = model(b[:, :-1]).logits
                # autocast runs cross_entropy in fp32 without a second full-size copy of the logits
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), b[:, 1:].reshape(-1)) / args.accum
            del logits
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if step % 20 == 0 or step == steps - 1:
            el = time.time() - t_start
            record(
                event="train",
                step=step,
                steps=steps,
                loss=total,
                tok_per_s=(step + 1) * per_step * args.seq / el,
                phase="embed" if step < embed_steps else "full",
                elapsed=el,
            )
        if step in curve_at and step != steps - 1:
            c = bits_per_byte(model, tok, val_docs[: args.curve_docs], args.seq, args.device)
            record(
                event="curve",
                step=step + 1,
                bytes_seen=(step + 1) * per_step * args.seq * bytes_per_token,
                elapsed=time.time() - t_start,
                **c,
            )
            model.train()
        if time.time() - t_start > args.time_limit:
            record(event="stop", reason="time limit", step=step)
            break

    final = evaluate(model, tok, val_docs, tasks, args.seq, args.device)
    curve = bits_per_byte(model, tok, val_docs[: args.curve_docs], args.seq, args.device)
    record(
        event="curve",
        step=step + 1,
        bytes_seen=(step + 1) * per_step * args.seq * bytes_per_token,
        elapsed=time.time() - t_start,
        **curve,
    )
    record(event="eval", step=step + 1, **final)
    if args.save:
        model.half().save_pretrained(args.out / "model", safe_serialization=True)
    record(event="done", train_seconds=time.time() - t_start)


if __name__ == "__main__":
    sys.exit(main())
