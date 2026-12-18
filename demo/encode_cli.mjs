// Test helper: node demo/encode_cli.mjs <kesme.tiktoken> <texts.json>  ->  JSON [{ids, starts, split}]
import { readFileSync } from "node:fs";
import { BPE, PATTERNS, preSplit } from "./bpe.js";

const [ranksPath, textsPath] = process.argv.slice(2);
const bpe = new BPE(readFileSync(ranksPath, "utf8"), PATTERNS.tr);
const texts = JSON.parse(readFileSync(textsPath, "utf8"));
const out = texts.map((t) => ({ ...bpe.encode(t), split_tr: preSplit(t, PATTERNS.tr), split_cl100k: preSplit(t, PATTERNS.cl100k) }));
process.stdout.write(JSON.stringify(out));
