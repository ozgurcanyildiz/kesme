// Byte-level BPE encoder for kesme tokenizers (tiktoken rank format), for the browser and Node.
// Same algorithm as tiktoken: split with the pre-tokenizer regex, then inside each chunk repeatedly
// merge the adjacent pair whose concatenation has the lowest rank. tests/test_demo_js.py checks that
// the ids match Python tiktoken exactly.

// JavaScript regexes have no possessive quantifiers and no inline (?i:...). For these patterns the
// greedy forms match the same strings: the possessive parts are followed by classes they cannot
// overlap with, so there is nothing to backtrack into.
export function toJsRegex(pattern) {
  const src = pattern
    .replace("'(?i:[sdmt]|ll|ve|re)", "'(?:[sdmtSDMT]|[lL][lL]|[vV][eE]|[rR][eE])")
    .replaceAll("?+", "?")
    .replaceAll("++", "+");
  return new RegExp(src, "gu");
}

export const PATTERNS = {
  tr: String.raw`'\p{L}+|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+`,
  cl100k: String.raw`'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+`,
};

const decodeB64 =
  typeof atob === "function"
    ? (s) => atob(s)
    : (s) => Buffer.from(s, "base64").toString("latin1");

export class BPE {
  // ranksText: contents of a .tiktoken file ("base64(token) rank" per line)
  constructor(ranksText, pattern) {
    this.ranks = new Map(); // latin1 string of the token's bytes -> rank
    for (const line of ranksText.split("\n")) {
      if (!line) continue;
      const sp = line.indexOf(" ");
      this.ranks.set(decodeB64(line.slice(0, sp)), Number(line.slice(sp + 1)));
    }
    this.regex = toJsRegex(pattern);
    this.encoder = new TextEncoder();
  }

  _chunk(bytes) {
    // bytes: latin1 string, one char per byte
    const direct = this.ranks.get(bytes);
    if (direct !== undefined) return [direct];
    let parts = Array.from(bytes);
    while (parts.length > 1) {
      let best = Infinity;
      let at = -1;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + parts[i + 1]);
        if (r !== undefined && r < best) {
          best = r;
          at = i;
        }
      }
      if (at < 0) break;
      parts = [...parts.slice(0, at), parts[at] + parts[at + 1], ...parts.slice(at + 2)];
    }
    return parts.map((p) => this.ranks.get(p));
  }

  // Returns { ids, starts }: token ids and the character offsets where a token starts
  // (a token that begins inside a multi-byte character opens no new character boundary).
  encode(text) {
    const ids = [];
    const tokenBytes = [];
    for (const m of text.matchAll(this.regex)) {
      const bytes = Array.from(this.encoder.encode(m[0]), (b) => String.fromCharCode(b)).join("");
      for (const id of this._chunk(bytes)) {
        ids.push(id);
        tokenBytes.push(this._len(id));
      }
    }
    // byte offset -> char offset (UTF-16 index) at character starts
    const charAt = new Map();
    let pos = 0;
    let ci = 0;
    for (const ch of text) {
      charAt.set(pos, ci);
      pos += this.encoder.encode(ch).length;
      ci += ch.length;
    }
    charAt.set(pos, text.length);
    const starts = [];
    pos = 0;
    for (const n of tokenBytes) {
      const c = charAt.get(pos);
      if (c !== undefined && (starts.length === 0 || starts[starts.length - 1] !== c)) starts.push(c);
      pos += n;
    }
    return { ids, starts };
  }

  _len(id) {
    if (!this._lens) {
      this._lens = new Map();
      for (const [tok, r] of this.ranks) this._lens.set(r, tok.length);
    }
    return this._lens.get(id);
  }
}

// Split text into display pieces from token start offsets.
export function pieces(text, starts) {
  const cuts = [...starts, text.length];
  const out = [];
  for (let i = 0; i < cuts.length - 1; i++) if (cuts[i + 1] > cuts[i]) out.push(text.slice(cuts[i], cuts[i + 1]));
  return out;
}

export function preSplit(text, pattern) {
  return Array.from(text.matchAll(toJsRegex(pattern)), (m) => m[0]);
}
