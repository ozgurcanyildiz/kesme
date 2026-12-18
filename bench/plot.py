"""Render docs/tokens-per-word.svg from bench/results/results.json (no plotting dependencies).

Static SVG for the README: GitHub serves it as an image, so there is no hover layer; every bar
carries its value and the full numbers are in the table next to it. Light/dark via a media query.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIGHLIGHT = "kesme-tr-32k"


def main() -> None:
    data = json.loads((ROOT / "bench/results/results.json").read_text(encoding="utf-8"))
    rows = sorted(data["turkish"], key=lambda r: r["tokens_per_word"])
    label_w, bar_max, row_h, bar_h, top = 300, 380, 28, 18, 56
    vmax = max(r["tokens_per_word"] for r in rows) * 1.05
    width = label_w + bar_max + 70
    height = top + row_h * len(rows) + 40

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
        'aria-label="Tokens per word on Turkish text, lower is better">',
        "<style>",
        ".bg{fill:#ffffff}.t1{fill:#191919}.t2{fill:#666666}.bar{fill:#c4c4c4}.hi{fill:#257de0}.axis{stroke:#d9d9d9}",
        "@media (prefers-color-scheme: dark){.bg{fill:#191919}.t1{fill:#efefef}.t2{fill:#9c9c9c}"
        ".bar{fill:#4a4a4a}.hi{fill:#338ced}.axis{stroke:#383838}}",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="8"/>',
        '<text class="t1" x="16" y="26" font-size="16" font-weight="600">Tokens per word on Turkish text</text>',
        '<text class="t2" x="16" y="44" font-size="12">FineWeb-2 tur_Latn test split, 2,000 documents · '
        "lower = more text per context window</text>",
    ]
    x0 = label_w
    for i, r in enumerate(rows):
        y = top + i * row_h
        w = bar_max * r["tokens_per_word"] / vmax
        cls = "hi" if r["tokenizer"] == HIGHLIGHT else "bar"
        weight = ' font-weight="600"' if cls == "hi" else ""
        name = escape(f"{r['tokenizer']}  ({r['vocab'] // 1000}k)")
        out.append(
            f'<text class="t1" x="{x0 - 10}" y="{y + 13}" font-size="12" text-anchor="end"{weight}>{name}</text>'
        )
        # bar anchored at the baseline, 4px rounded data end only
        path = f"M{x0},{y} h{w - 4:.1f} a4,4 0 0 1 4,4 v{bar_h - 8} a4,4 0 0 1 -4,4 h-{w - 4:.1f} z"
        out.append(f'<path class="{cls}" d="{path}"/>')
        value = f"{r['tokens_per_word']:.2f}"
        out.append(f'<text class="t1" x="{x0 + w + 6:.1f}" y="{y + 13}" font-size="12"{weight}>{value}</text>')
    yb = top + row_h * len(rows) - (row_h - bar_h)
    out.append(f'<line class="axis" x1="{x0}" y1="{top - 4}" x2="{x0}" y2="{yb + 4}" stroke-width="1"/>')
    out.append(
        f'<text class="t2" x="{x0}" y="{height - 14}" font-size="11">'
        "Vocabulary size in parentheses. kesme-tr-32k highlighted.</text>"
    )
    out.append("</svg>")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/tokens-per-word.svg").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
