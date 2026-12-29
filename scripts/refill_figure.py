"""Render the two README figures from the recorded CUPTI table using only Python."""

import argparse
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "round7/results/timeline.csv"
OUTPUT = ROOT / "docs"
CASES = (("main", "alone"), ("main", "parallel"), ("bundle16", "parallel"))


def observations():
    with SOURCE.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if (r["trace"], r["pattern"], r["work"]) == ("T", "packed", "attn")]
    for arm, schedule in CASES:
        row, = (r for r in rows if r["arm"] == arm and r["schedule"] == schedule)
        duration = float(row["attn_us"])
        overlap = float(row["copy_overlap_pct"]) if schedule == "parallel" else None
        if not 0 < duration <= 180 or (overlap is not None and not 0 <= overlap <= 100):
            raise ValueError("Check the graph scale and the source columns")
        yield duration, overlap


def skiff(x, y):
    # The emblem is decorative. All data marks are in the zero-based chart below.
    return f"""<g transform="translate({x} {y})">
  <path fill="#ffd580" d="M74 3a39 39 0 1 0 36 51A35 35 0 0 1 74 3Z"/>
  <path fill="#9af0dc" d="M43 75 79 33Q71 56 76 75Z"/>
  <path fill="#effff9" d="M82 26Q105 44 113 75L82 72Z"/>
  <path fill="#60ddc4" d="M30 79Q77 84 130 77L114 88H50Z"/>
  <path fill="none" stroke="#72dcd5" stroke-linecap="round" stroke-width="2"
    d="M4 92H53M59 92H94M106 92H145M33 98H84M97 98H119M65 104H102"/>
  <path fill="#f8e6bb" d="m119 8 2 6 6 2-6 2-2 6-2-6-6-2 6-2Z"/>
  <circle cx="20" cy="38" r="2" fill="#b3ddf7"/>
  <circle cx="101" cy="4" r="1.7" fill="#b3ddf7"/>
</g>"""


def render(zh, small):
    data = list(observations())
    delta = (data[1][0] / data[0][0] - 1) * 100
    pct = f"{data[1][1]:.1f}%"
    title = (f"回填重叠率 {pct}", f"Attention 耗时仍增加 {delta:.0f}%") if zh else (
        f"{pct} overlap.", f"Attention took {delta:.0f}% longer.")
    labels = ("仅前导层", "逐层回填 · 64 块", "合并回填 · 16 块") if zh else (
        "Leader only", "Per layer · 64 blocks", "Bundled · 16 blocks")
    clock, ratio = ("Attention 耗时", "回填重叠率") if zh else ("Attention time", "Refill overlap")
    w, h = (660, 596) if small else (1100, 414)
    ink, muted, grid = "#f4f9fd", "#b8cedd", "#2b4459"
    colors = ("#94b9e2", "#ffca75", "#59dec6")
    margin = 32 if small else 46
    parts = [f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">
<title id="title">{' '.join(title)}</title>
<desc id="desc">{' · '.join(f'{name} {t:.1f} µs' for name, (t, _) in zip(labels, data))}</desc>
<defs>
  <linearGradient id="sky" x2="1" y2="0.45">
    <stop stop-color="#0a1b2d"/><stop offset="1" stop-color="#10314a"/>
  </linearGradient>
</defs>
<rect width="{w}" height="{h}" rx="22" fill="url(#sky)"/>
<g font-family="Arial, Helvetica, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif">"""]

    def text(x, y, content, size, fill=ink, weight=400, align="start"):
        parts.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" '
                     f'font-weight="{weight}" text-anchor="{align}">{escape(content)}</text>')

    def line(x1, y1, x2, y2):
        parts.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{grid}" stroke-width="1.5"/>')

    parts.append(skiff(w - (174 if small else 208), 24 if small else 18))
    text(margin, 44, "RTX 5070 Ti   ·   CUPTI   /   T", 21 if small else 19, colors[2], 700)
    if small:
        text(margin, 103, title[0], 44, colors[1], 700)
        text(margin, 160, title[1], 39, ink, 700)
    else:
        sep = "，" if zh else " "
        parts.append(f'<text x="{margin}" y="103" font-size="{39 if zh else 41}" '
                     'textLength="813" lengthAdjust="spacingAndGlyphs" font-weight="700">'
                     f'<tspan fill="{colors[1]}">{title[0]}{sep}</tspan>'
                     f'<tspan fill="{ink}">{title[1]}</tspan></text>')
    line(margin, 191 if small else 140, w - margin, 191 if small else 140)
    first, gap, bar_x, span, bar_h = (322, 105, 32, 440, 19) if small else (227, 63, 298, 458, 22)
    value_x = 625 if small else 874
    if small:
        text(margin, 234, clock + " (µs)", 23, muted)
        text(w - margin, 234, ratio, 23, muted, align="end")
    else:
        text(margin, 181, "回填策略" if zh else "Refill strategy", 21, muted)
        text(bar_x, 181, clock + " (µs)", 21, muted)
        text(w - margin, 181, ratio, 21, muted, align="end")
        for tick in (0, 60, 120, 180):
            x = bar_x + round(span * tick / 180, 1)
            line(x, 202, x, 373)
            text(x, 397, str(tick), 18, muted, align="middle")
    for ix, ((duration, overlap), label, color) in enumerate(zip(data, labels, colors)):
        y = first + ix * gap
        name_y = y - 35 if small else y + 8
        text(margin, name_y, label, 28 if small else 22, ink, 500)
        text(w - margin, name_y, "—" if overlap is None else f"{overlap:.1f}%",
             28 if small else 24, color if overlap else muted, 700, "end")
        width = round(span * duration / 180, 2)
        if small:
            parts.append(f'<rect x="{bar_x}" y="{y-9}" width="{span}" height="19" rx="5" fill="{grid}"/>')
        parts.append(f'<rect x="{bar_x}" y="{y-bar_h//2}" width="{width}" height="{bar_h}" rx="5" fill="{color}"/>')
        text(value_x, y + 9, f"{duration:.1f} µs", 28 if small else 23, ink, 700, "end")
    parts.append("</g>\n</svg>\n")
    return "\n".join(parts).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    if not args.check:
        OUTPUT.mkdir(exist_ok=True)
    for lang in ("en", "zh"):
        for variant in ("wide", "compact"):
            path = OUTPUT / f"refill-{lang}-{variant}.svg"
            content = render(lang == "zh", variant == "compact")
            if args.check:
                if not path.is_file() or path.read_bytes() != content:
                    raise SystemExit(f"Stale {path.name}. Run python scripts/refill_figure.py")
            else:
                path.write_bytes(content)
    print("README figures verified." if args.check else "README figures written.")


if __name__ == "__main__":
    main()
