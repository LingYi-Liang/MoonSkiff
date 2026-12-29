"""Regenerate the cross-device chart from the paired, unprofiled wall clocks."""
import argparse
import csv
from html import escape
from pathlib import Path

from refill_figure import skiff

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = ("RTX 5070 Ti", "Ascend 910B2")
RUNS = (1, 2, 4, 8, 12, 16)


def observations():
    path = ROOT / "ascend/results/batching.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {}
    for r in rows:
        machine, runs = r["platform"], int(r["r"])
        if (r["metric"], r["before"], r["after"]) != ("wall_us", "plain", "both"):
            raise ValueError("Unexpected comparison")
        value = float(r["saved_pct"])
        if not -5 <= value <= 20:
            raise ValueError("Review the plotted range")
        data[machine, runs] = (value, int(r["wins"]), int(r["decision"]))
    if len(data) != len(rows) or set(data) != {(m, n) for m in PLATFORMS for n in RUNS}:
        raise ValueError("Incomplete comparison")
    return data


def figure(data, zh, mobile):
    width, height = (660, 740) if mobile else (1100, 488)
    left, right = (92, 617) if mobile else (100, 708)
    top, bottom = (405, 639) if mobile else (176, 396)
    labels = ("#ffcb79", "#54dfc7")
    white, gray, line = "#f4f9fd", "#b8cfe1", "#31516b"
    margin = 34 if mobile else 46
    title = "批量搬运能省多少时间？" if zh else "Time saved by batching KV copies"
    desc = " · ".join(f"{m} {data[m, 16][0]:.2f}% ({data[m, 16][1]}/12)" for m in PLATFORMS)
    parts = [f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
<title id="title">{title}</title><desc id="desc">R = 16 · {desc}</desc>
<defs><linearGradient id="sea" x2="1" y2="0.6">
<stop stop-color="#081b30"/><stop offset="1" stop-color="#10344d"/>
</linearGradient></defs>
<rect width="{width}" height="{height}" rx="23" fill="url(#sea)"/>
<g font-family="Arial, Helvetica, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif">"""]

    def text(x, y, value, size, fill=gray, weight=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}" fill="{fill}">{escape(str(value))}</text>')

    def rule(x, y, a, b, fill=line):
        parts.append(f'<path d="M{x} {y}L{a} {b}" stroke="{fill}" stroke-width="1.5"/>')

    def ordinate(val):
        return round(top + (20-val) / 25 * (bottom-top), 2)

    parts.append(skiff(width - (181 if mobile else 202), 23))
    subtitle = "8 层  ·  每向 64 MiB  ·  含注意力计算" if zh else "8 layers  ·  64 MiB each way  ·  GQA"
    text(margin, 47, subtitle, 22 if mobile else 21, labels[1], 600)
    if mobile and not zh:
        text(margin, 103, "Time saved by", 43, white, 700)
        text(margin, 152, "batching KV copies", 43, white, 700)
    else:
        text(margin, 121 if mobile else 108, title, 39 if mobile else 44, white, 700)
    rule(margin, 180 if mobile else 140, width-margin, 180 if mobile else 140)
    if not mobile:
        rule(753, 169, 753, 452)
    for mark in (20, 15, 10, 5, 0, -5):
        y = ordinate(mark)
        text(left-21, y+7, f"{mark}%", 22 if mobile else 18, white if mark == 0 else gray, 500, "end")
        rule(left-7, y, right+7, y, "#7191a8" if mark == 0 else line)
    # Columns are discrete tested fragmentation levels, equally spaced.
    xs = [round(left+i*(right-left)/(len(RUNS)-1), 1) for i in range(len(RUNS))]
    for run, x in zip(RUNS, xs):
        text(x, bottom+32, run, 25 if mobile else 21, white, 600, "middle")
    caption = "每层连续段数 R" if zh else "Contiguous runs per layer (R)"
    text((left+right)/2, bottom+72, caption, 24 if mobile else 20, gray, 400, "middle")
    for i, name in enumerate(PLATFORMS):
        color = labels[i]
        points = [(x, ordinate(data[name, r][0])) for r, x in zip(RUNS, xs)]
        xy = " ".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="10 7"' if i else ""
        parts.append(f'<polyline points="{xy}" fill="none" stroke="{color}" stroke-width="4" '
                     f'stroke-linecap="round" stroke-linejoin="round"{dash}/>')
        for x, y in points:
            if i:
                parts.append(f'<rect x="{x-5.5}" y="{y-5.5}" width="11" height="11" '
                             f'fill="{color}" stroke="#0d2840" stroke-width="2"/>')
            else:
                parts.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{color}" '
                             'stroke="#0d2840" stroke-width="2"/>')
        x, y = (margin+i*304, 229) if mobile else (790, 190+i*151)
        val, wins, decision = data[name, 16]
        label = ("未决" if zh else "unclear") if not decision else ("达标" if zh else "clear")
        text(x, y, name, 28 if mobile else 24, color, 700)
        text(x-2, y+64, f"{val:.2f}%", 57, white, 700)
        detail = f"R=16 · {wins}/12 胜 · {label}" if zh else f"R=16 · {wins}/12 wins · {label}"
        text(x, y+102, detail, 23 if mobile else 20, gray)
    return ("\n".join(parts) + "\n</g>\n</svg>\n").encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    points = observations()
    for lang in ("zh", "en"):
        for size in ("wide", "compact"):
            path = ROOT / "docs" / f"batching-{lang}-{size}.svg"
            svg = figure(points, lang == "zh", size == "compact")
            if args.check:
                if path.read_bytes() != svg:
                    raise SystemExit(f"Stale {path.name}. Run python scripts/compare_figure.py")
            else:
                path.write_bytes(svg)
    print("Batching figures verified." if args.check else "Batching figures written.")
