"""Rebuild overlap and gap diagnostics from actual CUPTI activity intervals."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from analyze import ROOT, inputs, variants, read, require, write

MOVES = {"base", "candidate", "wide", "bundle", "tile", "planner"}
COMPUTE = {"attention", "merge", "projection", "carry"}


def classify(n):
    for key, v in (
        ("hisparse_resolve_residency_kernel", "resolve"),
        ("base30hisparse_gather_compact", "base"),
        ("candidate30hisparse_gather_compact", "candidate"),
        ("4wide", "wide"),
        ("plan_tiles", "planner"),
        ("tile_copy", "tile"),
        ("bundle_rows", "bundle"),
        ("sparse_partial", "attention"),
        ("sparse_finish", "merge"),
        ("next_q", "carry"),
        ("gemm", "projection"),
        ("Gemm", "projection"),
        ("cutlass", "projection"),
    ):
        if key in n:
            return v
    raise ValueError(f"unknown kernel {n}")


def union(rr):
    out = []
    for a, b in sorted(rr):
        require(0 < a < b, "invalid interval")
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def length(rr):
    return sum(b - a for a, b in rr)


def step(group, work, arm, schedule):
    # Sort by GPU start time. The first two kernels are always the
    # resolver and the fixed leader, even when followers use the same symbol.
    require([r[0] for r in group[:2]] == ["resolve", "base"], group[:2])
    require(group[0][3:6] == (32, 1, 1024) and group[1][3:6] == (32, 2, 512), group[:2])
    req = Counter()
    if schedule != "alone":
        if arm == "tiles":
            req.update(planner=1, tile=3)
        elif arm.startswith("bundle"):
            req.update(bundle=1)
        else:
            req.update({{"pr77386": "candidate", "wide": "wide"}.get(arm, "base"): 3})
    if work in ("attn", "combined", "pipeline"):
        n = 4 if work == "pipeline" else 1
        req.update(attention=n, merge=n)
    if work in ("combined", "gemm", "pipeline"):
        req.update(projection=4 if work == "pipeline" else 1)
    if work == "pipeline":
        req.update(carry=3)
    rows = group[2:]
    require(Counter(v[0] for v in rows) == req, (arm, work, req, Counter(v[0] for v in rows)))
    for kind, _, _, x, y, block in rows:
        if kind in ("base", "candidate", "bundle"):
            require((x, y, block) == (8 if arm in ("bundle16", "bound16") else 32, 2, 512), "grid")
        elif kind == "wide":
            require((x, y, block) == (32, 8, 512), "wide")
        elif kind == "tile":
            require((x, y, block) == (32, 1, 256), "tile")
        elif kind == "planner":
            require((x, y, block) == (32, 1, 128), "planner")

    def spans(predicate):
        return union((r[1], r[2]) for r in rows if r[0] in predicate)

    copy = spans(MOVES)
    comp = spans(COMPUTE)
    both = length(copy) + length(comp) - length(union(copy + comp))
    leader = group[1][2]
    finish = max(r[2] for r in group)
    if schedule == "serial":
        require(both == 0 and copy[-1][1] <= comp[0][0], "serial overlap")
    if work == "pipeline":
        fills = [r[2] for r in rows if r[0] in MOVES - {"planner"}]
        if len(fills) == 1:
            fills *= 3
        consumers = [r[1] for r in rows if r[0] == "attention"]
        require(
            len(fills) == 3 and all(b <= a for b, a in zip([leader] + fills, consumers)),
            "premature consumer",
        )
    span = copy[-1][1] - copy[0][0] if copy else 0
    require(0 <= both <= min(length(copy), length(comp)), both)
    return dict(
        copy_us=length(copy) / 1000,
        compute_us=length(comp) / 1000,
        intersect_us=both / 1000,
        copy_overlap_pct=100 * both / length(copy) if copy else 0.0,
        copy_span_us=span / 1000,
        copy_gap_us=(span - length(copy)) / 1000,
        first_copy_wait_us=(copy[0][0] - leader) / 1000 if copy else 0.0,
        first_compute_wait_us=(comp[0][0] - leader) / 1000 if comp else 0.0,
        attn_us=length(spans({"attention", "merge"})) / 1000,
        gemm_us=length(spans({"projection"})) / 1000,
        follower_window_us=(finish - leader) / 1000,
        device_span_us=(finish - group[0][1]) / 1000,
    )


def analyze(raw, out):
    inputs(raw)
    aggregate = []
    for tag, seed in (("T", 4701), ("U", 4801)):
        folder = raw / tag
        log = (folder / "run.log").read_text()
        require("dropped=0 callback_error=0" in log and "windows=134 complete" in log, tag)
        names = {
            int(i): classify(name)
            for i, name in [
                line.split(" ", 1) for line in (folder / "kernels.txt").read_text().splitlines()
            ]
        }
        windows = defaultdict(list)
        for r in read(folder / "trace.csv"):
            require(int(r["seed"]) == seed and r["src"] == r["dst"], r)
            k = (r["src"], r["work"], r["arm"], r["schedule"])
            windows[k].append(
                (names[int(r["kernel"])], *(int(r[t]) for t in ("start_ns", "end_ns", "gx", "gy", "bx")))
            )
        require(set(windows) == {(p, *x) for p in ("packed", "spread") for x in variants()}, "windows")
        for (p, w, a, s), rows in windows.items():
            bounds = [i for i, v in enumerate(rows) if v[0] == "resolve"] + [len(rows)]
            require(len(bounds) == 29 and bounds[0] == 0, "28 steps per trace")
            items = [step(rows[i:j], w, a, s) for i, j in zip(bounds, bounds[1:])]
            aggregate.append(
                dict(
                    trace=tag,
                    pattern=p,
                    work=w,
                    arm=a,
                    schedule=s,
                    overlapping_steps=sum(x["intersect_us"] > 0 for x in items),
                    **{key: median(x[key] for x in items) for key in items[0]},
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "timeline.csv", aggregate)
    print("Trace: 268 windows, 7,504 steps verified.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--misses", type=int, choices=[8, 16, 64])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    root = ROOT if not args.misses else ROOT / "density" / f"m{args.misses}"
    raw = args.raw or root / "prof"
    if args.out:
        analyze(raw, args.out)
    else:
        with TemporaryDirectory() as td:
            analyze(raw, Path(td))
            path = Path(td) / "timeline.csv"
            require(path.read_bytes() == (root / "results" / path.name).read_bytes(), "timeline")


if __name__ == "__main__":
    main()
