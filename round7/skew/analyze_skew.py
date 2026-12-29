"""Recompute the skew robustness control from the two seed groups."""

import argparse
from collections import defaultdict
from itertools import permutations, product
from math import isfinite
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from analyze import compare, inputs, read, require, write, WORKS, METRICS  # noqa: E402

GROUPS = {"G": range(10101, 10125), "H": range(10401, 10425)}
CONFIGS = ("uniform", "balanced", "concentrated")
ARMS = ("main", "bound16", "bundle", "bundle16")


def analyze(raw, out):
    inputs(raw)
    paired = defaultdict(lambda: defaultdict(dict))
    observed = {}
    for label, seeds in GROUPS.items():
        log = (raw / label / "run.log").read_text()
        require(log.endswith("complete\n") and "ERROR" not in log, label)
        for j, i in enumerate(seeds, 1):
            require(f"seed={i} checks={180 * j}\n" in log, i)
        n = 0
        for r in read(raw / label / "samples.csv"):
            seed, rep, pos, steps = [int(r[k]) for k in ("seed", "pass", "order", "steps")]
            require((seed, rep, pos, steps) == (seeds[n // 180], n // 20 % 3, n % 20, 12), r)
            c, w, a = (r[k] for k in ("config", "work", "arm"))
            require(c in CONFIGS and w in WORKS and a in ARMS, r)
            answer = int(r["attn_hash"]), int(r["projection_hash"])
            require((answer[0] != 0) == (w not in ("idle", "gemm")), r)
            require((answer[1] != 0) == (w not in ("idle", "attn")), r)
            item = (r["input_hash"], answer)
            require(
                observed.setdefault((seed, c == "uniform", w), item) == item,
                "mismatched reordered output",
            )
            for m in METRICS:
                k = m, c, w, a
                t = float(r[m])
                require(isfinite(t) and t > 0 and rep not in paired[k][seed], r)
                paired[k][seed][rep] = t
            n += 1
        require(n == 4320, n)
    require(len(paired) == 120 and len(observed) == 480, "coverage")
    result = {}
    times = []
    for k, table in paired.items():
        m, c, w, a = k
        require(len(table) == 48 and all(len(v) == 3 for v in table.values()), k)
        r = result[k] = {i: median(v.values()) for i, v in table.items()}
        times.append(
            dict(
                metric=m,
                config=c,
                work=w,
                arm=a,
                median_us=median(r.values()),
                **{g + "_us": median(r[i] for i in seq) for g, seq in GROUPS.items()},
            )
        )
    pairs, order = [], []
    for m, w in product(METRICS, WORKS):
        for c in CONFIGS:
            for a, b in permutations(ARMS, 2):
                pairs.append(
                    dict(
                        metric=m,
                        config=c,
                        work=w,
                        first=a,
                        second=b,
                        **compare(result[m, c, w, a], result[m, c, w, b], GROUPS),
                    )
                )
        for a in ARMS:
            for c, d in permutations(CONFIGS[1:], 2):
                order.append(
                    dict(
                        metric=m,
                        arm=a,
                        work=w,
                        first=c,
                        second=d,
                        **compare(result[m, c, w, a], result[m, d, w, a], GROUPS),
                    )
                )
    out.mkdir(parents=True, exist_ok=True)
    write(out / "timing.csv", times)
    write(out / "pairs.csv", pairs)
    write(out / "order.csv", order)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "raw")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out:
        analyze(args.raw, args.out)
    else:
        with TemporaryDirectory() as td:
            analyze(args.raw, Path(td))
            for f in Path(td).iterdir():
                require(f.read_bytes() == (ROOT / "results" / f.name).read_bytes(), f.name)
        print(
            "Round 7 skew guard: 8,640 trajectories verified, canonical fingerprints match after reordering."
        )
