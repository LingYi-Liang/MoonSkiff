"""Verify C/D and compare per-seed wall and CUDA-event throughput."""

import argparse
import itertools
import math
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from analyze import consistent, read_csv, require, write  # noqa: E402

GROUPS = {"C": range(2701, 2725), "D": range(3001, 3025)}
SETS = (("packed", "packed"), ("packed", "perm"), ("perm", "packed"))
ARMS = ("main", "pr77386", "full", "pack64", "known", "split", "mirror")


def results(raw, out):
    data, axes, order = {}, {}, {}
    for line in (raw / "inputs.sha256").read_text().splitlines():
        h, path = line.split(None, 1)
        if path.startswith(("round5/", "round6/")):
            require(
                sha256((ROOT.parents[1] / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == h, path
            )
    for label, seeds in GROUPS.items():
        log = (raw / f"{label}.log").read_text()
        require(log.endswith("complete\n") and "ERROR" not in log, label)
        for j, seed in enumerate(seeds, 1):
            require(f"seed={seed} final_state_checks={42 * j}\n" in log, seed)
        for j, row in enumerate(read_csv(raw / f"{label}.csv")):
            i, c, p = (int(row[k]) for k in ("seed", "cell", "order"))
            s, d, m, a = (row[k] for k in ("src", "dst", "mode", "arm"))
            require((i, c, p) == (seeds[j // 42], j // 14 % 3, j % 14) and row["steps"] == "28", row)
            require((s, d) in SETS and a in ARMS and m in ("graph", "eager"), row)
            consistent(order, (i, c), (s, d))
            for k in ("src", "dst"):
                consistent(axes, (i, k, row[k]), row[k + "_hash"])
            for metric in ("wall_us", "event_us"):
                value = float(row[metric])
                key = i, s, d, m, a, metric
                require(value > 0 and math.isfinite(value) and key not in data, key)
                data[key] = value
    require(len(data) == 4032 and len(axes) == 192, "incomplete chain")
    timings, pairs = [], []
    for (s, d), m, metric in itertools.product(SETS, ("graph", "eager"), ("wall_us", "event_us")):
        key = dict(src=s, dst=d, mode=m, metric=metric)
        byarm = {a: {i: data[i, s, d, m, a, metric] for idx in GROUPS.values() for i in idx} for a in ARMS}
        for a, v in byarm.items():
            t = {k + "_us": median(v[i] for i in idx) for k, idx in GROUPS.items()}
            timings.append(dict(key, arm=a, pooled_us=median(v.values()), **t))
        byarm["best_host"] = {i: min(byarm["pack64"][i], byarm["full"][i]) for i in byarm["main"]}
        for a, b in itertools.permutations(byarm, 2):
            row = dict(key, first=a, second=b)
            for k, idx in GROUPS.items():
                xs = [100 * (1 - byarm[a][i] / byarm[b][i]) for i in idx]
                row[k + "_pct"] = median(xs)
                row[k + "_wins"] = sum(t > 0 for t in xs)
            row["clear"] = int(all(row[k + "_pct"] >= 5 and row[k + "_wins"] >= 21 for k in GROUPS))
            pairs.append(row)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "timing.csv", timings)
    write(out / "pairs.csv", pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "raw")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        results(args.raw, args.out)
    else:
        with tempfile.TemporaryDirectory() as temp:
            results(args.raw, Path(temp))
            for p in Path(temp).iterdir():
                require(p.read_bytes() == (ROOT / "results" / p.name).read_bytes(), p.name)
        print("Round 6 C/D: verified 2,016 chain timings and final-state checks.")


if __name__ == "__main__":
    main()
