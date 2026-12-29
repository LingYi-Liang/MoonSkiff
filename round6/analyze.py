"""Verify dynamic trajectories and summarize paired seed medians. No GPU required."""

import argparse
import csv
import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
PHASES = {"A": range(2101, 2125), "B": range(2401, 2425)}
SEEDS = tuple(i for group in PHASES.values() for i in group)
SHAPES = ("packed", "perm", "spread")
CELLS = list(product(SHAPES, repeat=2))
MODES = ("graph", "eager")
LIVE = ("main", "pr77386", "wide", "full", "pack64")
ARMS = LIVE + ("known",)
CLOCKS = ("wall_us", "return_us", "build_us", "submit_us", "tail_us")
PROBES = ("resolve_us", "pack_interval_us", "readback_us", "batch_us")


def require(cond, info):
    if not cond:
        raise ValueError(info)


def consistent(lookup, key, value):
    require(lookup.setdefault(key, value) == value, (key, value))


def read_csv(p):
    with p.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def quantile95(xs):
    return sorted(xs)[math.ceil(len(xs) * 0.95) - 1]


def write(p, records, fields=None):
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or records[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in records:
            w.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})


def read(raw):
    sources = json.loads((raw / "pins.json").read_text())["sources"]
    require(sources["main.cu"][2] == "69494c043fd6d5d7fe146403a30a393ea1193ed2", "main")
    require(sources["pr.cu"][2] == "cb479f3d87ee2d02e31611f350956c0ae79c80ce", "candidate")
    require(sources["cuda_compat.h"][2] == "3be70a7afb459556bd2bb0810a2e1b3582ef6517", "compat")
    for line in (raw / "inputs.sha256").read_text().splitlines():
        h, name = line.split(None, 1)
        if name.startswith(("round5/", "round6/")):
            require(
                sha256((ROOT.parent / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == h, name
            )

    times, components, probes = defaultdict(list), defaultdict(list), defaultdict(list)
    maps, cell_order, method_order, ranges = {}, {}, {}, {}
    for label, group in PHASES.items():
        log = (raw / f"{label}.log").read_text()
        require(log.endswith("complete\n") and "ERROR" not in log, label)
        require(
            "0 1 31 32 64 65 2048" in log
            and re.search(r"stale-list negative control detected [1-9]\d* mismatches", log),
            label,
        )
        for j, i in enumerate(group, 1):
            require(
                f"seed={i} step_checks={3456 * j} final_state_checks={108 * j} records={3456 * j}\n" in log,
                i,
            )
        n = 0
        for row in read_csv(raw / f"{label}.csv"):
            i, c, t, order = (int(row[k]) for k in ("seed", "cell", "step", "order"))
            s, d, m, a = (row[k] for k in ("src", "dst", "mode", "arm"))
            require(
                i == group[n // 3456] and c == (n // 384) % 9 and order == (n // 32) % 12 and t == n % 32, n
            )
            require((s, d) in CELLS and m in MODES and a in ARMS, n)
            consistent(cell_order, (i, c), (s, d))
            consistent(method_order, (i, c, order), (m, a))
            consistent(maps, (i, "src", s), row["src_hash"])
            consistent(maps, (i, "dst", d), row["dst_hash"])
            count, miss, hits, size, nlist, nbytes = (
                int(row[k])
                for k in ("joint_runs", "miss_rows", "hits", "payload_bytes", "descriptors", "return_bytes")
            )
            require((miss, hits, size) == (1024, 64512, 1179648), row)
            require(32 <= count <= 1024 and (count == 32) == (s == d == "packed"), row)
            consistent(ranges, (s, d, i, t), count)
            require(nlist == (count if a in ("known", "full", "pack64") else 0), row)
            require(nbytes == {"pack64": 16512, "full": 524416}.get(a, 0), row)
            wall, *parts = (float(row[k]) for k in CLOCKS)
            require(wall > 0 and math.isfinite(wall) and min(parts) >= 0, row)
            if a in ("full", "pack64"):
                require(abs(wall - sum(parts)) <= 0.003 and parts[0] > 0, row)
            else:
                require(sum(parts) == 0, row)
            require(int(row["warm"]) == int(t < 4), row)
            n += 1
            if t >= 4:
                times[s, d, m, a, i].append(wall)
                for k, v in zip(CLOCKS[1:], parts):
                    if nbytes:
                        components[s, d, m, a, i, k].append(v)
        require(n == 82944, n)
        n = 0
        for row in read_csv(raw / f"{label}-probes.csv"):
            i, c, t = (int(row[k]) for k in ("seed", "cell", "step"))
            s, d, a = (row[k] for k in ("src", "dst", "arm"))
            require(i == group[n // 288] and c == (n // 32) % 9 and t == n % 32, n)
            require((s, d) == cell_order[i, c] and a == ("pack64" if t % 2 else "full"), n)
            n += 1
            if t >= 4:
                for k in PROBES:
                    value = float(row[k])
                    require(math.isfinite(value) and value >= 0, row)
                    probes[s, d, a, i, k].append(value)
        require(n == 6912, n)

    require(len(times) == 48 * 9 * 12 and all(len(v) == 28 for v in times.values()), "incomplete arms")
    require(len(maps) == 48 * 2 * 3 and len(ranges) == 48 * 9 * 32, "map coverage")
    require(len(probes) == 48 * 9 * 2 * 4 and all(len(v) == 14 for v in probes.values()), "probes")
    require(
        len(components) == 48 * 9 * 4 * 4 and all(len(v) == 28 for v in components.values()), "components"
    )
    for side in ("src", "dst"):
        require(len({maps[i, side, "perm"] for i in SEEDS}) == 48, "repeated seeds")
    return times, components, probes, ranges


def compare(x, y):
    result = {}
    for label, group in PHASES.items():
        savings = [100 * (1 - x[i] / y[i]) for i in group]
        result[label + "_pct"] = median(savings)
        result[label + "_wins"] = sum(z > 0 for z in savings)
    result["clear"] = int(all(result[k + "_wins"] >= 21 and result[k + "_pct"] >= 5 for k in PHASES))
    return result


def summarize(raw, out):
    times, components, probe, ranges = read(raw)
    out.mkdir(parents=True, exist_ok=True)
    latency, stages, pairs, choices, changes, by_seed, probed = [], [], [], [], [], [], []
    arms = ARMS + ("best_host",)
    pools = {
        **{f"main_vs_{a}": ("main", a) for a in arms[1:]},
        "device": LIVE[:3],
        "host": LIVE[3:],
        "live": LIVE,
    }
    for s, d in CELLS:
        nr = median(ranges[s, d, i, t] for i in SEEDS for t in range(4, 32))
        for a in ("full", "pack64"):
            row = dict(src=s, dst=d, arm=a)
            for k in PROBES:
                row[k] = median(median(probe[s, d, a, i, k]) for i in SEEDS)
            probed.append(row)
        for m in MODES:
            key = dict(src=s, dst=d, mode=m)
            values = {}
            for a in ARMS:
                xs = {i: median(times[s, d, m, a, i]) for i in SEEDS}
                values[a] = xs
                latency.append(
                    dict(
                        key,
                        arm=a,
                        entries=nr if a in ("full", "pack64", "known") else 0,
                        A_us=median(xs[i] for i in PHASES["A"]),
                        B_us=median(xs[i] for i in PHASES["B"]),
                        wall_us=median(xs.values()),
                        step_p95_us=quantile95([v for i in SEEDS for v in times[s, d, m, a, i]]),
                    )
                )
                for i in SEEDS:
                    by_seed.append(dict(key, seed=i, arm=a, wall_us=xs[i]))
                if a in ("full", "pack64"):
                    row = dict(key, arm=a)
                    for k in CLOCKS[1:]:
                        row[k] = median(median(components[s, d, m, a, i, k]) for i in SEEDS)
                    stages.append(row)
            values["best_host"] = {i: min(values["full"][i], values["pack64"][i]) for i in SEEDS}
            better = {}
            for a, b in product(arms, repeat=2):
                if a == b:
                    continue
                stats = compare(values[a], values[b])
                better[a, b] = stats["clear"]
                pairs.append(dict(key, first=a, second=b, **stats))
            for name, group in pools.items():
                wins = [a for a in group if all(better[a, b] for b in group if a != b)]
                require(len(wins) <= 1, name)
                choices.append(
                    dict(
                        key,
                        pool=name,
                        nominal=min(group, key=lambda a: median(values[a].values())),
                        clear=wins[0] if wins else "undecided",
                    )
                )
    totals = {}
    for m, name in product(MODES, pools):
        cells = {
            (row["src"], row["dst"]): row["clear"]
            for row in choices
            if row["mode"] == m and row["pool"] == name
        }
        require(len(cells) == 9, "winner coverage")
        nums = Counter(cells.values())
        n = 0
        for x, y in combinations(cells, 2):
            if x[0] != y[0] and x[1] != y[1]:
                continue
            if "undecided" in (cells[x], cells[y]):
                continue
            if cells[x] != cells[y]:
                n += 1
                changes.append(
                    dict(
                        mode=m,
                        pool=name,
                        src1=x[0],
                        dst1=x[1],
                        first=cells[x],
                        src2=y[0],
                        dst2=y[1],
                        second=cells[y],
                    )
                )
        totals[m + "/" + name] = dict(winners=dict(nums), reversals=n)
    write(out / "timing.csv", latency)
    write(out / "stages.csv", stages)
    write(out / "probes.csv", probed)
    write(out / "pairs.csv", pairs)
    write(out / "seeds.csv", by_seed)
    write(out / "choices.csv", choices)
    write(out / "reversals.csv", changes, "mode pool src1 dst1 first src2 dst2 second".split())
    (out / "summary.json").write_bytes((json.dumps(totals, indent=2, sort_keys=True) + "\n").encode())
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "raw")
    parser.add_argument("--out", type=Path, help="write tables here instead of verifying the archive")
    args = parser.parse_args()
    if args.out:
        for k, v in summarize(args.raw, args.out).items():
            print(k, v)
    else:
        with tempfile.TemporaryDirectory() as td:
            summarize(args.raw, Path(td))
            for path in Path(td).iterdir():
                require(path.read_bytes() == (ROOT / "results" / path.name).read_bytes(), path.name)
        print(
            "Round 6: 165,888 dynamic steps, 5,184 final states, 13,824 probe steps and all tables verified."
        )


if __name__ == "__main__":
    main()
