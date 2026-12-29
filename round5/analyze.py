"""Verify the paired design and reconstruct all Round 5 tables. Standard library only."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations, product
import json
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PAT = ("packed", "perm", "runs4", "pages", "random")
ARMS = ("main", "pr77386", "wide", "batch")
MODES = ("graph", "eager")

FIELDS = ("event_us", "wall_us")
POOLS = {"upstream": ARMS[:2], "device": ARMS[:3], "static": ARMS}
PAIRS = tuple(combinations(ARMS, 2))
for pair in PAIRS[1:]:
    POOLS["v_" + "_".join(pair)] = pair


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


@dataclass(frozen=True)
class Design:
    patterns: tuple
    methods: tuple
    series: dict
    passes: int

    @property
    def cells(self):
        return tuple(product(self.patterns, repeat=2))


GRID = Design(PAT, ARMS, {"A": range(101, 125), "B": range(401, 425)}, 3)
CONTROL = Design(PAT[:2], (*ARMS, "rows"), {"C": range(701, 725), "D": range(901, 925)}, 15)
REPEAT = Design(PAT, ARMS, {"E": range(1101, 1125), "F": range(1401, 1425)}, 3)


def verify_inputs(raw):
    for line in (raw / "inputs.sha256").read_text().splitlines():
        h, name = line.split(None, 1)
        # The executable is deliberately not distributed.
        if name.startswith("round5/"):
            data = (HERE.parent / name).read_bytes().replace(b"\r\n", b"\n")
            check(hashlib.sha256(data).hexdigest() == h, name)
    pins = json.loads((raw / "pins.json").read_text())
    check(pins["main"]["blob"] == "69494c043fd6d5d7fe146403a30a393ea1193ed2", "main blob")
    check(pins["pr"]["blob"] == "cb479f3d87ee2d02e31611f350956c0ae79c80ce", "PR blob")


def load(raw, design):
    n = len(design.cells)
    jobs = 2 * len(design.methods)
    nchecks = jobs * n
    verify_inputs(raw)
    seen, order, maps, cells, geom = set(), set(), {}, {}, {}
    values = defaultdict(list)
    for series, seeds in design.series.items():
        lines = (raw / (series + ".log")).read_text().strip().splitlines()
        check(lines[-1] == "complete", "incomplete campaign")
        for i, seed in enumerate(seeds, 1):
            check(
                lines[i]
                == f"seed={seed} cumulative_checks={nchecks * i} records={nchecks * design.passes * i}",
                "incomplete seed",
            )
        with (raw / (series + ".csv")).open(newline="") as f:
            for r in csv.DictReader(f):
                s, d, a, mode = (r[x] for x in ("src", "dst", "arm", "mode"))
                step, cell, p, o = (int(r[x]) for x in ("seed", "cell", "pass", "order"))
                check(
                    step in seeds and cell in range(n) and p in range(design.passes) and o in range(jobs), r
                )
                check((s, d) in design.cells and a in design.methods and mode in MODES, r)
                check(
                    tuple(int(r[x]) for x in ("bytes", "hits", "total", "reps"))
                    == (1179648, 64512, 65536, 16),
                    r,
                )
                key = step, s, d, mode, a, p
                check(key not in seen and (step, cell, p, o) not in order, r)
                seen.add(key)
                order.add((step, cell, p, o))
                check(cells.setdefault((step, cell), (s, d)) == (s, d), "cell mismatch")
                for side in ("src", "dst"):
                    k = step, side, r[side]
                    m = r[side + "_hash"], int(r[side + "_runs"])
                    check(maps.setdefault(k, m) == m, "changed opposite map")
                    known = {"packed": 32, "runs4": 256, "pages": 1024, "random": 1024}
                    check(m[1] == known.get(r[side], m[1]), "unexpected runs")
                runs = tuple(int(r[x + "_runs"]) for x in ("src", "dst", "joint"))
                check(max(runs[:2]) <= runs[-1] <= 1024, "invalid batch length")
                check(geom.setdefault((step, s, d), runs) == runs, r)
                for field in FIELDS:
                    us = float(r[field])
                    check(isfinite(us) and us > 0, "invalid latency")
                    values[field, mode, s, d, a, step].append(us)
    check(len(seen) == len(order) == 48 * nchecks * design.passes, "timing coverage")
    check(len(maps) == 48 * 2 * len(design.patterns) and len(geom) == 48 * n, "map coverage")
    check(all(len(v) == design.passes for v in values.values()), "incomplete block")
    return {k: median(v) for k, v in values.items()}, geom


def test_pair(x, y, series):
    stats = {}
    for label, seeds in series.items():
        s = [100 * (1 - x[i] / y[i]) for i in seeds]
        stats[label + "_savings_pct"] = median(s)
        stats[label + "_wins"] = sum(v > 0 for v in s)
    clear = all(stats[k + "_savings_pct"] >= 5 and stats[k + "_wins"] >= 21 for k in series)
    return clear, stats


def save(path, table, fields=None):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields or list(table[0]), lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})


def analyze(raw, out, design=GRID):
    measurements, geometry = load(raw, design)
    out.mkdir(exist_ok=True, parents=True)
    scores, pair_table, choices, flips, effects = [], [], {}, [], []
    summary = {}
    for metric, mode in product(FIELDS, MODES):
        desc = metric + "/" + mode
        plans = {}
        for s, d in design.cells:
            index = dict(metric=metric, mode=mode, src=s, dst=d)
            by_arm = {
                a: {
                    i: measurements[metric, mode, s, d, a, i]
                    for seeds in design.series.values()
                    for i in seeds
                }
                for a in design.methods
            }
            plans[s, d] = by_arm
            clear, us = {}, {}
            for a, xs in by_arm.items():
                us[a] = median(xs.values())
                row = dict(index, arm=a, pooled_us=us[a])
                for k, seeds in design.series.items():
                    row[k + "_us"] = median([xs[i] for i in seeds])
                for j, key in enumerate(("src_runs", "dst_runs", "joint_runs")):
                    row[key] = median([geometry[i, s, d][j] for i in xs])
                scores.append(row)
                for b in design.methods:
                    if a == b:
                        continue
                    clear[a, b], stats = test_pair(xs, by_arm[b], design.series)
                    pair_table.append(dict(index, first=a, second=b, **stats, clear=int(clear[a, b])))
            for pool, arms in POOLS.items():
                best = min(arms, key=us.get)
                wins = [a for a in arms if all(clear[a, b] for b in arms if a != b)]
                check(len(wins) <= 1, "two clear winners")
                choices[metric, mode, pool, s, d] = dict(
                    index, pool=pool, nominal=best, clear=wins[0] if wins else "undecided"
                )
        summary[desc] = {}
        for pool in POOLS:

            def choice(cell):
                return choices[metric, mode, pool, *cell]

            result = dict(
                clear_cells=dict(Counter(choice(c)["clear"] for c in design.cells)),
                nominal_cells=dict(Counter(choice(c)["nominal"] for c in design.cells)),
            )
            for axis in ("src", "dst"):
                results = Counter()
                for a, b in combinations(design.cells, 2):
                    unchanged = 1 if axis == "src" else 0
                    if a[unchanged] != b[unchanged]:
                        continue
                    x, y = choice(a), choice(b)
                    results["pairs"] += 1
                    if x["nominal"] != y["nominal"]:
                        results["nominal"] += 1
                    if "undecided" not in (x["clear"], y["clear"]):
                        results["decided_both"] += 1
                        if x["clear"] != y["clear"]:
                            results["reversal"] += 1
                            flips.append(
                                dict(
                                    metric=metric,
                                    mode=mode,
                                    pool=pool,
                                    axis=axis,
                                    src1=a[0],
                                    dst1=a[1],
                                    winner1=x["clear"],
                                    src2=b[0],
                                    dst2=b[1],
                                    winner2=y["clear"],
                                )
                            )
                check(
                    results["pairs"] == len(design.patterns) ** 2 * (len(design.patterns) - 1) // 2,
                    "bad contrast count",
                )
                result[axis] = {k: results[k] for k in ("pairs", "nominal", "decided_both", "reversal")}
            summary[desc][pool] = result
        for a, axis, fixed, (p, q) in product(
            design.methods, ("src", "dst"), design.patterns, combinations(design.patterns, 2)
        ):
            x, y = ((p, fixed), (q, fixed)) if axis == "src" else ((fixed, p), (fixed, q))
            first, second = plans[x][a], plans[y][a]
            good, stats = test_pair(first, second, design.series)
            inverse = test_pair(second, first, design.series)[0]
            effects.append(
                dict(
                    metric=metric,
                    mode=mode,
                    arm=a,
                    axis=axis,
                    fixed=fixed,
                    a=p,
                    b=q,
                    clear=p if good else (q if inverse else "undecided"),
                    **stats,
                )
            )
    save(out / "timing.csv", scores)
    save(out / "pairs.csv", pair_table)
    save(out / "choices.csv", list(choices.values()))
    save(out / "effects.csv", effects)
    save(out / "reversals.csv", flips, "metric mode pool axis src1 dst1 winner1 src2 dst2 winner2".split())
    (out / "summary.json").write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode())
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path)
    followup = ap.add_mutually_exclusive_group()
    followup.add_argument("--control", action="store_true", help="Analyze the follow-up C/D runs")
    followup.add_argument("--repeat", action="store_true", help="Analyze the repeat E/F runs")
    ap.add_argument("--out", type=Path, help="Generate tables instead of verifying the release")
    args = ap.parse_args()
    root, design = (HERE / "control", CONTROL) if args.control else (HERE, GRID)
    if args.repeat:
        root, design = HERE / "repeat", REPEAT
    raw = args.raw or root / "raw"
    if args.out:
        table = analyze(raw, args.out, design)
        for key, cols in table.items():
            for p in ("upstream", "device", "static"):
                row = cols[p]
                print(
                    key, p, row["clear_cells"], "reversals", row["src"]["reversal"], row["dst"]["reversal"]
                )
    else:
        with TemporaryDirectory() as temp:
            analyze(raw, Path(temp), design)
            for path in Path(temp).iterdir():
                check(path.read_bytes() == (root / "results" / path.name).read_bytes(), path.name)
        print(
            f"Round 5 {list(design.series)}: verified fixed workload, matched axes, counts and all tables."
        )


if __name__ == "__main__":
    main()
