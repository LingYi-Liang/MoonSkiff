"""Verify the paired design and reconstruct all Round 5 tables. Standard library only."""
import argparse
from collections import Counter, defaultdict
import csv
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
CELLS = tuple(product(PAT, repeat=2))
SEEDS = {"A": range(101, 125), "B": range(401, 425)}
FIELDS = ("event_us", "wall_us")
POOLS = {"upstream": ARMS[:2], "device": ARMS[:3], "static": ARMS}
PAIRS = tuple(combinations(ARMS, 2))
for pair in PAIRS[1:]:
    POOLS["v_" + "_".join(pair)] = pair


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def load(raw):
    verify_inputs(raw)
    seen, order, maps, cells, geom = set(), set(), {}, {}, {}
    values = defaultdict(list)
    for series, seeds in SEEDS.items():
        lines = (raw / (series + ".log")).read_text().strip().splitlines()
        check(lines[-1] == "complete", "incomplete campaign")
        for i, seed in enumerate(seeds, 1):
            check(lines[i] == f"seed={seed} cumulative_checks={200*i} records={600*i}", "incomplete seed")
        with (raw / (series + ".csv")).open(newline="") as f:
            for r in csv.DictReader(f):
                s, d, a, mode = (r[x] for x in ("src", "dst", "arm", "mode"))
                step, cell, p, o = (int(r[x]) for x in ("seed", "cell", "pass", "order"))
                check(step in seeds and cell in range(25) and p in range(3) and o in range(8), r)
                check((s, d) in CELLS and a in ARMS and mode in MODES, r)
                check(tuple(int(r[x]) for x in ("bytes", "hits", "total", "reps"))
                      == (1179648, 64512, 65536, 16), r)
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
    check(len(seen) == len(order) == 28800 and len(maps) == 480 and len(geom) == 1200, "coverage")
    check(all(len(v) == 3 for v in values.values()), "incomplete block")
    return {k: median(v) for k, v in values.items()}, geom


def test_pair(x, y):
    stats = {}
    for label, seeds in SEEDS.items():
        s = [100 * (1 - x[i] / y[i]) for i in seeds]
        stats[label + "_savings_pct"] = median(s)
        stats[label + "_wins"] = sum(v > 0 for v in s)
    clear = all(stats[k + "_savings_pct"] >= 5 and stats[k + "_wins"] >= 21 for k in SEEDS)
    return clear, stats


def save(path, table, fields=None):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields or list(table[0]), lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})


def analyze(raw, out):
    measurements, geometry = load(raw)
    out.mkdir(exist_ok=True, parents=True)
    scores, pair_table, choices, flips, effects = [], [], {}, [], []
    summary = {}
    for metric, mode in product(FIELDS, MODES):
        desc = metric + "/" + mode
        plans = {}
        for s, d in CELLS:
            index = dict(metric=metric, mode=mode, src=s, dst=d)
            by_arm = {a: {i: measurements[metric, mode, s, d, a, i]
                          for seeds in SEEDS.values() for i in seeds} for a in ARMS}
            plans[s, d] = by_arm
            clear, us = {}, {}
            for a, xs in by_arm.items():
                us[a] = median(xs.values())
                row = dict(index, arm=a, pooled_us=us[a])
                for k, seeds in SEEDS.items():
                    row[k + "_us"] = median([xs[i] for i in seeds])
                for j, key in enumerate(("src_runs", "dst_runs", "joint_runs")):
                    row[key] = median([geometry[i, s, d][j] for i in xs])
                scores.append(row)
                for b in ARMS:
                    if a == b:
                        continue
                    clear[a, b], stats = test_pair(xs, by_arm[b])
                    pair_table.append(dict(index, first=a, second=b, **stats, clear=int(clear[a, b])))
            for pool, arms in POOLS.items():
                best = min(arms, key=us.get)
                wins = [a for a in arms if all(clear[a,b] for b in arms if a != b)]
                check(len(wins) <= 1, "two clear winners")
                choices[metric, mode, pool, s, d] = dict(index, pool=pool, nominal=best,
                                                       clear=wins[0] if wins else "undecided")
        summary[desc] = {}
        for pool in POOLS:
            def choice(cell):
                return choices[metric, mode, pool, *cell]
            result = dict(clear_cells=dict(Counter(choice(c)["clear"] for c in CELLS)),
                          nominal_cells=dict(Counter(choice(c)["nominal"] for c in CELLS)))
            for axis in ("src", "dst"):
                results = Counter()
                for a, b in combinations(CELLS, 2):
                    if a[axis == "src"] != b[axis == "src"]:
                        continue
                    x, y = choice(a), choice(b)
                    results["pairs"] += 1
                    if x["nominal"] != y["nominal"]:
                        results["nominal"] += 1
                    if "undecided" not in (x["clear"], y["clear"]):
                        results["decided_both"] += 1
                        if x["clear"] != y["clear"]:
                            results["reversal"] += 1
                            flips.append(dict(metric=metric, mode=mode, pool=pool, axis=axis,
                                              src1=a[0], dst1=a[1], winner1=x["clear"],
                                              src2=b[0], dst2=b[1], winner2=y["clear"]))
                check(results["pairs"] == 50, "bad contrast count")
                result[axis] = {k: results[k] for k in ("pairs", "nominal", "decided_both", "reversal")}
            summary[desc][pool] = result
        for a, axis, fixed, (p,q) in product(ARMS, ("src", "dst"), PAT, combinations(PAT, 2)):
            x,y = ((p,fixed),(q,fixed)) if axis=="src" else ((fixed,p),(fixed,q))
            first, second = plans[x][a], plans[y][a]
            good, stats = test_pair(first, second)
            inverse = test_pair(second, first)[0]
            effects.append(dict(metric=metric, mode=mode, arm=a, axis=axis, fixed=fixed,
                                a=p, b=q, clear=p if good else (q if inverse else "undecided"), **stats))
    save(out/"timing.csv", scores)
    save(out/"pairs.csv", pair_table)
    save(out/"choices.csv", list(choices.values()))
    save(out/"effects.csv", effects)
    save(out/"reversals.csv", flips, "metric mode pool axis src1 dst1 winner1 src2 dst2 winner2".split())
    (out/"summary.json").write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode())
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=HERE / "raw")
    ap.add_argument("--out", type=Path, help="Generate tables instead of verifying the release")
    args = ap.parse_args()
    if args.out:
        table = analyze(args.raw, args.out)
        for key, cols in table.items():
            for p in ("upstream","device","static"):
                row = cols[p]
                print(key,p,row["clear_cells"],"reversals",row["src"]["reversal"],row["dst"]["reversal"])
    else:
        with TemporaryDirectory() as temp:
            analyze(args.raw, Path(temp))
            for path in Path(temp).iterdir():
                check(path.read_bytes() == (HERE/"results"/path.name).read_bytes(), path.name)
        print("Round 5: verified fixed workload, matched axes, 28,800 timings, 9,600 checks and all tables.")


if __name__ == "__main__":
    main()
