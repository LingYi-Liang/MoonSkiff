"""Verify GPU-only reuse, summarize paired latency, and flag winner changes."""

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
ARMS = ("main", "pr77386", "bound16", "wide", "tiles", "bundle", "bundle16")
CELLS = (("packed", "packed"), ("perm", "packed"), ("packed", "perm"), ("spread", "spread"))
WORKS = ("idle", "attn", "gemm", "combined", "pipeline")
GROUPS = {"A": range(4101, 4125), "B": range(4401, 4425)}
REPEAT = {"C": range(5101, 5125), "D": range(5401, 5425)}
METRICS = ("wall_us", "event_us")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def write(path, rows, fields=None):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.12g}" if isinstance(v, float) else v for k, v in r.items()})


def inputs(raw):
    for line in (raw / "inputs.sha256").read_text().splitlines():
        h, name = line.split(None, 1)
        if name.startswith("round"):
            require(
                sha256((ROOT.parent / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == h, name
            )
    pins = json.loads((raw / "pins.json").read_text())
    require(pins["sources"]["main.cu"][2] == "69494c043fd6d5d7fe146403a30a393ea1193ed2", "kernel source")
    require(
        pins["sources"]["pr.cu"][2] == "cb479f3d87ee2d02e31611f350956c0ae79c80ce", "alternative source"
    )
    require(
        pins["sources"]["cuda_compat.h"][2] == "3be70a7afb459556bd2bb0810a2e1b3582ef6517",
        "compatibility macros",
    )


def variants():
    for a in ARMS:
        yield "idle", a, "parallel"
        for w in WORKS[1:]:
            yield w, a, "parallel"
            yield w, a, "serial"
    for w in WORKS[:-1]:
        yield w, "main", "alone"


def load(raw, groups, misses=32):
    inputs(raw)
    data = defaultdict(dict)
    axes, outputs, cells = {}, {}, {}
    checks = []
    keys = set(variants())
    for label, group in groups.items():
        root = raw / label
        log = (root / "run.log").read_text()
        require(log.endswith("complete\n") and "ERROR" not in log, label)
        require("linked_step_comparisons=224" in log, label)
        nbad = int(log.split("negative_stale_words=")[1].split()[0])
        require(0 < nbad <= 32 * misses * 288, "negative control")
        for j, i in enumerate(group, 1):
            require(f"seed={i} trajectories={268 * j}\n" in log, i)
        numeric = list(read(root / "numeric.csv"))
        require(len(numeric) == 10, label)
        require(
            {(r["work"], int(r["step"]), int(r["layer"])) for r in numeric}
            == {
                (w, t, layer)
                for w, t in product(("gemm", "pipeline"), (0, 31))
                for layer in range(4 if w == "pipeline" else 1)
            },
            label,
        )
        for r in numeric:
            require(int(r["step"]) == int(r["request"]), r)
            require(0 <= float(r["attn_max_abs"]) < 0.0025 and 0 <= float(r["attn_rel_l2"]) < 0.005, r)
            require(0 <= float(r["gemm_max_abs"]) <= 0.0002, r)
        checks.append(
            dict(
                series=label,
                stale_words=nbad,
                **{
                    key: max(float(r[key]) for r in numeric)
                    for key in ("attn_max_abs", "attn_rel_l2", "gemm_max_abs")
                },
            )
        )
        n = 0
        for r in read(root / "samples.csv"):
            i, cell, pos, steps = (int(r[k]) for k in ("seed", "cell", "order", "steps"))
            s, d, w, a, sch = (r[k] for k in ("src", "dst", "work", "arm", "schedule"))
            require((i, cell, pos, steps) == (group[n // 268], (n // 67) % 4, n % 67, 28), n)
            require((s, d) in CELLS and (w, a, sch) in keys, r)
            require(cells.setdefault((i, cell), (s, d)) == (s, d), r)
            for key, pat in (("source_hash", s), ("target_hash", d)):
                require(axes.setdefault((i, key, pat), r[key]) == r[key], "changed map")
            ans = (int(r["attention_hash"]), int(r["projection_hash"]))
            require((ans[0] != 0) == (w not in ("idle", "gemm")), r)
            require((ans[1] != 0) == (w not in ("idle", "attn")), r)
            require(outputs.setdefault((i, s, d, w), ans) == ans, "mismatched compute output")
            for metric in METRICS:
                v = float(r[metric])
                target = data[metric, s, d, w, a, sch]
                require(i not in target and isfinite(v) and v > 0, r)
                target[i] = v
            n += 1
        require(n == 24 * 268, n)
    seeds = sum(map(len, groups.values()))
    require(len(data) == 2 * 4 * 67 and all(len(x) == seeds for x in data.values()), "incomplete matrix")
    require(len(axes) == seeds * 6, "map coverage")
    require(len(outputs) == seeds * 4 * 5, "output coverage")
    for i in {x for g in groups.values() for x in g}:
        for w in WORKS:
            # Reordering the destination leaves the logical feed unchanged.
            require(outputs[i, "packed", "packed", w] == outputs[i, "packed", "perm", w], (i, w))
    return data, checks


def compare(x, y, groups):
    result = {}
    for label, group in groups.items():
        diff = [100 * (1 - x[i] / y[i]) for i in group]
        result[label + "_savings_pct"] = median(diff)
        result[label + "_wins"] = sum(v > 0 for v in diff)
    result["clear"] = int(
        all(result[k + "_wins"] >= 21 and result[k + "_savings_pct"] >= 5 for k in groups)
    )
    return result


def analyze(raw, out, groups, misses=32):
    data, checks = load(raw, groups, misses)
    out.mkdir(exist_ok=True, parents=True)
    pairs, latencies, order, rank, flips = [], [], [], [], []
    winners = {}
    for metric, (s, d) in product(METRICS, CELLS):
        for w in WORKS:
            tag = dict(metric=metric, src=s, dst=d, work=w)
            byarm = {a: data[metric, s, d, w, a, "parallel"] for a in ARMS}
            for name, arm, schedule in variants():
                if name != w:
                    continue
                values = data[metric, s, d, w, arm, schedule]
                latencies.append(
                    dict(
                        tag,
                        arm=arm,
                        schedule=schedule,
                        median_us=median(values.values()),
                        **{k + "_us": median(values[i] for i in g) for k, g in groups.items()},
                    )
                )
            wins = {}
            for a, b in permutations(ARMS, 2):
                r = compare(byarm[a], byarm[b], groups)
                wins[a, b] = r["clear"]
                pairs.append(dict(tag, first=a, second=b, **r))
            if w != "idle":
                for a in ARMS:
                    par = byarm[a]
                    seq = data[metric, s, d, w, a, "serial"]
                    for method, x, y in (("parallel", par, seq), ("serial", seq, par)):
                        order.append(dict(tag, arm=a, first=method, **compare(x, y, groups)))
            for pool, subset in {
                "all": ARMS,
                **{a + "-" + b: (a, b) for a, b in combinations(ARMS, 2)},
            }.items():
                best = min(subset, key=lambda a: median(byarm[a].values()))
                clear = [a for a in subset if all(wins[a, b] for b in subset if b != a)]
                require(len(clear) <= 1, "non-unique winner")
                chosen = clear[0] if clear else "undecided"
                winners[metric, s, d, w, pool] = chosen
                rank.append(dict(tag, pool=pool, nominal=best, clear=chosen))
                if w != "idle":
                    before = winners[metric, s, d, "idle", pool]
                    if before != chosen and "undecided" not in {before, chosen}:
                        flips.append(dict(tag, pool=pool, idle_winner=before, loaded_winner=chosen))
    summary = {}
    for metric in METRICS:
        a = [p for p in rank if p["metric"] == metric]
        change = [p for p in flips if p["metric"] == metric]
        summary[metric] = {
            "all_method_winners": dict(Counter(r["clear"] for r in a if r["pool"] == "all")),
            "overall_flips": sum(r["pool"] == "all" for r in change),
            "pair_flips": sum(r["pool"] != "all" for r in change),
            "parallel_vs_serial": dict(
                Counter(r["first"] for r in order if r["metric"] == metric and r["clear"])
            ),
            "vs_main": {
                w: dict(
                    Counter(
                        p["first"]
                        for p in pairs
                        if p["metric"] == metric
                        and p["work"] == w
                        and p["second"] == "main"
                        and p["clear"]
                    )
                )
                for w in WORKS
            },
        }
    write(out / "validation.csv", checks)
    write(out / "timing.csv", latencies)
    write(out / "pairs.csv", pairs)
    write(out / "schedules.csv", order)
    write(out / "choices.csv", rank)
    write(out / "reversals.csv", flips, "metric src dst work pool idle_winner loaded_winner".split())
    (out / "summary.json").write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode())
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    variants_group = p.add_mutually_exclusive_group()
    variants_group.add_argument("--repeat", action="store_true")
    variants_group.add_argument("--misses", type=int, choices=[8, 16, 64])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    root, groups = (ROOT / "repeat", REPEAT) if args.repeat else (ROOT, GROUPS)
    if args.misses:
        first = 6101 + (8, 16, 64).index(args.misses) * 1000
        groups = {"E": range(first, first + 24), "F": range(first + 300, first + 324)}
        root = ROOT / "density" / f"m{args.misses}"
    raw = args.raw or root / "raw"
    if args.out:
        print(analyze(raw, args.out, groups, args.misses or 32))
    else:
        with TemporaryDirectory() as td:
            analyze(raw, Path(td), groups, args.misses or 32)
            for f in Path(td).iterdir():
                require(f.read_bytes() == (root / "results" / f.name).read_bytes(), f.name)
        print(
            "Round 7: verified 12,864 trajectories, 360,192 timed steps, output fingerprints and all comparisons."
        )


if __name__ == "__main__":
    main()
