"""Offline audit of the fixed plan and the separately timed bridge. Standard library."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

base = Path(__file__).resolve().parents[1]
R = (1, 2, 3, 4, 6, 8, 12, 16)
Q = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)
F = (1, 2, 4, 8)
K = ("v0", "v4", "v4bf", "flashinfer")
M = ("eager", "graph")


def read(p):
    with p.open(newline="", encoding="utf8") as f:
        yield from csv.DictReader(f)


def write(p, rows):
    with p.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def load(f):
    return json.loads(f.read_bytes())


def fmt(n):
    return round(n, 6)


def verify_files(root, tag):
    d = root / tag
    end = load(d / "done.json")
    env = load(d / "env.json")
    for t, s in end["hashes"].items():
        assert sha(d / t) == s, (tag, t)
    for t, s in env["sources"].items():
        if not t.startswith(".build/"):
            assert sha(base / t) == s, t
    return end, env


def scan(root, tag):
    d = root / tag
    end, meta = verify_files(root, tag)
    assert meta["tag"] == tag and meta["backend"] == "fa2"
    assert (meta["sweeps"], meta["trials"], meta["r"], meta["q"]) == (6, 7, list(R), list(Q))
    geo = defaultdict(list)
    for t in read(base / "runs" / ("session-" + tag) / "geometry.csv"):
        s, r, a, b, n = map(int, t.values())
        if s != 999:
            geo[s, r].append((a, b, n))
    assert set(geo) == set(product(range(6), R))
    for (s, r), xx in geo.items():
        assert r == len(xx) and [j for a, b, n in xx for j in range(a, a + n)] == list(range(16))
        order = sorted((b, b + n) for a, b, n in xx)
        assert all(0 <= a < b <= 32 for a, b in order)
        assert all(b < c for (a, b), (c, d) in zip(order, order[1:]))
    expected = {("pipe", r, q, k, f, m) for r, q, k, f, m in product(R, Q, K, F, (0, 1))}
    expected.update(("calc", 1, q, k, 1, m) for q, k, m in product(Q, K, (0, 1)))
    expected.update(("copy", r, 0, "copy", 1, m) for r, m in product(R, (0, 1)))
    series = defaultdict(list)
    assigned = set()
    positions = set()
    for i, t in enumerate(read(d / "timing.csv")):
        s, r, q, f, m, n, j = (
            int(t[a]) for a in ("sweep", "r", "q", "f", "graph", "trial", "order")
        )
        k = t["backend"]
        kind = t["kind"]
        key = (kind, r, q, k, f, m)
        assert 0 <= s < 6 and 0 <= n < 7 and key in expected and i == int(t["id"])
        assert 0 <= j < dict(pipe=32, calc=8, copy=2)[kind]
        assert int(t["copies"]) == (0 if kind == "calc" else r * 8)
        assert int(t["bytes"]) == (0 if kind == "calc" else 67108864)
        x = tuple(float(t[h]) for h in ("wall_us", "event_us", "host_us"))
        assert all(math.isfinite(z) and z > 0 for z in x) and x[0] >= x[2]
        series[key, s].append(x)
        assigned.add((s, n, *key))
        positions.add((s, n, kind, q, r, j))
    assert end["timings"] == len(assigned) == len(positions) == i + 1 == len(expected) * 6 * 7
    del assigned, positions
    checked = set()
    errors = defaultdict(list)
    counts = Counter()
    numeric = defaultdict(set)
    for i, t in enumerate(read(d / "checks.csv")):
        s, r, q, f, m = (int(t[a]) for a in ("sweep", "r", "q", "f", "graph"))
        k = t["backend"]
        kind = t["kind"]
        key = kind, r, q, k, f, m
        assert 0 <= s < 6 and key in expected
        checked.add((s, key))
        assert int(t["outputs"]) == 8 * q * 16 * 128
        assert int(t["bytes"]) == (67108864 if kind == "copy" or (kind == "pipe" and q == 1) else 0)
        if k != "copy" and f == 1 and m == 0:
            diff = float(t["max_abs"])
            l2 = float(t["rel_l2"])
            ratio = float(t["bound_ratio"])
            assert (
                0 <= diff < 2.0e-5 if k in ("v0", "v4") else (0 <= ratio <= 1 and 0 <= l2 < 0.005)
            )
            counts[k] += int(t["old_violations"])
            errors[k].append(diff)
            numeric[k, q].add((diff, l2, ratio, int(t["old_violations"])))
    assert len(checked) == i + 1 == end["checks"] == 6 * len(expected)
    assert all(len(errors[k]) == 6 * len(Q) * (len(R) + 1) for k in K)
    assert set(numeric) == set(product(K, Q))
    assert all(len(x) == 1 for x in numeric.values())
    check128 = load(d / "numeric.json")
    assert set(check128) == set(K)
    for k, v in check128.items():
        assert v["numel"] == 2097152
        if k in ("v0", "v4"):
            assert v["max_abs"] < 2e-5
        else:
            assert v["bound_ratio"] <= 1 and v["rel_l2"] < 0.005
    vec = {k: [tuple(median(p) for p in zip(*series[k, s])) for s in range(6)] for k in expected}
    return vec, dict(
        gpu=meta["gpu"],
        torch=meta["torch"],
        flashinfer=meta["flashinfer"],
        n=end["timings"],
        checks=end["checks"],
        Q128=check128,
        peak_alloc_bytes=end["max_allocated"],
        max_abs_on_grid={k: max(errors[k]) for k in K},
        max_rel_l2_on_grid={k: max(next(iter(numeric[k, q]))[1] for q in Q) for k in K},
        absolute_only_failures_including_repeats=dict(counts),
        absolute_only_failures_by_query={
            k: {q: next(iter(numeric[k, q]))[3] for q in Q} for k in K
        },
        binary=meta["sources"][".build/kv-fixed.so"],
    )


def ev(x, y, single=False):
    # Positive saving iff the second arm is faster than the first.
    a, b = median(x), median(y)
    n = len(x)
    wins = sum(i > j for i, j in zip(x, y))
    same = single or all(median(x[k : k + n // 2]) > median(y[k : k + n // 2]) for k in [0, n // 2])
    return 100 * (1 - b / a), wins, int(same and a / b >= 1.03 and wins >= math.ceil(n * 5 / 6))


def rank(z):
    cost = {g: median(x) for g, x in z.items()}
    f, g = sorted(cost, key=cost.get)[:2]
    each = [ev(z[w], z[f]) for w in F if w != f]
    return (
        f,
        int(all(t[2] for t in each)),
        min(t[1] for t in each),
        fmt(100 * (cost[g] / cost[f] - 1)),
    )


def geommean(z):
    return math.exp(mean(math.log(v) for v in z))


def stats(d):
    def vector(m, r, q, k, f=1, col=0, kind="pipe"):
        return [x[col] for x in d[kind, r, q, k, f, m]]

    cells, cost, match, wins = [], [], [], {}
    for m, r, q, k in product((0, 1), R, Q, K):
        z = {f: vector(m, r, q, k, f) for f in F}
        w = {f: vector(m, r, q, k, f, 1) for f in F}
        top, ok, count, dist = rank(z)
        a, b, c = ev(z[8], z[1])
        row = dict(
            mode=M[m],
            r=r,
            q=q,
            backend=k,
            best=top,
            clear=ok,
            paired_min=count,
            gap_pct=dist,
            F1_regret_pct=fmt(100 * (median(z[1]) / median(z[top]) - 1)),
            earlier_vs_all_save_pct=fmt(a),
            early_wins=b,
            early_clear=c,
            event_best=rank(w)[0],
        )
        row["clear_against_f1"] = int(any(ev(z[1], z[g])[2] for g in F[1:]))
        for f in F:
            row[f"f{f}_wall_us"] = fmt(median(z[f]))
            row[f"f{f}_event_us"] = fmt(median(w[f]))
            row[f"f{f}_host_us"] = fmt(median(vector(m, r, q, k, f, 2)))
        cells.append(row)
        wins[m, r, q, k] = row
    for m, q in product((0, 1), Q):
        out = dict(mode=M[m], q=q)
        for k in K:
            x = vector(m, 1, q, k, 1, 1, "calc")
            y = vector(m, 1, q, k, 1, 0, "calc")
            out[k + "_event_us"] = fmt(median(x))
            out[k + "_wall_us"] = fmt(median(y))
        out["fi_vs_v4bf_event_speedup"] = fmt(out["v4bf_event_us"] / out["flashinfer_event_us"])
        left = vector(m, 1, q, "v4bf", 1, 1, "calc")
        right = vector(m, 1, q, "flashinfer", 1, 1, "calc")
        out["fi_event_clear"] = ev(left, right)[2]
        cost.append(out)
    for m, r, q in product((0, 1), R, Q):
        out = dict(mode=M[m], r=r, q=q)
        for x, y, name in [
            ("v0", "v4", "fp32"),
            ("v4bf", "flashinfer", "bf16"),
            ("v0", "flashinfer", "cross_precision"),
        ]:
            aa = wins[m, r, q, x]
            bb = wins[m, r, q, y]
            flip = aa["best"] != bb["best"]
            out[name + "_nominal"] = int(flip)
            out[name + "_strict"] = int(flip and aa["clear"] and bb["clear"])
            left = vector(m, r, q, x)
            right = vector(m, r, q, y)
            out[name + "_f1_ratio"] = fmt(median(left) / median(right))
            out[name + "_best_ratio"] = fmt(
                aa[f"f{aa['best']}_wall_us"] / bb[f"f{bb['best']}_wall_us"]
            )
            out[name + "_f1_right_win"] = ev(left, right)[2]
            out[name + "_f1_left_win"] = ev(right, left)[2]
        match.append(out)
    return cells, cost, match


def summarize(cells, cost, match):
    metrics = {}
    for mode in M:
        g = [x for x in match if x["mode"] == mode]
        a = [x for x in cost if x["mode"] == mode]
        metrics[mode] = {
            "gqa": {},
            "changes": {
                k: sum(x[k] for x in g) for k in g[0] if k.endswith(("_nominal", "_strict", "_win"))
            },
        }
        m = metrics[mode]
        m["fi_vs_v4bf_f1_geomean_speedup"] = fmt(geommean([x["bf16_f1_ratio"] for x in g]))
        m["fi_vs_v4bf_calc_event_geomean_speedup"] = fmt(
            geommean([x["fi_vs_v4bf_event_speedup"] for x in a])
        )
        for k in K:
            x = [z for z in cells if z["mode"] == mode and z["backend"] == k]
            m["gqa"][k] = dict(
                nominal=dict(Counter(z["best"] for z in x)),
                stable=dict(Counter(z["best"] for z in x if z["clear"])),
                F1_mean_loss_pct=fmt(mean(z["F1_regret_pct"] for z in x)),
                F1_worst_loss_pct=fmt(max(z["F1_regret_pct"] for z in x)),
                F1_clear_losses=sum(z["clear_against_f1"] for z in x),
                F1_over_F8_clear=sum(z["early_clear"] for z in x),
                F1_over_F8_median_saved_pct=fmt(median(z["earlier_vs_all_save_pct"] for z in x)),
            )
    return metrics


def bridge(root):
    end, env = verify_files(root, "bridge")
    arms = ((1, 1), (1, 2), (1, 4), (1, 8), (2, 2), (4, 4), (8, 8))
    grid = list(product((0, 1), (8, 16), (1, 32, 64, 96), (0, 4)))
    data = defaultdict(list)
    slots = set()
    trials = set()
    for i, t in enumerate(read(root / "bridge" / "timing.csv")):
        s, r, q, v, m, p, f, n, j, ops = (
            int(t[k])
            for k in ("sweep", "r", "q", "v", "graph", "pack", "f", "trial", "slot", "ops")
        )
        assert 0 <= s < 8 and 0 <= n < 7 and 0 <= j < 28
        assert (m, r, q, v) in grid and (p, f) in arms and ops == 8 * r // p
        x = float(t["wall_us"])
        y = float(t["event_us"])
        assert 0 < x < math.inf and 0 < y < math.inf
        data[m, r, q, v, p, f, s].append(x)
        slots.add((s, r, q, n, j))
        trials.add((s, r, q, n, m, v, p, f))
    assert i + 1 == len(slots) == len(trials) == end["timings"] == 12544 and end["checks"] == 1792
    assert len(data) == 1792 and all(len(x) == 7 for x in data.values())
    plan = defaultdict(list)
    for t in read(root / "bridge" / "geometry.csv"):
        s, r, k, b, n = map(int, t.values())
        if s != 999:
            plan[s, r].append((k, b, n))
    assert set(plan) == set(product(range(8), (8, 16)))
    for (s, r), x in plan.items():
        assert len(x) == r and sorted(j for k, b, n in x for j in range(k, k + n)) == list(
            range(16)
        )
        assert len({j for k, b, n in x for j in range(b, b + n)}) == 16
    rows = []
    for m, r, q, v in grid:

        def vec(p, f):
            return [median(data[m, r, q, v, p, f, s]) for s in range(8)]

        for g in F[1:]:
            a, b, c = vec(1, 1), vec(1, g), vec(g, g)
            x, y, z = map(median, (a, b, c))
            row = dict(
                mode=M[m],
                r=r,
                q=q,
                backend=f"v{v}",
                g=g,
                one_us=fmt(x),
                wait_us=fmt(y),
                pack_us=fmt(z),
                release_delta_us=fmt(y - x),
                packing_delta_us=fmt(z - y),
                combined_delta_us=fmt(z - x),
            )
            for name, lhs, rhs in [("release", a, b), ("packing", b, c), ("combined", a, c)]:
                gain, wins, win = ev(lhs, rhs, True)
                row[name + "_saved_pct"] = fmt(gain)
                row[name + "_paired_wins"] = wins
                row[name + "_direction"] = win - ev(rhs, lhs, True)[2]
            rows.append(row)
    return rows, dict(timings=end["timings"], checks=end["checks"], gpu=env["gpu"])


def analyze(root, out, include_bridge=True):
    if not __debug__:
        raise RuntimeError("Run without -O")
    a, ma = scan(root, "a")
    b, mb = scan(root, "b")
    for item in ("gpu", "torch", "flashinfer", "binary", "Q128"):
        assert ma[item] == mb[item], item
    d = {k: a[k] + b[k] for k in a}
    cells, cost, match = stats(d)
    copy = []
    for m, r in product((0, 1), R):
        x = d["copy", r, 0, "copy", 1, m]
        copy.append(
            dict(
                mode=M[m],
                r=r,
                copies=8 * r,
                wall_us=fmt(median(t[0] for t in x)),
                event_us=fmt(median(t[1] for t in x)),
                host_us=fmt(median(t[2] for t in x)),
            )
        )
    result = dict(a=ma, b=mb, aggregate=summarize(cells, cost, match))
    tables = dict(gates=cells, compute=cost, match=match, copy=copy)
    if include_bridge:
        tables["bridge"], result["bridge"] = bridge(root)
        assert result["bridge"]["gpu"] == ma["gpu"]
    out.mkdir(parents=True, exist_ok=True)
    for t, entries in tables.items():
        write(out / (t + ".csv"), entries)
    (out / "summary.json").write_bytes(
        (json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf8")
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=base / "round3/raw")
    p.add_argument("--out", type=Path, default=base / "round3/results")
    p.add_argument(
        "--no-bridge", action="store_true", help="Skip the optional native-schedule control."
    )
    x = p.parse_args()
    detail = analyze(x.root, x.out, not x.no_bridge)
    print("Reconstructed", detail["a"]["n"] + detail["b"]["n"], "primary timing samples.")
    for mode, r in detail["aggregate"].items():
        print(
            mode,
            "Clear changes: V0 to V4",
            r["changes"]["fp32_strict"],
            "V4-BF to FlashInfer",
            r["changes"]["bf16_strict"],
        )
