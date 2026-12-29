"""Read-only analysis of the post hoc split-copy control."""

import argparse
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

import analyze as a

PLANS = {"layer": (1, 1, 64), "delay": (1, 2, 64), "split": (2, 2, 64), "pair": (2, 2, 32)}
COMP = [
    ("layer", "delay"),
    ("delay", "split"),
    ("split", "pair"),
    ("delay", "pair"),
    ("layer", "pair"),
]


def scan(root, tag, seed):
    end, meta = a.verify_files(root, tag)
    assert meta["seed"] == seed
    path = root / tag
    expected = {
        (s, v, m, arm)
        for s, v, m, arm in product(range(6), (-1, 0, 4), (0, 1), PLANS)
        if v >= 0 or arm in ("split", "pair")
    }
    positions, assigned, checked = set(), set(), set()
    raw = defaultdict(list)
    geometry = defaultdict(list)
    for row in a.read(path / "geometry.csv"):
        s, r, k, b, n = map(int, row.values())
        assert r == 8 and n == 2 and 0 <= b <= 30
        if s != 999:
            geometry[s].append((k, b))
    assert set(geometry) == set(range(6))
    for x in geometry.values():
        assert [k for k, b in x] == list(range(0, 16, 2))
        assert sorted(b for k, b in x) == list(range(0, 24, 3))
    for i, row in enumerate(a.read(path / "timing.csv")):
        s, j, slot, v, m = (int(row[k]) for k in ("sweep", "trial", "slot", "v", "graph"))
        arm = row["arm"]
        key = s, v, m, arm
        assert key in expected and 0 <= j < 7 and 0 <= slot < 20
        assert tuple(int(row[k]) for k in ("pack", "f", "ops")) == PLANS[arm]
        assigned.add((key, j))
        positions.add((s, j, slot))
        obs = tuple(float(row[k]) for k in ("wall_us", "host_us", "event_us"))
        assert all(0 < x < math.inf for x in obs) and obs[0] >= obs[1]
        raw[key].append(obs)
    assert len(positions) == len(assigned) == i + 1 == 840 == end["timings"]
    for i, row in enumerate(a.read(path / "checks.csv")):
        s, v, m = (int(row[k]) for k in ("sweep", "v", "graph"))
        checked.add((s, v, m, row["arm"]))
        assert int(row["checked_bytes"]) == 67108864
        assert int(row["checked_floats"]) == (1048576 if v >= 0 else 0)
        assert 0 <= float(row["max_error_vs_v0"]) < 1e-5
    assert len(checked) == i + 1 == end["checks"] == 120 and checked == expected
    assert set(raw) == expected and all(len(x) == 7 for x in raw.values())
    return {key: tuple(median(y) for y in zip(*x)) for key, x in raw.items()}, meta


def evaluate(root, out):
    a1, m1 = scan(root, "split-a", 73693)
    a2, m2 = scan(root, "split-b", 29287)
    assert m1["sources"] == m2["sources"] and m1["gpu"] == m2["gpu"]
    assert a.load(root / "split-a/done.json")["utc"] < m2["utc"]
    rows = []
    for m, v in product((0, 1), (0, 4, -1)):

        def vec(arm, col=0):
            return [x[s, v, m, arm][col] for x in (a1, a2) for s in range(6)]

        for left, right in COMP:
            if v < 0 and (left, right) != ("split", "pair"):
                continue
            x, y = vec(left), vec(right)
            saving, wins, clear = a.ev(x, y)
            row = dict(
                mode=a.M[m],
                backend="copy" if v < 0 else "v" + str(v),
                before=left,
                after=right,
                before_us=a.fmt(median(x)),
                after_us=a.fmt(median(y)),
                delta_us=a.fmt(median(y) - median(x)),
                paired_delta_us=a.fmt(median(j - i for i, j in zip(x, y))),
                paired_ratio=a.fmt(median(i / j for i, j in zip(x, y))),
                saving_pct=a.fmt(saving),
                wins=wins,
                direction=clear - a.ev(y, x)[2],
                a_ratio=a.fmt(median(x[:6]) / median(y[:6])),
                b_ratio=a.fmt(median(x[6:]) / median(y[6:])),
            )
            for name, col in [("host", 1), ("event", 2)]:
                before, after = vec(left, col), vec(right, col)
                row[name + "_before_us"] = a.fmt(median(before))
                row[name + "_after_us"] = a.fmt(median(after))
                row[name + "_direction"] = a.ev(before, after)[2] - a.ev(after, before)[2]
            rows.append(row)
    out.mkdir(exist_ok=True, parents=True)
    a.write(out / "split.csv", rows)
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "raw")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()
    evaluate(args.root, args.out)
    print("Split control verified: 1680 timings and 240 validation records.")
