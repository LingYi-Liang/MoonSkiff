"""Rebuild the Round 4 tables from CSV with Python 3.12, standard library only."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROUTES = ("layer", "cpu", "pitched", "gpu", "native")
MODES = ("eager", "graph")
GRID = (
    [(r, 64, 1) for r in (1, 4, 8, 16)]
    + [(8, q, 1) for q in (1, 32, 96)]
    + [(r, 64, 4) for r in (1, 8, 16)]
)
PHASES = ("save_us", "cpu_us", "reload_us", "first_us", "wall_us")
SIZE = 64 * 2**20
RUNS = 6
TRIALS = 7


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def write(path, data):
    with path.open("w", encoding="utf8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(data[0]))
        table.writeheader()
        table.writerows(data)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def get_ints(row, names):
    return tuple(int(row[k]) for k in names.split())


def key(row):
    s, r, q, h, m = get_ints(row, "sweep r q hits graph")
    return (s, r, q, h, m, row["route"])


def ingest(path, tag):
    folder = path / tag
    meta = read_json(folder / "env.json")
    done = read_json(folder / "done.json")
    assert meta["utc"] < done["utc"] and (meta["sweeps"], meta["trials"]) == (RUNS, TRIALS)
    assert meta["tag"] == tag and meta["seed"] == {"a": 61417, "b": 94747}[tag]
    assert set(done["files"]) == {"timing.csv", "checks.csv", "geometry.csv", "env.json"}
    for name, sha in done["files"].items():
        assert digest(folder / name) == sha, (name, tag)
    for name, sha in meta["sources"].items():
        if not name.startswith(".build/"):
            assert digest(ROOT / name) == sha, name
    assert not (folder / "STOP").exists()
    assert f"PASS {done['records']} {done['checks']}" in (path / f"{tag}.log").read_text(
        encoding="utf8"
    )
    tele = list(read(path / f"{tag}.gpu.csv"))
    assert len(tele) >= 2 and all(z["name"] == meta["gpu"] for z in tele)
    geometry = defaultdict(list)
    for row in read(folder / "geometry.csv"):
        s, r, t, u, n = map(int, row.values())
        if s == 999:
            continue
        geometry[s, r].append((t, u, n))
    assert set(geometry) == set(product(range(RUNS), (1, 4, 8, 16)))
    for (s, r), rows in geometry.items():
        assert len(rows) == r and all(n == 16 // r and 0 <= u < u + n <= 32 for t, u, n in rows)
        assert [i for t, u, n in rows for i in range(t, t + n)] == list(range(16))
        assert sorted(u for t, u, n in rows) == [i * (16 // r + 1) for i in range(r)]
    expected = {
        (s, r, q, h, m, p) for s, (r, q, h), m, p in product(range(RUNS), GRID, (0, 1), ROUTES)
    }
    checked = set()
    errors = defaultdict(list)
    for i, row in enumerate(read(folder / "checks.csv")):
        k = key(row)
        assert k in expected
        s, r, q, h, m, p = k
        assert get_ints(row, "device_bytes host_bytes reload_bytes outputs fp64_points") == (
            SIZE,
            SIZE,
            h * SIZE,
            h * 8 * q * 16 * 128,
            1536 if q == 1 else 3072,
        )
        err = float(row["baseline_max_abs"])
        assert 0 <= err < 2e-5
        errors[q].append(err)
        checked.add(k)
    assert checked == expected and i + 1 == len(checked) == done["checks"] == 600
    data = defaultdict(list)
    positions = set()
    paired = set()
    for i, row in enumerate(read(folder / "timing.csv")):
        idx, j, slot = get_ints(row, "id trial slot")
        k = key(row)
        assert i == idx and k in expected and 0 <= j < TRIALS and 0 <= slot < 10
        s, r, q, h, m, p = k
        assert get_ints(row, "d2h_calls h2d_calls") == (
            (4 if p in ("gpu", "native") else 8) * r,
            (8 if p == "layer" else 4) * r * h,
        )
        x = tuple(float(row[k]) for k in PHASES)
        save, cpu, reload, first, wall = x
        assert all(0 < z < math.inf for z in (save, reload, first, wall))
        assert (cpu > 0 if p == "cpu" else cpu == 0) and abs(save + cpu + reload - wall) <= 0.003
        assert first == reload if h == 1 else first < reload
        data[k].append(x)
        positions.add((s, r, q, h, j, slot))
        paired.add((k, j))
    assert len(positions) == len(paired) == i + 1 == done["records"] == 4200
    assert set(data) == expected and all(len(z) == TRIALS for z in data.values())
    records = {k: tuple(median(y) for y in zip(*samples)) for k, samples in data.items()}
    info = dict(
        gpu=meta["gpu"],
        driver=meta["driver"],
        start=meta["utc"],
        end=done["utc"],
        seed=meta["seed"],
        binary_sha256=meta["sources"][".build/kv-cycle"],
        checks=done["checks"],
        timings=done["records"],
        max_spot_error=max(max(x) for x in errors.values()),
        max_temp_c=max(float(t["temperature.gpu"]) for t in tele),
        min_free_mib=min(float(t["memory.free"]) for t in tele),
    )
    return records, info


def fmt(x):
    return round(x, 6)


def compare(a, b, each=RUNS):
    assert len(a) == len(b) == each * 2
    ratio = median(a) / median(b)
    ra = median(a[:each]) / median(b[:each])
    rb = median(a[each:]) / median(b[each:])
    wins = sum(x > y for x, y in zip(a, b))
    losses = sum(x < y for x, y in zip(a, b))
    pos = ratio >= 1.03 and min(ra, rb) > 1 and wins >= 10
    neg = 1 / ratio >= 1.03 and max(ra, rb) < 1 and losses >= 10
    return dict(
        before_us=fmt(median(a)),
        after_us=fmt(median(b)),
        saved_pct=fmt(100 * (1 - 1 / ratio)),
        saving_us=fmt(median(a) - median(b)),
        median_paired_saving_us=fmt(median(i - j for i, j in zip(a, b))),
        a_ratio=fmt(ra),
        b_ratio=fmt(rb),
        wins=wins,
        losses=losses,
        decision=int(pos) - int(neg),
    )


def tables(va, vb):
    timings = []
    decision = []
    for (r, q, h), m in product(GRID, (0, 1)):

        def values(p, i):
            return [v[s, r, q, h, m, p][i] for v in (va, vb) for s in range(RUNS)]

        def evict(p):
            return [a + b for a, b in zip(values(p, 0), values(p, 1))]

        details = dict(r=r, q=q, hits=h, mode=MODES[m])
        for p in ROUTES:
            row = dict(**details, route=p)
            for i, k in enumerate(PHASES):
                row[k] = fmt(median(values(p, i)))
            row["evict_incl_cpu_us"] = fmt(median(evict(p)))
            timings.append(row)
        for lft, rgt in [("layer", p) for p in ROUTES[1:]] + [
            ("gpu", "native"),
            ("pitched", "native"),
        ]:
            comp = compare(values(lft, 4), values(rgt, 4))
            early = compare(evict(lft), evict(rgt))
            late = compare(values(lft, 2), values(rgt, 2))
            decision.append(
                dict(
                    **details,
                    before=lft,
                    after=rgt,
                    **comp,
                    save_decision=early["decision"],
                    save_gain_us=early["saving_us"],
                    reload_decision=late["decision"],
                    reload_gain_us=late["saving_us"],
                )
            )
    return timings, decision


def analyze(raw, out):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    va, ma = ingest(raw, "a")
    vb, mb = ingest(raw, "b")
    assert ma["end"] < mb["start"]
    assert all(ma[t] == mb[t] for t in ("gpu", "driver", "binary_sha256"))
    timings, decisions = tables(va, vb)
    assert len(timings) == 100 and len(decisions) == 120
    detail = {}
    for path in ROUTES[1:]:
        z = [t for t in decisions if t["before"] == "layer" and t["after"] == path]
        detail[path] = {}
        for mode in MODES:
            d = Counter(t["decision"] for t in z if t["mode"] == mode)
            detail[path][mode] = dict(faster=d[1], inconclusive=d[0], slower=d[-1])
    primary = [
        t for t in decisions if (t["r"], t["q"], t["hits"], t["before"]) == (8, 64, 1, "layer")
    ]
    out.mkdir(exist_ok=True, parents=True)
    write(out / "timings.csv", timings)
    write(out / "comparisons.csv", decisions)
    (out / "summary.json").write_bytes(
        (
            json.dumps(dict(a=ma, b=mb, vs_layer=detail, primary=primary), indent=2, sort_keys=True)
            + "\n"
        ).encode("utf8")
    )
    return detail, primary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "raw")
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    _, primary = analyze(args.root, args.out)
    for t in primary:
        print(
            t["mode"],
            t["after"],
            "vs layer",
            t["saved_pct"],
            "% saved, wins",
            t["wins"],
            "/ 12, decision",
            t["decision"],
        )
