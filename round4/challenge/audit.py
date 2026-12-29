"""Offline audit for the post hoc layout vs batch challenge."""

import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import analyze as base  # noqa: E402

ROUTES = ("layer", "pair", "split_save", "split_load", "batch_layer", "batch_pair")
BACKENDS = ("v4", "flashinfer")
R = (1, 8, 12, 16)
CONTRASTS = (
    ("layer", "pair"),
    ("batch_layer", "batch_pair"),
    ("batch_layer", "pair"),
    ("split_save", "pair"),
    ("split_load", "pair"),
    ("layer", "batch_layer"),
    ("pair", "batch_pair"),
)
PHASES = ("save_us", "reload_us", "wall_us")


def key(t):
    return (int(t["sweep"]), int(t["r"]), int(t["graph"]), t["consumer"], t["route"])


def scan(root, tag):
    folder = root / tag
    meta = base.read_json(folder / "env.json")
    end = base.read_json(folder / "done.json")
    assert meta["tag"] == tag and meta["seed"] == {"a": 96181, "b": 45949}[tag]
    assert meta["r"] == list(R) and meta["q"] == 64 and meta["backend"] == "fa2"
    assert (meta["sweeps"], meta["trials"]) == (6, 7)
    assert set(end["files"]) == {"timing.csv", "checks.csv", "env.json", "geometry.csv"}
    for f, h in end["files"].items():
        assert base.digest(folder / f) == h, (tag, f)
    for f, h in meta["sources"].items():
        if not f.startswith(".build/"):
            assert base.digest(base.ROOT / f) == h, f
    assert meta["utc"] < end["utc"] and not (folder / "STOP").exists()
    assert f"PASS {tag} 4032 576" in (root / (tag + ".log")).read_text(encoding="utf8")
    telemetry = list(base.read(root / (tag + ".gpu.csv")))
    assert len(telemetry) > 1 and all(t["name"] == meta["gpu"] for t in telemetry)
    geometry = defaultdict(list)
    for t in base.read(folder / "geometry.csv"):
        s, r, d, h, n = map(int, t.values())
        geometry[s, r].append((d, h, n))
    assert set(geometry) == set(product(range(6), R))
    for (s, r), xs in geometry.items():
        assert len(xs) == r
        assert [j for d, h, n in xs for j in range(d, d + n)] == list(range(16))
        order = sorted((h, h + n) for d, h, n in xs)
        assert all(0 <= a < b <= 32 for a, b in order)
        assert all(b < c for (_, b), (c, _) in zip(order, order[1:]))
    expected = set(product(range(6), R, (0, 1), BACKENDS, ROUTES))
    checked = set()
    val = {}
    for i, t in enumerate(base.read(folder / "checks.csv")):
        k = key(t)
        checked.add(k)
        assert (
            k in expected and int(t["checked_bytes"]) == base.SIZE and int(t["outputs"]) == 1048576
        )
        result = {
            n: t[n] for n in ("max_abs", "rel_l2", "bound_ratio", "old_violations", "output_sha256")
        }
        assert len(result["output_sha256"]) == 64
        assert result == val.setdefault(k[3], result)
        if k[3] == "v4":
            assert 0 <= float(t["max_abs"]) < 2e-5
        else:
            assert 0 <= float(t["bound_ratio"]) <= 1 and 0 <= float(t["rel_l2"]) < 0.005
    assert expected == checked and len(checked) == i + 1 == end["checks"] == 576
    obs = defaultdict(list)
    assigned = set()
    positions = set()
    for i, t in enumerate(base.read(folder / "timing.csv")):
        k = key(t)
        j, n = base.get_ints(t, "trial slot")
        assert k in expected and int(t["id"]) == i
        assert 0 <= n < 24 and 0 <= j < 7
        assigned.add((k, j))
        positions.add((k[0], k[1], j, n))
        x = tuple(float(t[p]) for p in PHASES)
        assert all(0 < u < math.inf for u in x) and abs(x[0] + x[1] - x[2]) < 0.002
        obs[k].append(x)
    assert i + 1 == len(assigned) == len(positions) == end["records"] == 4032
    assert set(obs) == expected and all(len(z) == 7 for z in obs.values())
    series = {k: tuple(median(z) for z in zip(*samples)) for k, samples in obs.items()}
    return series, dict(
        utc=meta["utc"],
        end=end["utc"],
        gpu=meta["gpu"],
        errors=val,
        torch=meta["torch"],
        flashinfer=meta["flashinfer"],
        seed=meta["seed"],
        samples=end["records"],
        checks=end["checks"],
        binary=meta["sources"][".build/kv-paths.so"],
        max_temp_c=max(float(t["temperature.gpu"]) for t in telemetry),
    )


def analyze(raw, out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    va, ma = scan(raw, "a")
    vb, mb = scan(raw, "b")
    assert ma["end"] < mb["utc"]
    assert all(ma[k] == mb[k] for k in ("errors", "gpu", "torch", "flashinfer", "binary"))
    times = []
    comparisons = []
    for r, m, b in product(R, (0, 1), BACKENDS):

        def values(p, col):
            return [v[s, r, m, b, p][col] for v in (va, vb) for s in range(6)]

        cell = dict(r=r, mode=base.MODES[m], backend=b)
        for p in ROUTES:
            times.append(
                dict(
                    **cell,
                    route=p,
                    **{n: base.fmt(median(values(p, c))) for c, n in enumerate(PHASES)},
                )
            )
        for left, right in CONTRASTS:
            save, load, total = [base.compare(values(left, c), values(right, c)) for c in range(3)]
            comparisons.append(
                dict(
                    **cell,
                    before=left,
                    after=right,
                    **total,
                    save_gain_us=save["saving_us"],
                    save_wins=save["wins"],
                    save_decision=save["decision"],
                    reload_gain_us=load["saving_us"],
                    reload_wins=load["wins"],
                    reload_decision=load["decision"],
                )
            )
    assert len(times) == 96 and len(comparisons) == 112
    out.mkdir(exist_ok=True, parents=True)
    base.write(out / "comparisons.csv", comparisons)
    base.write(out / "timings.csv", times)
    anchors = [u for u in comparisons if u["r"] == 16]
    doc = dict(a=ma, b=mb, r16=anchors)
    (out / "summary.json").write_bytes((json.dumps(doc, indent=2, sort_keys=True) + "\n").encode())
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "raw")
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    doc = analyze(args.root, args.out)
    for t in doc["r16"]:
        if t["before"] in ("layer", "batch_layer") and t["after"] in ("pair", "batch_pair"):
            print(
                t["mode"],
                t["backend"],
                t["before"],
                "to",
                t["after"],
                t["saved_pct"],
                "% saved",
                t["wins"],
                "wins, decision",
                t["decision"],
            )
