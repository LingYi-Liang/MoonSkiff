"""Rebuild the fresh-address, CPU-inclusive V4 comparison."""

from collections import defaultdict
from itertools import product
import csv
import json
import argparse
from pathlib import Path
import math
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import analyze as base  # noqa: E402

ARMS = ("plain", "save_batch", "load_batch", "both")
RS = (1, 2, 4, 8, 12, 16)
METRICS = ("save_us", "reload_us", "wall_us", "save_submit_us", "reload_submit_us")


def scan(root, tag):
    d = root / tag
    meta = base.read_json(d / "env.json")
    done = base.read_json(d / "done.json")
    assert meta["tag"] == tag and meta["seed"] == {"a": 47189, "b": 61253}[tag]
    assert (meta["sweeps"], meta["trials"]) == (6, 7)
    assert meta["utc"] < done["utc"] and not (d / "STOP").exists()
    assert set(done["files"]) == {"env.json", "timing.csv", "checks.csv", "geometry.csv"}
    for f, h in done["files"].items():
        assert base.digest(d / f) == h, f
    for f, h in meta["sources"].items():
        if not f.startswith(".build/"):
            assert base.digest(base.ROOT / f) == h, f
    log = (root / (tag + ".log")).read_text(encoding="utf8")
    assert "PASS 1008 1008" in log
    assert (
        "Reference FP64 3072" in log
        and 0 <= float(log.split("Reference FP64 3072 ")[1].split()[0]) < 2.0e-5
    )
    telemetry = list(base.read(root / (tag + ".gpu.csv")))
    assert len(telemetry) > 1 and all(t["name"] == meta["gpu"] for t in telemetry)
    maps = {}
    with (d / "geometry.csv").open(encoding="utf8", newline="") as f:
        rows = csv.reader(f)
        assert next(rows) == ["sweep", "r", "trial"] + ["p" + str(i) for i in range(16)]
        # The original Engine emits its separate one-run reference layout
        # in the original span format before the per-trial tables.
        assert next(rows) == ["999", "1", "0", "0", "16"]
        for row in rows:
            s, r, t, *ids = map(int, row)
            assert len(ids) == len(set(ids)) == 16 and min(ids) >= 0 and max(ids) < 32
            assert sum(b != a + 1 for a, b in zip(ids, ids[1:])) + 1 == r
            assert (s, r, t) not in maps
            if t > 0:
                assert ids != maps[s, r, t - 1]
            maps[s, r, t] = ids
    assert set(maps) == set(product(range(6), RS, range(7)))
    expected = set(product(range(6), RS, range(7), ARMS))
    seen = set()
    for i, t in enumerate(base.read(d / "checks.csv")):
        seen.add((*base.get_ints(t, "sweep r trial"), t["arm"]))
        assert base.get_ints(t, "host_bytes reload_bytes consumer_elements") == (
            base.SIZE,
            base.SIZE,
            1048576,
        )
    assert seen == expected and len(seen) == i + 1 == done["checks"] == 1008
    raw = defaultdict(list)
    positions = set()
    recorded = set()
    for i, t in enumerate(base.read(d / "timing.csv")):
        s, r, j, slot = base.get_ints(t, "sweep r trial slot")
        arm = t["arm"]
        assert int(t["runs_per_layer"]) == r and 0 <= slot < 4
        positions.add((s, r, j, slot))
        recorded.add((s, r, j, arm))
        vals = tuple(float(t[k]) for k in METRICS)
        assert all(0 < x < math.inf for x in vals)
        assert (
            abs(vals[0] + vals[1] - vals[2]) < 0.003 and vals[3] <= vals[0] and vals[4] <= vals[1]
        )
        raw[s, r, arm].append(vals)
    assert (
        recorded == expected and i + 1 == len(recorded) == len(positions) == done["records"] == 1008
    )
    data = {k: tuple(median(v) for v in zip(*xs)) for k, xs in raw.items()}
    return data, dict(
        first=meta["utc"],
        last=done["utc"],
        gpu=meta["gpu"],
        seed=meta["seed"],
        binary=meta["sources"][".build/kv-dynamic"],
        maps=len(maps),
        timings=done["records"],
        checks=done["checks"],
    )


def analyze(root, out):
    if not __debug__:
        raise RuntimeError("Run without -O")
    a, ma = scan(root, "a")
    b, mb = scan(root, "b")
    assert ma["last"] < mb["first"] and ma["gpu"] == mb["gpu"] and ma["binary"] == mb["binary"]
    timings = []
    comparisons = []
    for r in RS:

        def samples(arm, idx=2):
            return [v[s, r, arm][idx] for v in (a, b) for s in range(6)]

        for arm in ARMS:
            timings.append(
                dict(
                    r=r,
                    arm=arm,
                    **{k: base.fmt(median(samples(arm, i))) for i, k in enumerate(METRICS)},
                )
            )
        for left, right in (
            ("plain", "both"),
            ("plain", "save_batch"),
            ("plain", "load_batch"),
            ("save_batch", "both"),
            ("load_batch", "both"),
        ):
            save, load, total = [
                base.compare(samples(left, i), samples(right, i)) for i in (0, 1, 2)
            ]
            comparisons.append(
                dict(
                    r=r,
                    before=left,
                    after=right,
                    **total,
                    save_gain_us=save["saving_us"],
                    reload_gain_us=load["saving_us"],
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    base.write(out / "timings.csv", timings)
    base.write(out / "comparisons.csv", comparisons)
    anchor = [x for x in comparisons if x["before"] == "plain" and x["after"] == "both"]
    (out / "summary.json").write_bytes(
        (json.dumps(dict(a=ma, b=mb, paired=anchor), indent=2, sort_keys=True) + "\n").encode()
    )
    return anchor


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "raw")
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    for x in analyze(args.root, args.out):
        print(x["r"], x["saved_pct"], "% saved", x["wins"], "wins, decision", x["decision"])
