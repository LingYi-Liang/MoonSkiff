"""Recompute the two Ascend studies and match each attention trial to CUDA Round 4."""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from round4.analyze import compare, read, write  # noqa: E402

CUDA = ROOT / "round4/dynamic"
ATTN = HERE / "attention"
COPY = HERE / "copy"
RUNS = (1, 2, 4, 8, 12, 16)
ARMS = ("plain", "save_batch", "load_batch", "both")
PAIRS = ((0, 3), (0, 1), (0, 2), (1, 3), (2, 3))
METRICS = ("save_us", "reload_us", "wall_us", "save_submit_us", "reload_submit_us")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check_sources(folder):
    meta = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    for name, digest in meta["sources"].items():
        require(hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name)


def check_copy():
    # Run the measured copy-only analysis in a temporary output directory.
    spec = importlib.util.spec_from_file_location("copy_study", COPY / "run.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    with TemporaryDirectory() as td:
        stage = Path(td)
        for tag in ("a", "b", "smoke"):
            log = (COPY / "raw" / (tag + ".log")).read_text()
            expect = ("PASS smoke trace_rows=252 validations=24" if tag == "smoke"
                      else "PASS full trace_rows=252 validations=144")
            require("soc=Ascend910B2 logical_device=0" in log and expect in log, tag)
        for tag in ("a", "b"):
            name = tag + ".csv"
            (stage / name).write_bytes((COPY / "raw" / name).read_bytes())
        study.analyze(stage)
        require(list(read(stage / "summary.csv")) == list(read(COPY / "raw/summary.csv")),
                "copy-only summary differs")
    require(len(list(read(COPY / "raw/warm.csv"))) == 24, "copy-only smoke coverage")


def plan_order(plan, tag):
    rows = [list(map(int, s.split())) for s in plan.read_text().splitlines()]
    require(len(rows) == 340, f"{tag} plan length")
    for i, (sweep, r, trial, *values) in enumerate(rows):
        arms, slots = values[:4], values[4:]
        require(sorted(arms) == [0, 1, 2, 3], "arm permutation")
        require(len(slots) == len(set(slots)) == 16 and min(slots) >= 0 and max(slots) < 32,
                "host slot permutation")
        require(r == 1 + sum(b != a + 1 for a, b in zip(slots, slots[1:])), "span count")
        if i < 16:
            require((sweep, r, trial) == (-1, 8, i), "warmup order")
        else:
            require((sweep, trial) == ((i - 16) // 54, (i - 16) % 9 - 2), "sweep order")
    timed = [p for p in rows if p[0] >= 0 and p[2] >= 0]
    with (CUDA / "raw" / tag / "geometry.csv").open(newline="") as f:
        geom = list(csv.reader(f))
    require(geom[1] == ["999", "1", "0", "0", "16"], "CUDA reference row")
    require([p[:3] + p[7:] for p in timed] == [list(map(int, r)) for r in geom[2:]],
            f"{tag}: different CUDA and Ascend maps")
    return [(s, r, j, slot, arm) for s, r, j, *v in timed for slot, arm in enumerate(v[:4])]


def check_reference(folder, tag):
    log = (folder / (tag + ".log")).read_text().splitlines()
    label = "PASS smoke timed=8 checks=8" if tag == "smoke" else "PASS full timed=1008 checks=1008"
    for marker in ("soc=Ascend910B2", "PASS permute and missing KV sentinel", label,
                   "input 216883482842259863 query 14456844803813706350"):
        require(marker in log, f"{tag} missing {marker}")
    fingerprint, = [int(v.split("=")[1]) for v in log if v.startswith("output=")]
    values = list(read(folder / (tag + ".ref")))
    ref = list(read(ATTN / "raw/reference.csv"))
    require(len(values) == len(ref) == 3072, "FP64 checks")
    errors = []
    points = product((0, 3, 7), (0, 1, 6, 15), (0, 63), range(128))
    for x, y, point in zip(values, ref, points, strict=True):
        for obs in (x, y):
            require(tuple(int(obs[k]) for k in ("layer", "head", "q", "d")) == point, "FP64 index")
        require(abs(float(x["fp64"]) - float(y["fp64"])) < 1e-12, "CPU references differ")
        errors.append(float(x["fp32"]) - float(y["fp64"]))
    err = max(map(abs, errors))
    rel = math.sqrt(sum(e * e for e in errors) / sum(float(y["fp64"]) ** 2 for y in ref))
    require(err < 2e-5 and rel < 1e-4, f"{tag} FP32 accuracy")
    return dict(tag=tag, output_hash=fingerprint, max_abs=f"{err:.10g}", rel_l2=f"{rel:.10g}")


def check_replay(folder, tag, order, fingerprint):
    expected = {(s, r, j, a) for s, r, j, _, a in order}
    checks = list(read(folder / (tag + ".check")))
    require(len(checks) == len(expected) == len(order), f"{tag} coverage")
    for row in checks:
        key = tuple(int(row[k]) for k in ("sweep", "r", "trial", "arm"))
        require(key in expected, f"{tag}: unexpected or duplicate check {key}")
        expected.remove(key)
        require([int(row[k]) for k in ("host_bytes", "device_bytes", "attention_elements",
                                      "expected_output_fnv")] ==
                [67108864, 67108864, 1048576, fingerprint], "replay check failed")


def timings(path, order, is_cuda):
    samples = defaultdict(list)
    for row, expected in zip(read(path), order, strict=True):
        s, r, j, slot = (int(row[k]) for k in ("sweep", "r", "trial", "slot"))
        arm = ARMS.index(row["arm"]) if is_cuda else int(row["arm"])
        require((s, r, j, slot, arm) == expected, f"{path.name} different trial order")
        v = [float(row[m]) for m in METRICS]
        require(all(0 < t < math.inf for t in v) and abs(v[0] + v[1] - v[2]) < 0.003
                and v[3] <= v[0] and v[4] <= v[1], "invalid timing")
        for metric, t in zip(METRICS, v):
            samples[s, r, arm, metric].append(t)
    require(len(samples) == 6 * 6 * 4 * 5 and all(len(v) == 7 for v in samples.values()),
            "missing trials")
    return {k: median(v) for k, v in samples.items()}


def analyze(folder, out, plans):
    refs = [check_reference(folder, t) for t in ("smoke", "a", "b")]
    require(len({v["output_hash"] for v in refs}) == 1, "output fingerprints differ")
    data = {"RTX 5070 Ti": [], "Ascend 910B2": []}
    for tag in ("a", "b"):
        order = plan_order(plans / (tag + ".plan"), tag)
        require(len(order) == 1008, "timed map count")
        check_replay(folder, tag, order, refs[0]["output_hash"])
        data["RTX 5070 Ti"].append(timings(CUDA / "raw" / tag / "timing.csv", order, True))
        data["Ascend 910B2"].append(timings(folder / (tag + ".csv"), order, False))
    pairs, headline, sweeps = [], [], []
    for machine, runs in data.items():
        for r, metric in product(RUNS, METRICS):
            series = [[run[s, r, arm, metric] for run in runs for s in range(6)] for arm in range(4)]
            for first, second in PAIRS:
                x, y = series[first], series[second]
                record = dict(platform=machine, r=r, metric=metric, before=ARMS[first],
                              after=ARMS[second], **compare(x, y))
                pairs.append(record)
                if metric == "wall_us" and (first, second) == (0, 3):
                    headline.append(record)
                    for idx, (a, b) in enumerate(zip(x, y)):
                        sweeps.append(dict(platform=machine, r=r, run="ab"[idx // 6],
                                           sweep=idx % 6, plain_us=a, both_us=b,
                                           delta_us=round(a-b, 3)))
    cuda = [p for p in pairs if p["platform"] == "RTX 5070 Ti" and p["metric"] == "wall_us"]
    for a, b in zip(cuda, read(CUDA / "results/comparisons.csv"), strict=True):
        require(all(str(v) == b[k] for k, v in a.items() if k not in ("platform", "metric")),
                "CUDA baseline disagrees with Round 4")
    write(out / "batching.csv", headline)
    write(out / "comparisons.csv", pairs)
    write(out / "sweeps.csv", sweeps)
    write(out / "references.csv", refs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="A fresh complete attention run to compare with CUDA")
    parser.add_argument("--write", action="store_true", help="Regenerate the archive tables")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    if args.run:
        require(not args.write and (args.run / "COMPLETE").is_file(), "need a complete run")
        out = args.run / "results"
        out.mkdir(exist_ok=False)
        analyze(args.run, out, args.run)
        return
    check_sources(COPY)
    check_sources(ATTN)
    check_copy()
    dest = HERE / "results"
    with TemporaryDirectory() as td:
        analyze(ATTN / "raw", Path(td), ATTN)
        for f in Path(td).iterdir():
            if args.write:
                (dest / f.name).write_bytes(f.read_bytes())
            else:
                require(f.read_bytes() == (dest / f.name).read_bytes(), f"stale {f.name}")
    print("Ascend verified: copy-only, FP64 checks, 504 matched maps and 2,016 paired trial positions.")


if __name__ == "__main__":
    main()
