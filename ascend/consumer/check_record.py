"""Recheck the v0.2 measurement package on a machine without CANN or an NPU."""

import json
import math
from pathlib import Path

import analyze
import effects
import on_card
import profile_trace
import trace_extract

ROOT = Path(__file__).resolve().parent
RECORD = ROOT / "measured"
RAW = RECORD / "raw"
TABLES = RECORD / "results"


def same(actual, expected, name):
    # libm log/expm1 in the descriptive ratio change can vary by a few ulps.
    # Never allow rounding in the decisions, counts or individual timestamps.
    for got, want in zip(actual, expected, strict=True):
        analyze.require(list(got) == list(want), name + ": columns")
        for field, value in want.items():
            if field == "paired_ratio_change_pct":
                ok = math.isclose(float(got[field]), value, abs_tol=1e-12, rel_tol=0)
            else:
                ok = got[field] == str(value)
            analyze.require(ok, f"{name}: {field}")


def measurements():
    metadata = json.loads((RAW / "meta.json").read_bytes())
    ready = json.loads((RAW / "READY").read_bytes())
    complete = json.loads((RAW / "COMPLETE").read_bytes())
    inputs = RECORD / "inputs.json"
    analyze.require(metadata["soc"] == "910B2", "unexpected SoC")
    analyze.require(on_card.digest(inputs) == metadata["inputs"], "wrong input manifest")
    analyze.require(json.loads(inputs.read_bytes()) == on_card.inputs(), "inconsistent sources")
    analyze.require(
        ready == on_card.evidence(RAW, ["smoke", "base", "pair", "cube", "build"]), "short run"
    )
    analyze.require(
        complete["files"]
        == dict(on_card.evidence(RAW, ["a", "b"]), READY=on_card.digest(RAW / "READY")),
        "formal run",
    )
    a, b = complete["a"], complete["b"]
    analyze.require(a["start"] < a["end"] <= b["start"] < b["end"], "run order")
    smoke, first, second = [analyze.read_run(RAW, tag, on_card.BASE) for tag in ("smoke", "a", "b")]
    analyze.require(smoke[0] == first[0] == second[0], "unstable outputs")
    for name, rows in analyze.tables(first[1], second[1]).items():
        same(analyze.read(TABLES / name), rows, name)
    runs = first[1], second[1]
    same(analyze.read(TABLES / "fragmentation.csv"), effects.fragmentation(runs), "fragmentation")
    same(analyze.read(TABLES / "headroom.csv"), effects.headroom(runs), "selection")
    print("Verified all three v0.2 consumers, 6,048 cycles, 6,048 replays and 252 direct timings.")


def diagnostics():
    rows = analyze.read(RECORD / "trace.csv")
    plan = trace_extract.plan_order(on_card.BASE / "a.plan")
    cycles, layers = profile_trace.diagnose(trace_extract.rebuild(rows), plan)
    same(analyze.read(TABLES / "trace-cycles.csv"), cycles, "cycles")
    same(analyze.read(TABLES / "trace-layers.csv"), layers, "layers")
    same(analyze.read(TABLES / "windows.csv"), effects.windows(cycles, layers), "windows")
    print("Verified the separate v0.2 diagnostic, including 288 layer dependencies.")


if __name__ == "__main__":
    measurements()
    diagnostics()
