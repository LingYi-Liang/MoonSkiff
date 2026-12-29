"""Optional Linux CI checks. Rebuild the CPU controls with g++, without a vendor SDK."""

import csv
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(source, output, *extra):
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                    *extra, HERE / source, "-o", output], check=True)


def run(directory):
    draw = directory / "draw"
    ref = directory / "reference"
    copy = directory / "copy"
    build("attention/draw.cpp", draw)
    build("attention/replay.cpp", ref, "-DHOST_ONLY")
    build("copy/probe.cpp", copy, "-DHOST_CHECK")
    for name, seed in (("a", "47189"), ("b", "61253")):
        plan = HERE / "attention" / f"{name}.plan"
        if subprocess.check_output([draw, seed]) != plan.read_bytes():
            raise ValueError(f"{name}: page schedule differs, check the C++ standard library")
        table = directory / f"{name}.csv"
        subprocess.run([ref, plan, table], check=True)
        with table.open() as a, (HERE / "attention/raw/reference.csv").open() as b:
            for x, y in zip(csv.DictReader(a), csv.DictReader(b), strict=True):
                if any(x[k] != y[k] for k in ("layer", "head", "q", "d")):
                    raise ValueError("different reference locations")
                if not abs(float(x["fp64"]) - float(y["fp64"])) < 1e-12:
                    raise ValueError("reference mismatch")
        geom = HERE.parent / "round4/dynamic/raw" / name / "geometry.csv"
        subprocess.run([copy, geom, "unused", seed, "host"], check=True)
    print("Rebuilt both schedules and FP64 references. Host byte checks passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
