"""One held-out comparison. No selection from the other observations."""

import argparse
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from analyze import compare, load, require, write  # noqa: E402


def analyze(raw, out):
    group = {"V": range(9101, 9125)}
    data, validation = load(raw, group)
    rows = []
    for metric in ("wall_us", "event_us"):
        for w, x, y in (("idle", "bundle", "tiles"), ("gemm", "tiles", "bundle")):
            a, b = [data[metric, "perm", "packed", w, k, "parallel"] for k in (x, y)]
            rows.append(
                dict(
                    metric=metric,
                    work=w,
                    first=x,
                    second=y,
                    first_us=median(a.values()),
                    second_us=median(b.values()),
                    **compare(a, b, group),
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    write(out / "check.csv", rows)
    write(out / "validation.csv", validation)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "raw")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out:
        analyze(args.raw, args.out)
    else:
        with TemporaryDirectory() as td:
            analyze(args.raw, Path(td))
            for f in Path(td).iterdir():
                require(f.read_bytes() == (ROOT / "results" / f.name).read_bytes(), f.name)
        print("Round 7 holdout: verified 6,432 trajectories and frozen pair comparison.")
