"""Rebuild the round 3 tables without CUDA, PyTorch, NumPy or FlashInfer."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import analyze
import split
import transfer

HERE = Path(__file__).resolve().parent


def verify():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    raw = HERE / "raw"
    results = HERE / "results"
    signatures = HERE / "SHA256SUMS"
    if signatures.exists():
        for line in signatures.read_text(encoding="utf8").splitlines():
            digest, name = line.split("  ", 1)
            assert analyze.sha(HERE / name) == digest, name
    times = [
        analyze.load(raw / name / file)["utc"]
        for name in ("a", "b", "bridge", "split-a", "split-b")
        for file in ("env.json", "done.json")
    ]
    assert times == sorted(times)
    for name in ("a", "b", "bridge", "split-a", "split-b"):
        rows = list(analyze.read(raw / (name + ".gpu.csv")))
        assert len(rows) > 1
        assert all(datetime.fromisoformat(row["utc"]).tzinfo for row in rows)
        expected = analyze.load(raw / name / "env.json")["gpu"]
        assert all(row["name"] == expected for row in rows)
    with TemporaryDirectory(prefix="kvm-check-") as d:
        out = Path(d)
        data = analyze.analyze(raw, out)
        transfer.evaluate(raw, out)
        split.evaluate(raw, out)
        assert len(set(out.iterdir())) == 8
        assert {p.name for p in results.iterdir()} == {p.name for p in out.iterdir()}
        for p in out.iterdir():
            assert analyze.sha(p) == analyze.sha(results / p.name), p.name
    print(
        "Round 3 verified:",
        sum(data[k]["n"] for k in ("a", "b")),
        "primary timings,",
        data["bridge"]["timings"],
        "bridge timings and 1680 split timings.",
    )


if __name__ == "__main__":
    verify()
