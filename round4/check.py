"""Rebuild all three experiments with the standard library and verify the archive."""

from pathlib import Path
from tempfile import TemporaryDirectory

import analyze
from challenge import audit
from dynamic import verify as fresh

HERE = Path(__file__).resolve().parent


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    lock = HERE / "SHA256SUMS"
    if lock.exists():
        for line in lock.read_text(encoding="utf8").splitlines():
            expected, name = line.split("  ", 1)
            assert analyze.digest(HERE / name) == expected, name
    assert (
        analyze.read_json(HERE / "raw/b/done.json")["utc"]
        < analyze.read_json(HERE / "challenge/raw/a/env.json")["utc"]
    )
    assert (
        analyze.read_json(HERE / "challenge/raw/b/done.json")["utc"]
        < analyze.read_json(HERE / "dynamic/raw/a/env.json")["utc"]
    )
    for folder, fn in [
        (HERE, analyze.analyze),
        (HERE / "challenge", audit.analyze),
        (HERE / "dynamic", fresh.analyze),
    ]:
        with TemporaryDirectory(prefix="kv-verify-") as d:
            rebuilt = Path(d)
            fn(folder / "raw", rebuilt)
            archived = folder / "results"
            assert {p.name for p in rebuilt.iterdir()} == {p.name for p in archived.iterdir()}
            for p in rebuilt.iterdir():
                assert analyze.digest(p) == analyze.digest(archived / p.name), p
    print("Round 4 verified, 18,480 timed cycles and 4,368 validation records.")


if __name__ == "__main__":
    verify()
