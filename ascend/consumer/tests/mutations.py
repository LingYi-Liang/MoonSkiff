"""Confirm two real indexing errors are caught. Mutate temporary copies only."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("pair.asc", "query[h * dim]", "query[0]", "reuse is not bitwise equal"),
    ("cube.asc", "tokens/16, 0, 0, true, 0", "tokens/16, 0, 0, false, 0", "numerical gate"),
    ("cube.asc", "c[halfM * 16]", "c[0]", "numerical gate"),
)


def main():
    for index, (file, before, after, reason) in enumerate(CASES):
        with tempfile.TemporaryDirectory(prefix="skiff-negative-") as tmp:
            root = Path(tmp)
            (root / "attention").mkdir()
            for name in ("native.asc", "a.plan", "b.plan", "replay.cpp"):
                shutil.copyfile(ROOT.parent / "attention" / name, root / "attention" / name)
            local = root / "consumer"
            shutil.copytree(ROOT, local, ignore=shutil.ignore_patterns("__pycache__"))
            path = local / file
            text = path.read_text(encoding="utf8")
            if text.count(before) != 1:
                raise ValueError(f"mutation site changed in {file}")
            path.write_text(text.replace(before, after), encoding="utf8")
            test = subprocess.run(
                [sys.executable, "-B", local / "host_check.py", "--quick"],
                capture_output=True,
                text=True,
                timeout=240,
            )
            if not test.returncode or "FAIL " + reason not in test.stderr:
                raise RuntimeError(f"unexpected mutation outcome {index}: {test.stderr[-500:]}")
            print(f"PASS {file}: {after} rejected by {reason}", flush=True)


if __name__ == "__main__":
    main()
