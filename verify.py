"""Rebuild MoonSkiff's six studies offline. No installs or GPU use."""

import sys
from pathlib import Path
from subprocess import run

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    for check in ("scripts/verify.py", "round2/check.py", "round3/check.py", "round4/check.py"):
        run([sys.executable, "-B", "-X", "utf8", check], cwd=ROOT, check=True)
    for flags in ([], ["--control"], ["--repeat"]):
        run([sys.executable, "-B", "-X", "utf8", "round5/analyze.py", *flags], cwd=ROOT, check=True)
    for check in ("round6/analyze.py", "round6/chain/stats.py"):
        run([sys.executable, "-B", "-X", "utf8", check], cwd=ROOT, check=True)
    print("All six studies verified.")
