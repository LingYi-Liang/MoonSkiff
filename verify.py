"""Check CUDA and Ascend evidence offline. No installs or device execution."""

import sys
from pathlib import Path
from subprocess import run

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    if not (ROOT / "SHA256SUMS").is_file():
        raise FileNotFoundError("Missing archive manifest SHA256SUMS")
    for check in ("scripts/verify.py", "round2/check.py", "round3/check.py", "round4/check.py"):
        run([sys.executable, "-B", "-X", "utf8", check], cwd=ROOT, check=True)
    for flags in ([], ["--control"], ["--repeat"]):
        run([sys.executable, "-B", "-X", "utf8", "round5/analyze.py", *flags], cwd=ROOT, check=True)
    for check in ("round6/analyze.py", "round6/chain/stats.py"):
        run([sys.executable, "-B", "-X", "utf8", check], cwd=ROOT, check=True)
    for flags in ([], ["--repeat"], ["--misses", "8"], ["--misses", "16"], ["--misses", "64"]):
        run([sys.executable, "-B", "-X", "utf8", "round7/analyze.py", *flags], cwd=ROOT, check=True)
    for check in ("round7/timeline.py", "round7/holdout/check.py", "round7/skew/analyze_skew.py"):
        run([sys.executable, "-B", "-X", "utf8", check], cwd=ROOT, check=True)
    for m in (8, 16, 64):
        run(
            [sys.executable, "-B", "-X", "utf8", "round7/timeline.py", "--misses", str(m)],
            cwd=ROOT,
            check=True,
        )
    for check in ("ascend/check.py", "ascend/check_trace.py", "ascend/consumer/check_record.py"):
        run([sys.executable, "-B", "-X", "utf8", check], cwd=ROOT, check=True)
    for chart in ("scripts/refill_figure.py", "scripts/compare_figure.py"):
        run([sys.executable, "-B", "-X", "utf8", chart, "--check"], cwd=ROOT, check=True)
    print("Verified seven CUDA studies and three Ascend studies.")
