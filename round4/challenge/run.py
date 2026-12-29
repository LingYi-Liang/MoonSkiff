"""Capture logs and host telemetry while a fresh process runs one challenge."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "round3"))
from launch import smi, telemetry  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=["a", "b", "smoke"])
    p.add_argument("--root", type=Path, default=Path("round4/challenge/raw"))
    args = p.parse_args()
    os.chdir(ROOT)
    root, tag = args.root, args.tag
    if root.is_absolute() or ".." in root.parts or (root / tag).exists():
        raise ValueError("Use a fresh relative path")
    v = smi()
    if float(v[4]) < 2600 or float(v[9]) > 78:
        raise RuntimeError("Insufficient headroom")
    root.mkdir(exist_ok=True, parents=True)
    cmd = ["bash", "round4/challenge/env.sh", (root / tag).as_posix(), tag]
    if os.name == "nt":
        cmd = [
            "wsl.exe",
            "--distribution",
            os.environ["KV_WSL"],
            "--exec",
            "env",
            *[k + "=" + os.environ[k] for k in ("NVCC", "NINJA_DIR", "KV_PY") if k in os.environ],
            *cmd,
        ]
    stop = threading.Event()
    t = threading.Thread(target=telemetry, args=(root, tag, stop), daemon=True)
    t.start()
    try:
        with (root / (tag + ".log")).open("x", encoding="utf8") as fp:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf8",
                errors="replace",
            )
            for line in proc.stdout:
                fp.write(line)
                fp.flush()
                print(line.strip(), flush=True)
            if proc.wait():
                raise SystemExit(proc.returncode)
    finally:
        stop.set()
        t.join(10)


if __name__ == "__main__":
    main()
