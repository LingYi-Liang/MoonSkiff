"""Launch the post hoc R=8, Q=64 split control in two fresh processes."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from bridge import sha, utc
from launch import smi, telemetry

SOURCES = [
    "round3/split.cu",
    "round3/SPLIT.md",
    "round3/build-split.sh",
    "round3/run_split.py",
    "round3/launch.py",
    "round3/bridge.py",
    "src/kvbench.cu",
    "src/gqa.cuh",
    "round2/shared.cuh",
    "round2/grouped.cuh",
    "round2/tiled.cuh",
    ".build/r3-split",
]


def run(root, tag, seed):
    device = smi()
    if float(device[4]) < 2600 or float(device[9]) > 78:
        raise RuntimeError("Insufficient headroom")
    out = root / tag
    out.mkdir()
    cmd = ["env", "CUDA_VISIBLE_DEVICES=0", ".build/r3-split", out.as_posix(), str(seed)]
    if os.name == "nt":
        cmd = ["wsl.exe", "--distribution", os.environ["KV_WSL"], "--exec", *cmd]
    meta = dict(
        gpu=device[2], driver=device[1], utc=utc(), seed=seed, sources={s: sha(s) for s in SOURCES}
    )
    (out / "env.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode())
    stop = threading.Event()
    thread = threading.Thread(target=telemetry, args=(root, tag, stop), daemon=True)
    thread.start()
    try:
        with (root / (tag + ".log")).open("x", encoding="utf8") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    finally:
        stop.set()
        thread.join(10)
    files = ("env.json", "geometry.csv", "timing.csv", "checks.csv")
    completion = dict(utc=utc(), timings=840, checks=120, hashes={x: sha(out / x) for x in files})
    (out / "done.json").write_bytes((json.dumps(completion, indent=2) + "\n").encode())
    print((root / (tag + ".log")).read_text(encoding="utf8").strip(), flush=True)


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "round3/raw")
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Use a new relative path")
    path.mkdir(parents=True, exist_ok=True)
    for tag, seed in [("split-a", 73693), ("split-b", 29287)]:
        run(path, tag, seed)
