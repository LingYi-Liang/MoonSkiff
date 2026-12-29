"""Run the changing-request control in a fresh process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "round3"))
from launch import smi, telemetry  # noqa: E402

SEEDS = {"a": 47189, "b": 61253, "smoke": 42673}
SOURCES = ["round4/dynamic/" + x for x in ["replay.cu", "build.sh", "run.py", "PROTOCOL.md"]]
SOURCES += [
    "round4/cycle.cu",
    "src/kvbench.cu",
    "src/gqa.cuh",
    "round2/grouped.cuh",
    "round2/tiled.cuh",
    "round2/shared.cuh",
    "round3/launch.py",
    ".build/kv-dynamic",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def store(path, obj):
    with path.open("xb") as f:
        f.write((json.dumps(obj, indent=2) + "\n").encode())


def now():
    return datetime.now(timezone.utc).isoformat()


def run(root, tag):
    os.chdir(ROOT)
    if root.is_absolute() or ".." in root.parts:
        raise ValueError("Use a relative path inside this workspace")
    dev = smi()
    if float(dev[4]) < 2600 or float(dev[9]) > 78:
        raise RuntimeError("Insufficient GPU headroom")
    out = root / tag
    if (root / (tag + ".log")).exists() or (root / (tag + ".gpu.csv")).exists():
        raise FileExistsError(tag)
    out.mkdir(parents=True, exist_ok=False)
    pilot = tag == "smoke"
    spec = dict(
        gpu=dev[2],
        driver=dev[1],
        utc=now(),
        tag=tag,
        seed=SEEDS[tag],
        sweeps=1 if pilot else 6,
        trials=2 if pilot else 7,
        sources={f: sha(f) for f in SOURCES},
    )
    store(out / "env.json", spec)
    cmd = [
        "env",
        "CUDA_VISIBLE_DEVICES=0",
        ".build/kv-dynamic",
        out.as_posix(),
        str(SEEDS[tag]),
        "smoke" if pilot else "full",
    ]
    if os.name == "nt":
        cmd = ["wsl.exe", "--distribution", os.environ["KV_WSL"], "--exec", *cmd]
    stop = threading.Event()
    monitor = threading.Thread(target=telemetry, args=(root, tag, stop), daemon=True)
    monitor.start()
    try:
        with (root / (tag + ".log")).open("x", encoding="utf8") as fp:
            p = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf8",
                errors="replace",
            )
            for line in p.stdout:
                print(line.strip(), flush=True)
                fp.write(line)
                fp.flush()
            if p.wait() != 0:
                raise SystemExit(p.returncode)
    finally:
        stop.set()
        monitor.join(10)
    records, checks = (16, 16) if pilot else (1008, 1008)
    if (out / "STOP").exists() or f"PASS {records} {checks}" not in (
        root / (tag + ".log")
    ).read_text():
        raise RuntimeError("Incomplete sweep or stop requested")
    store(
        out / "done.json",
        dict(
            utc=now(),
            records=records,
            checks=checks,
            files={
                x: sha(out / x) for x in ("timing.csv", "checks.csv", "geometry.csv", "env.json")
            },
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=SEEDS)
    p.add_argument("--root", type=Path, default=Path("round4/dynamic/raw"))
    args = p.parse_args()
    run(args.root, args.tag)
