"""Run the Ascend C bodies on the local subset model and an independent FP64 oracle."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "attention"
HASHES = {
    "native.asc": "a719d1ca5443d4edbc4bed589579e5f64e21f0fe1fdc754ce7058048f06e93f1",
    "replay.cpp": "138f9219aa358ca84fe2d5eafaf02abf4f6e09c482ef0da37ca148d84134cd04",
    "a.plan": "e080f75750192ad25abba0ee8a86de7f02baae723df46120b36439f9385505a9",
    "b.plan": "7adb5716d2b34af8ba5ad4868790c0a7cdb5e8c11c0b6991f6a9e07e05140168",
}


def check_base():
    for name, total in HASHES.items():
        if hashlib.sha256((BASE / name).read_bytes()).hexdigest() != total:
            raise SystemExit(f"v0.1 input changed: {name}")


def build_test(tmp, sanitize=False):
    # CPU compilation excludes only the machine-specific launch syntax.
    kernel = (BASE / "native.asc").read_text(encoding="utf8")
    head, marker, _ = kernel.partition('extern "C" void enqueue_write(')
    if not marker:
        raise ValueError("Cannot isolate v0.1 kernel bodies")
    (tmp / "baseline.inc").write_bytes(head.encode())
    data, marker, _ = (
        (BASE / "replay.cpp").read_text(encoding="utf8").partition("#ifdef HOST_ONLY\nint main(")
    )
    if not marker:
        raise ValueError("Cannot isolate v0.1 input generator")
    (tmp / "data.inc").write_bytes(data.encode())
    (tmp / "kernel_operator.h").write_bytes((HERE / "tests/intrinsics.hpp").read_bytes())
    flags = ["-O3", "-ffp-contract=off", "-fno-strict-aliasing", "-Wall", "-Wextra", "-Werror"]
    if sanitize:
        flags += [
            "-O1",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer",
            "-no-pie",
        ]
    subprocess.run(
        ["g++", "-std=c++17", *flags, "-I", tmp, HERE / "tests/model.cpp", "-o", tmp / "test"], check=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="One matched layer only")
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args()
    check_base()
    with tempfile.TemporaryDirectory(prefix="skiff-check-") as folder:
        session = Path(folder)
        build_test(session, args.sanitize)
        subprocess.run([session / "test"] + (["--quick"] if args.quick else []), check=True)
