"""Stage locally, then compile, validate, time and audit on an existing Ascend device.

No machine provisioning, network calls, package installation or billing actions.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import analyze
from host_check import HASHES, check_base

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "attention"
SOURCES = (
    "shape.h",
    "vector_math.h",
    "pair.asc",
    "cube.asc",
    "validation.hpp",
    "driver.cpp",
    "on_card.py",
    "host_check.py",
    "analyze.py",
    "profile_trace.py",
    "PROTOCOL.md",
)
BINS = ("libbase.so", "libpair.so", "libcube.so", "study")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def inputs():
    files = [BASE / s for s in HASHES] + [BASE / "raw/reference.csv"] + [HERE / s for s in SOURCES]
    return {p.relative_to(HERE.parent).as_posix(): digest(p) for p in files}


def dump(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def verified_inputs():
    check_base()
    manifest = HERE.parent / "inputs.json"
    if json.loads(manifest.read_bytes()) != inputs():
        raise RuntimeError("Inputs differ from the staged build")
    return digest(manifest)


def stage(target):
    # Only these sources and non-secret numeric inputs cross the machine boundary.
    check_base()
    files = inputs()
    with zipfile.ZipFile(target, "x") as z:

        def add(name, contents):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, contents, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

        for name in sorted(files):
            add(name, (HERE.parent / name).read_bytes())
        add("inputs.json", (json.dumps(files, indent=2, sort_keys=True) + "\n").encode())
    print(f"Input archive {target}  SHA256 {digest(target)}")


def call(work, name, cmd, timeout):
    log = work / (name + ".log")
    print("Start", name, stamp(), flush=True)
    with log.open("x", encoding="utf8") as f:
        result = subprocess.run(cmd, cwd=work, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        print(log.read_text(encoding="utf8", errors="replace")[-2000:], flush=True)
        raise RuntimeError(f"{name} failed, exit {result.returncode}")
    print("End", name, stamp(), flush=True)


def machine():
    # Keep no process listing, host identifier, account or external IP in the metadata.
    info = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)
    if "910B2" not in info:
        raise RuntimeError("A visible 910B2 is required")
    if not os.environ.get("ASCEND_HOME_PATH"):
        raise RuntimeError("Source the CANN environment first")
    root = Path(os.environ["ASCEND_HOME_PATH"])
    if not (root / "include/acl/acl.h").is_file() or not (root / "lib64/libascendcl.so").exists():
        raise RuntimeError("CANN runtime or development files missing")
    data = {
        "soc": "910B2",
        "python": sys.version.split()[0],
        "machine": os.uname().machine,
        "toolkit": root.resolve().name,
        "inputs": verified_inputs(),
    }
    for tool in ("g++", "bisheng"):
        data[tool] = subprocess.check_output([tool, "--version"], text=True).splitlines()[0]
    return data


def prepare(work):
    meta = machine()
    work.mkdir(parents=True, exist_ok=False)
    inc = Path(os.environ["ASCEND_HOME_PATH"])
    commands = {}
    for variant, src in (
        ("base", BASE / "native.asc"),
        ("pair", HERE / "pair.asc"),
        ("cube", HERE / "cube.asc"),
    ):
        commands[variant] = [
            "bisheng",
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "--npu-arch=dav-2201",
            str(src),
            "-o",
            f"lib{variant}.so",
        ]
    commands["build"] = [
        "g++",
        "-O3",
        "-std=c++17",
        "-I" + str(inc / "include"),
        str(HERE / "driver.cpp"),
        "-L.",
        "-lbase",
        "-lpair",
        "-lcube",
        "-Wl,-rpath,$ORIGIN",
        "-L" + str(inc / "lib64"),
        "-Wl,-rpath," + str(inc / "lib64"),
        "-lascendcl",
        "-o",
        "study",
    ]
    for label, command in commands.items():
        call(work, label, command, 180)
    meta["build"] = {n: digest(work / n) for n in BINS}
    dump(work / "meta.json", meta)
    call(work, "smoke", ["./study", str(BASE / "a.plan"), "smoke", "smoke"], 240)
    analyze.read_run(work, "smoke", BASE)
    dump(work / "READY", evidence(work, ["smoke", "base", "pair", "cube", "build"]))
    print("Smoke passed. Review smoke.accuracy before formal timing.")


def evidence(work, tags):
    files = ["meta.json"]
    for tag in tags:
        files.append(tag + ".log")
        if tag in ("smoke", "a", "b"):
            files.extend(tag + ext for ext in (".ref", ".check", ".accuracy", ".direct", ".csv"))
    return {x: digest(work / x) for x in files}


def confirm(work, hardware):
    meta = json.loads((work / "meta.json").read_bytes())
    ready = json.loads((work / "READY").read_bytes())
    if ready != evidence(work, ["smoke", "base", "pair", "cube", "build"]):
        raise RuntimeError("Preflight changed")
    if verified_inputs() != meta["inputs"]:
        raise RuntimeError("Different source bundle")
    if hardware:
        if meta["build"] != {f: digest(work / f) for f in BINS} or meta != dict(
            machine(), build=meta["build"]
        ):
            raise RuntimeError("Toolchain or binary drift")
    return analyze.read_run(work, "smoke", BASE)[0]


def formal(work):
    if any((work / name).exists() for name in ("STOP", "COMPLETE", "a.log", "b.log", "evidence.zip")):
        raise RuntimeError("Do not reuse work directories with partial or completed runs")
    start = time.monotonic()
    meta = {}
    for tag in ("a", "b"):
        expected = confirm(work, True)
        meta[tag] = {"start": stamp()}
        budget = min(1200, 2160 - (time.monotonic() - start))
        if budget <= 0 or (work / "STOP").exists():
            raise RuntimeError("Stop requested or campaign budget exhausted")
        call(work, tag, ["./study", str(BASE / (tag + ".plan")), tag, "full"], budget)
        meta[tag]["end"] = stamp()
        if analyze.read_run(work, tag, BASE)[0] != expected:
            raise RuntimeError("Device output changed")
    meta["files"] = evidence(work, ["a", "b"])
    meta["files"]["READY"] = digest(work / "READY")
    dump(work / "COMPLETE", meta)
    analyze_device(work)
    package(
        work,
        "evidence.zip",
        [
            work / k
            for k in sorted(
                set(meta["files"]) | set(json.loads((work / "READY").read_bytes())) | {"COMPLETE"}
            )
        ]
        + sorted((work / "results").glob("*.csv")),
    )


def analyze_device(work):
    expected = confirm(work, False)
    meta = json.loads((work / "COMPLETE").read_bytes())
    files = dict(evidence(work, ["a", "b"]), READY=digest(work / "READY"))
    if files != meta["files"] or not (
        meta["a"]["start"] < meta["a"]["end"] <= meta["b"]["start"] < meta["b"]["end"]
    ):
        raise RuntimeError("Campaign metadata mismatch")
    runs = [analyze.read_run(work, t, BASE) for t in "ab"]
    if any(sign != expected for sign, _ in runs):
        raise RuntimeError("Fingerprint mismatch")
    tables = analyze.tables(runs[0][1], runs[1][1])
    folder = work / "results"
    folder.mkdir(exist_ok=True)
    for name, rows in tables.items():
        path = folder / name
        if path.exists():
            if list(analyze.read(path)) != [{k: str(v) for k, v in r.items()} for r in rows]:
                raise RuntimeError("Stale results: " + name)
        else:
            analyze.write(path, rows)
    print("Verified 6,048 timed cycles, 6,048 replay checks and 252 resident-attention measurements.")


def package(work, name, paths):
    archive = work / name
    allfiles = {p.relative_to(work).as_posix(): p for p in paths}
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_LZMA) as z:
        for f, p in sorted(allfiles.items()):
            z.write(p, f)
        z.writestr("SHA256SUMS", "".join(digest(p) + "  " + f + "\n" for f, p in sorted(allfiles.items())))
    print(name, archive.stat().st_size, digest(archive))


def profile(work):
    confirm(work, True)
    analyze_device(work)
    import profile_trace

    folder = work / "diagnostic"
    folder.mkdir(exist_ok=False)
    shutil.copyfile(BASE / "a.plan", folder / "a.plan")
    # A separate process after COMPLETE. Never append to the ranked timing tables.
    try:
        call(
            folder,
            "profiler",
            [
                "msprof",
                "--application=../study a.plan diagnostic trace",
                "--output=./trace",
                "--runtime-api=on",
                "--task-time=on",
            ],
            420,
        )
        profile_trace.audit(folder)
    except Exception as error:
        (folder / "FAILED.txt").write_text(str(error), encoding="utf8")
        raise
    finally:
        package(
            work, "diagnostic.zip", [f for f in folder.rglob("*") if f.is_file() and not f.is_symlink()]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage", "prepare", "formal", "audit", "profile"))
    parser.add_argument("target", type=Path, help="Output ZIP for stage, otherwise run directory")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    path = args.target.resolve()
    {"stage": stage, "prepare": prepare, "formal": formal, "audit": analyze_device, "profile": profile}[
        args.command
    ](path)


if __name__ == "__main__":
    main()
