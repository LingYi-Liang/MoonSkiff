"""Standalone Atlas A2 copy probe. No installs, downloads, model or SSH."""

from collections import defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
RS = (1, 2, 4, 8, 12, 16)
SEEDS = {"a": 47189, "b": 61253}


def get_toolkit():
    cc = shutil.which("g++")
    if not cc:
        raise RuntimeError("需要系统 g++。未尝试安装。")
    roots = [
        os.environ.get(k)
        for k in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_HOME", "ASCEND_INSTALL_PATH")
    ]
    roots += [
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
        "/usr/local/Ascend/cann/latest",
        Path.home() / "Ascend/ascend-toolkit/latest",
    ]
    for root in filter(None, roots):
        for base in (Path(root), Path(root) / "aarch64-linux", Path(root) / "x86_64-linux"):
            inc = base / "include"
            libs = base / "lib64"
            if (inc / "acl/acl.h").is_file() and (libs / "libascendcl.so").is_file():
                return cc, inc, libs
    raise RuntimeError(
        "未找到配套的 CANN 头文件和运行库。请选 CANN 开发镜像或设置 ASCEND_HOME_PATH。"
    )


def read(folder, tag):
    rows = defaultdict(list)
    seen = set()
    slots = set()
    with (folder / (tag + ".csv")).open(newline="") as f:
        for i, t in enumerate(csv.DictReader(f)):
            s, r, j, k, arm = (int(t[a]) for a in ("sweep", "r", "trial", "slot", "arm"))
            assert 0 <= s < 6 and r in RS and 0 <= j < 7 and 0 <= k < 4 and 0 <= arm < 4
            seen.add((s, r, j, arm))
            slots.add((s, r, j, k))
            d, sa, save, la, load, wall = (
                float(t[a])
                for a in (
                    "descriptor_us",
                    "save_submit_us",
                    "save_us",
                    "load_submit_us",
                    "load_us",
                    "wall_us",
                )
            )
            assert all(math.isfinite(x) and x >= 0 for x in (d, sa, save, la, load, wall))
            assert (
                0 < save <= wall
                and 0 < load <= wall
                and abs(wall - (d + save + load)) < 0.003
                and sa <= save
                and la <= load
            )
            rows[s, r, arm].append((save, load, wall))
    assert len(slots) == len(seen) == i + 1 == 1008
    assert all(len(v) == 7 for v in rows.values())
    return {k: tuple(median(q) for q in zip(*v)) for k, v in rows.items()}


def analyze(folder):
    runs = [read(folder, t) for t in SEEDS]
    out = []
    for r, (title, i, after) in product(RS, [("D2H", 0, 1), ("H2D", 1, 2), ("round_trip", 2, 3)]):

        def values(arm):
            return [run[s, r, arm][i] for run in runs for s in range(6)]

        x, y = values(0), values(after)
        gain = median(x) / median(y)
        wins = sum(t > u for t, u in zip(x, y))
        losses = sum(t < u for t, u in zip(x, y))
        ra, rb = [median(x[j : j + 6]) / median(y[j : j + 6]) for j in (0, 6)]
        verdict = "unclear"
        if min(ra, rb) > 1 and wins >= 10 and gain >= 1.03:
            verdict = "batch"
        if max(ra, rb) < 1 and losses >= 10 and 1 / gain >= 1.03:
            verdict = "per_run"
        out.append(
            dict(
                r=r,
                metric=title,
                individual_us=median(x),
                batch_us=median(y),
                saved_pct=round(100 * (1 - 1 / gain), 4),
                wins=wins,
                ratio_a=ra,
                ratio_b=rb,
                clear=verdict,
            )
        )
    with (folder / "summary.csv").open("x", newline="") as fp:
        w = csv.DictWriter(fp, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("R, round-trip saving %, verdict")
    for t in out:
        if t["metric"] == "round_trip":
            print(t["r"], t["saved_pct"], t["clear"])


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def run():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    folder = HERE / ("evidence-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ"))
    folder.mkdir()
    paths = [HERE / s for s in ("probe.cpp", "run.py", "a.trace", "b.trace")]

    def execute(label, argv, timeout):
        print(label, flush=True)
        f = folder / (label + ".log")
        with f.open("x", encoding="utf8") as log:
            proc = subprocess.run(
                argv, stdout=log, stderr=subprocess.STDOUT, cwd=folder, timeout=timeout
            )
        result = f.read_text(encoding="utf8", errors="replace")
        if proc.returncode != 0:
            print(result[-1800:])
            raise RuntimeError(f"{label} failed (exit {proc.returncode}). No fallback was used.")
        return result

    try:
        cc, inc, libs = get_toolkit()
        env = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "sources": {p.name: digest(p) for p in paths},
            "compiler": subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
            "python": sys.version.split()[0],
            "msprof": bool(shutil.which("msprof")),
        }
        for f in [
            inc.parent / "version.cfg",
            inc.parent / "version.info",
            inc.parent / "compiler/version.info",
        ]:
            if f.exists():
                env["toolkit_version_lines"] = [
                    x[:150]
                    for x in f.read_text(errors="replace").splitlines()
                    if "version" in x.lower()
                ][:5]
                break
        (folder / "env.json").write_text(json.dumps(env, indent=2))
        execute(
            "compile",
            [
                cc,
                "-std=c++17",
                "-O3",
                "-I" + str(inc),
                str(HERE / "probe.cpp"),
                "-L" + str(libs),
                "-Wl,-rpath," + str(libs),
                "-lascendcl",
                "-o",
                "probe",
            ],
            180,
        )
        smoke = execute("smoke", ["./probe", str(HERE / "a.trace"), "warm", "21391", "smoke"], 180)
        assert "PASS smoke trace_rows=252 validations=24" in smoke
        print(smoke.strip())
        for tag, seed in SEEDS.items():
            response = execute(
                tag, ["./probe", str(HERE / (tag + ".trace")), tag, str(seed), "full"], 900
            )
            assert "PASS full trace_rows=252 validations=144" in response
            print(response.strip())
        analyze(folder)
        (folder / "COMPLETE").write_text("Two complete unprofiled processes.\n")
    except Exception as ex:
        (folder / "FAILED.txt").write_text(str(ex), encoding="utf8")
        raise
    finally:
        files = [f for f in folder.iterdir() if f.is_file() and f.name != "probe"]
        files += [p for p in paths if p.exists()]
        path = folder.with_suffix(".zip")
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, f.name)
            z.writestr("SHA256SUMS", "".join(digest(f) + "  " + f.name + "\n" for f in files))
        print("证据包", path)
    return folder


if __name__ == "__main__":
    run()
