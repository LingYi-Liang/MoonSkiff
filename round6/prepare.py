"""Create a checked CUDA-only subset of the vLLM residency and gather code."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".build/r6"
BASE = "d4d63d6ed69306619adcbe93dd72eb596b4e2312"
ALT = "d5e599e64ac36cdee9b632263c2d637f12ce950d"
KERNEL = "csrc/hisparse_kernels.cu"
INPUTS = {
    "main.cu": (BASE, KERNEL, "69494c043fd6d5d7fe146403a30a393ea1193ed2"),
    "pr.cu": (ALT, KERNEL, "cb479f3d87ee2d02e31611f350956c0ae79c80ce"),
    "cuda_compat.h": (BASE, "csrc/core/cuda_compat.h", "3be70a7afb459556bd2bb0810a2e1b3582ef6517"),
}


def read(path, fetch):
    commit, relative, blob = INPUTS[path.name]
    if not path.exists() and fetch:
        data = subprocess.check_output(
            ["gh", "api", "-H", "Accept: application/vnd.github.raw+json",
             f"repos/vllm-project/vllm/contents/{relative}?ref={commit}"]
        )
    elif path.is_file():
        data = path.read_bytes()
    else:
        raise FileNotFoundError(f"{path}: supply the pinned files locally or pass --fetch")
    if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != blob:
        raise ValueError(f"Unexpected blob at {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data.decode("utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, default=ROOT / ".build/r5/sources")
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    files = {name: read(args.sources / name, args.fetch) for name in INPUTS}
    # Both CUDA files have the same blob IDs as the two Round 5 inputs.
    subprocess.run([sys.executable, "-B", str(ROOT / "round5/prepare.py"),
                    "--sources", str(args.sources)], check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    src = files["main.cu"]
    compat = files["cuda_compat.h"].splitlines(keepends=True)
    cuda = src[:src.index("//\n")] + "".join(compat[68:72] + compat[82:83])
    cuda += src[src.index("constexpr int kWarpSize"):src.index("// Device address of a pinned")]
    cuda += src[src.index("__device__ __forceinline__ int32_t hash_slot"):src.index("// Prefill staging:")]
    for macro in ("VLLM_SHFL_SYNC_WIDTH", "VLLM_SHFL_UP_SYNC_WIDTH", "VLLM_BALLOT_SYNC_32",
                  "HISPARSE_BALLOT", "HISPARSE_LOAD_CG", "HISPARSE_STORE_CG", "HISPARSE_TRAP"):
        cuda += f"#undef {macro}\n"
    (OUT / "resident.cuh").write_bytes(cuda.encode())
    runner = (ROOT / "round5/locality.cu").read_text(encoding="utf8")
    (OUT / "primitives.cuh").write_bytes(runner[:runner.index("// Each logical miss")].encode())
    pins = {"sources": INPUTS, "resident_sha256": hashlib.sha256(cuda.encode()).hexdigest(),
            "runtime_blob": "30d37f0da1da4ce986d4814ed41bcfe9ddce6dcb"}
    (OUT / "pins.json").write_bytes((json.dumps(pins, indent=2) + "\n").encode())
    print("Verified resolver, shuffle/ballot definitions and compact gather pins.")


if __name__ == "__main__":
    main()
