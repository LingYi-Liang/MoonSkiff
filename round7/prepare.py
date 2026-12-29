"""Reuse the pinned CUDA resolver and compile only device-path test fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / ".build" / "r7"
PIN = "5259aa0aff8e73ccce547c7593114587bc0e1727"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--sources", type=Path, default=ROOT / ".build/r5/sources")
    args = parser.parse_args()
    cmd = [sys.executable, "-B", str(ROOT / "round6/prepare.py"), "--sources", str(args.sources)]
    if args.fetch:
        cmd.append("--fetch")
    subprocess.run(cmd, check=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    pins = json.loads((ROOT / ".build/r6/pins.json").read_bytes())
    # The main kernel, compatibility macros and runtime blobs are unchanged
    # at this pin. The PR variant is still the original Round 5 pin.
    for name in ("main.cu", "cuda_compat.h"):
        pins["sources"][name][0] = PIN

    def source(path, expected):
        b = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(b).hexdigest() != expected:
            raise ValueError(f"changed fixture: {path}")
        return b.decode()

    # Reuse the exact state generator, initialization, grid dimensions, and
    # launch arguments. Remove all Round 6 host-plan paths, including oracle
    # construction. Only a CPU correctness reference is left in Trace.
    code = source("round6/dynamic.cu", "3cd9c4c02be71c4a65ec6d325bcabf50b20d1b1c1bab65d36c9bc75b30c4bbbc")
    a = code.index("struct Descriptors")
    b = code.index("    vector<int> logical, expected")
    code = code[:a] + "struct Trace {\n" + code[b:]
    code = code.replace("last_tags, view;", "last_tags;")
    code = code.replace("    vector<Descriptors> known;\n    vector<int> joint;\n", "")
    code = code.replace(",view(Plen),joint(Steps)", "")
    a = code.index("        for(int t=0;t<Steps;t++) {", code.index("source_hash=digest"))
    code = code[:a] + "    }\n};\n\n" + code[code.index("struct Bench {"):]
    code = code.replace("    Descriptors list{Slots};\n", "")
    code = code[:code.index("    void pack()")] + code[code.index("    void validate(int t)"):]
    code = code[:code.index("    // Event probes")] + code[code.index("    ~Bench()"):code.index("void campaign(")] + "}\n"
    code = code[:code.index("// Dense slab:")] + code[code.index("// Validate the resolved"):]
    # The original byte probe contains NaNs when interpreted as BF16. Give
    # both halves finite signs/mantissas with exponents corresponding to 0.5.
    code = code.replace("return x^(x>>16);", "return ((x^(x>>16)) & 0x807f807fu) | 0x3f003f00u;")
    if any(x in code for x in ("Descriptors", "tr.known", "batch.issue", "cudaMemcpyBatchAsync")):
        raise ValueError("Unexpected host planning in generated fixture")
    (BUILD / "runner.cuh").write_bytes(code.encode())
    pins["fixture_sha256"] = hashlib.sha256(code.encode()).hexdigest()
    (BUILD / "pins.json").write_bytes((json.dumps(pins, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
