"""Build two checked CUDA includes from pinned vLLM sources. No downloads by default."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".build" / "r5"
SOURCE = "csrc/hisparse_kernels.cu"
PINS = {
    "main": ("4a2c723e0c5d83b5d08f5632f4e572add4d4c86a", "69494c043fd6d5d7fe146403a30a393ea1193ed2"),
    "pr": ("d5e599e64ac36cdee9b632263c2d637f12ce950d", "cb479f3d87ee2d02e31611f350956c0ae79c80ce"),
}


def extract(raw, name, sha):
    # Match Git's raw blob identity before extracting any code.
    if hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != sha:
        raise ValueError(f"{name}: not the pinned upstream file")
    src = raw.decode("utf-8")
    common = src[src.index("constexpr int kWarpSize"):src.index("#define HISPARSE_BALLOT")]
    small = src.index("// Copy one row of")
    begin = src.index("constexpr int kCopyVecsPerLane") if name == "pr" else small
    helpers = src[begin:src.index("// In-place inclusive scan", begin)]
    body = src[src.index("__global__ void hisparse_gather_compact_kernel("):]
    kernel = body[:body.index("\n}\n") + 3]
    launch = src[src.index("void hisparse_gather_compact(torch"):]
    launch = launch[launch.index("  constexpr int kBlockSize"):launch.index("  const int32_t hot_block_size")]
    text = src[:src.index("//\n")] + common + helpers + kernel
    text += "inline void invoke(const char* h, char* d, const int* src, const int* dst,\n"
    text += "    const int* counts, int nslots, int row_bytes, int top_k, int num_rows, cudaStream_t stream) {\n"
    text += launch
    text += """  hisparse_gather_compact_kernel<<<grid, kBlockSize, 0, stream>>>(
      h, d, src, dst, counts, nslots, nslots, row_bytes, 64LL * row_bytes, 64, top_k, num_rows);
}
#undef HISPARSE_LOAD_CG
#undef HISPARSE_STORE_CG
#undef HISPARSE_TRAP
"""
    return text.encode(), (common, helpers[helpers.index("// Zero one row"):], kernel, launch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=OUT / "sources")
    parser.add_argument("--fetch", action="store_true", help="Use gh to read missing pinned source files")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {}
    manifest = {}
    for name, (commit, blob) in PINS.items():
        path = args.sources / (name + ".cu")
        if not path.exists() and args.fetch:
            raw = subprocess.check_output(["gh", "api", "-H", "Accept: application/vnd.github.raw+json",
                                           f"repos/vllm-project/vllm/contents/{SOURCE}?ref={commit}"])
            extract(raw, name, blob)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        if not path.is_file():
            parser.error(f"missing {path}. Use --fetch or supply the pinned files.")
        inc, parts[name] = extract(path.read_bytes(), name, blob)
        (OUT / f"v_{name}.cuh").write_bytes(inc)
        manifest[name] = dict(commit=commit, file=SOURCE, blob=blob,
                              include_sha256=hashlib.sha256(inc).hexdigest())
    if parts["main"] != parts["pr"]:
        raise ValueError("common code or launch changed between builds")
    (OUT / "pins.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Pinned compact gather bodies, helpers outside the row copy, and launch geometries agree.")


if __name__ == "__main__":
    main()
