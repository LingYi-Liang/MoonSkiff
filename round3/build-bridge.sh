#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
bin="${NVCC:-$(command -v nvcc || true)}"
[[ -x "$bin" ]] || { echo "An installed CUDA compiler is required" >&2;exit 1; }
p="$(dirname "$(dirname "$bin")")"
mkdir -p .build
"$bin" -std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_120}" -I"$p/include" -L"$p/lib" -L"$p/lib64" round3/bridge.cu -o .build/r2-bridge
