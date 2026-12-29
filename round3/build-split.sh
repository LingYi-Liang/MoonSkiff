#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
bin="${NVCC:-$(command -v nvcc || true)}"
[[ -x "$bin" ]] || { echo 'Set NVCC to an installed CUDA compiler' >&2; exit 1; }
p="$(dirname "$(dirname "$bin")")"
mkdir -p .build
"$bin" -std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_120}" -I"$p/include" -L"$p/lib" -L"$p/lib64" round3/split.cu -o .build/r3-split
