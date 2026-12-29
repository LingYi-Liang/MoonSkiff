#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
nvcc="${NVCC:-$(command -v nvcc)}"
prefix="$(dirname "$(dirname "$nvcc")")"
out=.build/r5
test -f "$out/v_main.cuh" && test -f "$out/v_pr.cuh"
"$nvcc" --version | tail -n 2
"$nvcc" -std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_120}" -I"$prefix/include" -L"$prefix/lib" -L"$prefix/lib64" \
  -I"$out" -Xptxas=-v round5/locality.cu -o "$out/locality"
