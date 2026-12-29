#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
nvcc="${NVCC:-$(command -v nvcc)}"
prefix="$(dirname "$(dirname "$nvcc")")"
"$nvcc" --version | tail -n 2
"$nvcc" -std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_120}" -I"$prefix/include" -L"$prefix/lib" -L"$prefix/lib64" \
    -I.build/r5 -I.build/r6 -Xptxas=-v round6/dynamic.cu -o .build/r6/dynamic
