#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
nvcc_bin="${NVCC:-$(command -v nvcc || true)}"
[[ -x "$nvcc_bin" ]] || { echo 'Set NVCC to an existing CUDA Toolkit nvcc' >&2; exit 1; }
prefix="$(dirname "$(dirname "$nvcc_bin")")"
mkdir -p .build
"$nvcc_bin" -std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_120}" -I"$prefix/include" -L"$prefix/lib" -L"$prefix/lib64" src/ablation.cu -o .build/ablation
