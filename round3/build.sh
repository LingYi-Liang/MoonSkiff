#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
bin="${NVCC:-$(command -v nvcc || true)}"
[[ -x "$bin" ]] || { echo 'Set NVCC to an installed CUDA compiler' >&2; exit 1; }
root="$(dirname "$(dirname "$bin")")"
mkdir -p .build
"$bin" -O3 -lineinfo -std=c++17 -arch="${ARCH:-sm_120}" -I"$root/include" -L"$root/lib" -L"$root/lib64" --shared -Xcompiler=-fPIC --cudart=shared round3/fixed.cu -o .build/kv-fixed.so
