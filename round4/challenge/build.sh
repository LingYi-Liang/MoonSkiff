#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
bin="${NVCC:-$(command -v nvcc || true)}"
[[ -x "$bin" ]] || { echo 'Set NVCC to the installed compiler' >&2; exit 1; }
p="$(dirname "$(dirname "$bin")")"
mkdir -p .build
"$bin" -std=c++17 -arch="${ARCH:-sm_120}" -O3 -lineinfo -I"$p/include" -L"$p/lib" -L"$p/lib64" \
    --shared -Xcompiler=-fPIC --cudart=shared round4/challenge/paths.cu -o .build/kv-paths.so
