#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
bin="${NVCC:-$(command -v nvcc || true)}"
[[ -x "$bin" ]] || { echo 'Set NVCC to the installed compiler' >&2; exit 1; }
p="$(dirname "$(dirname "$bin")")"
mkdir -p .build
# Reuse the measured writer code without the previous executable's main().
sed '/^int main(int argc/,$d' round4/cycle.cu > .build/cycle_body.cuh
"$bin" -std=c++17 -arch="${ARCH:-sm_120}" -O3 -lineinfo -I"$p/include" -L"$p/lib" -L"$p/lib64" \
    round4/dynamic/replay.cu -o .build/kv-dynamic
