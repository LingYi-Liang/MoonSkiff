#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
nvcc="${NVCC:-$(command -v nvcc)}"
tk="$(dirname "$(dirname "$nvcc")")"
lib="${CUDA_LIB_ROOT:-$tk}"
libdir="$lib/lib"
if [[ ! -f "$libdir/libcublas.so.13" ]]; then libdir="$lib/lib64"; fi
for m in 8 16 64; do
    out=".build/r7/m$m"
    "$nvcc" -std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_120}" -I"$tk/include" -I"$lib/include" \
      -L"$tk/lib" -L"$tk/lib64" -L"$libdir" -Xlinker -rpath -Xlinker "$libdir" \
      -I"$out" -I.build/r5 -I.build/r6 round7/overlap.cu -l:libcublas.so.13 -o "$out/overlap"
done
