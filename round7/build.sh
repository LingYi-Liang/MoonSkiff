#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
bin=.build/r7
nvcc="${NVCC:-$(command -v nvcc)}"
tk="$(dirname "$(dirname "$nvcc")")"
lib="${CUDA_LIB_ROOT:-$tk}"
libdir="$lib/lib"
if [[ ! -f "$libdir/libcublas.so.13" ]]; then libdir="$lib/lib64"; fi
"$nvcc" --version | tail -n2
flags=(-std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_120}" -I"$tk/include" -I"$lib/include" -L"$tk/lib" -L"$tk/lib64" -L"$libdir" -Xlinker -rpath -Xlinker "$libdir" -I.build/r5 -I.build/r6 -I"$bin")
"$nvcc" "${flags[@]}" -Xptxas=-v round7/overlap.cu -l:libcublas.so.13 -o "$bin/overlap"
if [[ "${WITH_CUPTI:-1}" = 1 ]]; then
    "$nvcc" "${flags[@]}" -DTRACE_KERNELS -I"$lib/extras/CUPTI/include" -L"$lib/extras/CUPTI/lib64" \
        round7/overlap.cu -l:libcublas.so.13 -l:libcupti.so.13 -o "$bin/trace"
fi
