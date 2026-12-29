#!/usr/bin/env bash
# Optional, separate from E/F timings. Same two traced patterns as T/U.
set -eu
cd "$(dirname "$0")/../.."
m="${1:?misses per request}"
out="${2:?fresh profile folder}"
case "$m" in 8|16|64) ;; *) exit 2 ;; esac
bin=".build/r7/m$m"
nvcc="${NVCC:-$(command -v nvcc)}"
tk="$(dirname "$(dirname "$nvcc")")"
lib="${CUDA_LIB_ROOT:-$tk}"
libdir="$lib/lib"
if [[ ! -f "$libdir/libcublas.so.13" ]]; then libdir="$lib/lib64"; fi
"$nvcc" -std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_120}" -I"$tk/include" -I"$lib/include" \
    -L"$tk/lib" -L"$tk/lib64" -L"$libdir" -Xlinker -rpath -Xlinker "$libdir" \
    -I"$bin" -I.build/r5 -I.build/r6 -I"$lib/extras/CUPTI/include" -L"$lib/extras/CUPTI/lib64" \
    -DTRACE_KERNELS round7/overlap.cu -l:libcublas.so.13 -l:libcupti.so.13 -o "$bin/trace"
mkdir "$out"
cp .build/r7/pins.json "$out/"
sha256sum round5/{locality.cu,prepare.py} round6/{dynamic.cu,prepare.py} \
  round7/{compute.cuh,overlap.cu,prepare.py,profile.cuh,refill.cuh,validation.cuh,PROTOCOL.md} \
  round7/density/{prepare.py,PROTOCOL.md,profile.sh} "$bin/trace" > "$out/inputs.sha256"
for spec in "T 4701" "U 4801"; do
    read -r label seed <<< "$spec"
    dir="$out/$label"
    mkdir "$dir"
    date -u '+%FT%TZ' >"$dir/start"
    "$bin/trace" "$seed" 1 "$dir" 2>"$dir/run.log"
    tail -2 "$dir/run.log"
    date -u '+%FT%TZ' >"$dir/end"
done
