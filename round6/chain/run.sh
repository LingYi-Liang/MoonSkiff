#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out="${1:?supply a fresh output directory}"
nvcc="${NVCC:-$(command -v nvcc)}"
prefix="$(dirname "$(dirname "$nvcc")")"
bin=.build/r6/chain
{ sed '/^void campaign(/,$d' round6/dynamic.cu; echo '}'; } > .build/r6/engine.cuh
"$nvcc" -std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_120}" -I"$prefix/include" -L"$prefix/lib" -L"$prefix/lib64" \
    -I.build/r5 -I.build/r6 round6/chain/chain.cu -o "$bin"
mkdir "$out"
sha256sum round5/{locality.cu,prepare.py} round6/{dynamic.cu,prepare.py} round6/chain/{chain.cu,PROTOCOL.md,run.sh} "$bin" > "$out/inputs.sha256"
for spec in "C 2701" "D 3001"; do
    read -r label seed <<< "$spec"
    date -u '+%FT%TZ' > "$out/$label.start"
    "$bin" "$seed" 24 > "$out/$label.csv" 2>"$out/$label.log"
    tail -2 "$out/$label.log"
    date -u '+%FT%TZ' > "$out/$label.end"
    if [[ "$label" = C ]]; then sleep 2; fi
done
