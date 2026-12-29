#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out="${1:?pass a fresh output directory}"
bin=.build/r5
nvcc="${NVCC:-$(command -v nvcc)}"
prefix="$(dirname "$(dirname "$nvcc")")"
sed '/^int main(int argc/,$d' round5/locality.cu > "$bin/runner.cuh"
"$nvcc" -std=c++17 -O3 -lineinfo -arch="${ARCH:-sm_120}" -I"$prefix/include" -L"$prefix/lib" -L"$prefix/lib64" \
  -I"$bin" round5/control/repeat.cu -o "$bin/repeat"
mkdir "$out"
cp "$bin/pins.json" "$out/"
sha256sum round5/locality.cu round5/prepare.py round5/control/{repeat.cu,PROTOCOL.md,run.sh} "$bin/repeat" > "$out/inputs.sha256"
for spec in 'C 701' 'D 901'; do
    read -r phase seed <<< "$spec"
    date -u '+%FT%TZ' > "$out/$phase.start"
    "$bin/repeat" "$seed" 24 > "$out/$phase.csv" 2> "$out/$phase.log"
    tail -2 "$out/$phase.log"
    date -u '+%FT%TZ' > "$out/$phase.end"
    if [[ "$phase" = C ]]; then sleep 2; fi
done
