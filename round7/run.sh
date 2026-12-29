#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
out="${1:?choose a fresh output directory}"
mode="${2:-measure}"
if [[ "$mode" = measure ]]; then
    bin=.build/r7/overlap
    runs=("A 4101 24" "B 4401 24")
elif [[ "$mode" = trace ]]; then
    bin=.build/r7/trace
    runs=("T 4701 1" "U 4801 1")
else
    echo "expected measure or trace" >&2
    exit 2
fi
mkdir "$out"
cp .build/r7/pins.json "$out/"
sha256sum round5/{locality.cu,prepare.py} round6/{dynamic.cu,prepare.py} \
  round7/{build.sh,compute.cuh,overlap.cu,prepare.py,profile.cuh,refill.cuh,validation.cuh,run.sh,PROTOCOL.md} \
  "$bin" >"$out/inputs.sha256"
for spec in "${runs[@]}"; do
    read -r label seed n <<< "$spec"
    dir="$out/$label"
    mkdir "$dir"
    date -u '+%FT%TZ' >"$dir/start"
    "$bin" "$seed" "$n" "$dir" 2>"$dir/run.log"
    tail -n 2 "$dir/run.log"
    date -u '+%FT%TZ' >"$dir/end"
    if [[ "$label" = A || "$label" = T ]]; then sleep 2; fi
done
