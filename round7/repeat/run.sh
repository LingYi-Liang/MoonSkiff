#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out="${1:?choose a new output directory}"
bin=.build/r7/overlap
mkdir "$out"
cp .build/r7/pins.json "$out/"
sha256sum round5/{locality.cu,prepare.py} round6/{dynamic.cu,prepare.py} \
    round7/{build.sh,compute.cuh,overlap.cu,prepare.py,profile.cuh,refill.cuh,validation.cuh,run.sh,PROTOCOL.md} \
    round7/repeat/{PROTOCOL.md,run.sh} "$bin" >"$out/inputs.sha256"
for spec in 'C 5101' 'D 5401'; do
    read -r label seed <<< "$spec"
    dir="$out/$label"
    mkdir "$dir"
    date -u '+%FT%TZ' >"$dir/start"
    "$bin" "$seed" 24 "$dir" 2>"$dir/run.log"
    tail -n2 "$dir/run.log"
    date -u '+%FT%TZ' >"$dir/end"
    if [[ "$label" = C ]]; then sleep 2; fi
done
