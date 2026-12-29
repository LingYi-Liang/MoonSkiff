#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out="${1:?choose a new directory}"
bin=.build/r7/skew
mkdir "$out"
cp .build/r7/pins.json "$out/"
sha256sum round5/{locality.cu,prepare.py} round6/{dynamic.cu,prepare.py} \
    round7/{compute.cuh,prepare.py,refill.cuh,validation.cuh,PROTOCOL.md} \
    round7/skew/{check.cu,build.sh,run.sh,PROTOCOL.md} "$bin" >"$out/inputs.sha256"
for spec in 'G 10101' 'H 10401'; do
    read -r label seed <<< "$spec"
    dir="$out/$label"
    mkdir "$dir"
    date -u '+%FT%TZ' >"$dir/start"
    "$bin" "$seed" 24 "$dir" 2>"$dir/run.log"
    tail -2 "$dir/run.log"
    date -u '+%FT%TZ' >"$dir/end"
    if [[ "$label" = G ]]; then sleep 2; fi
done
