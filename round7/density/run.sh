#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
m="${1:?missing miss count}"
out="${2:?choose a new output directory}"
case "$m" in 8) offset=0 ;; 16) offset=1000 ;; 64) offset=2000 ;; *) exit 2 ;; esac
bin=".build/r7/m$m/overlap"
mkdir "$out"
cp .build/r7/pins.json "$out/"
sha256sum round5/{locality.cu,prepare.py} round6/{dynamic.cu,prepare.py} \
    round7/{build.sh,compute.cuh,overlap.cu,prepare.py,profile.cuh,refill.cuh,validation.cuh,run.sh,PROTOCOL.md} \
    round7/density/{PROTOCOL.md,prepare.py,build.sh,run.sh} "$bin" >"$out/inputs.sha256"
for label in E F; do
    seed=$((6101+offset))
    if [[ "$label" = F ]]; then seed=$((6401+offset)); fi
    dir="$out/$label"
    mkdir "$dir"
    date -u '+%FT%TZ' >"$dir/start"
    "$bin" "$seed" 24 "$dir" 2>"$dir/run.log"
    tail -n2 "$dir/run.log"
    date -u '+%FT%TZ' >"$dir/end"
    if [[ "$label" = E ]]; then sleep 2; fi
done
