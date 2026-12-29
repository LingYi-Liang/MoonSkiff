#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out="${1:?supply a fresh directory}"
bin=.build/r7/overlap
mkdir "$out"
mkdir "$out/V"
cp .build/r7/pins.json "$out/"
sha256sum round5/{locality.cu,prepare.py} round6/{dynamic.cu,prepare.py} \
  round7/{build.sh,compute.cuh,overlap.cu,prepare.py,profile.cuh,refill.cuh,validation.cuh,run.sh,PROTOCOL.md} \
  round7/holdout/{PROTOCOL.md,run.sh} "$bin" >"$out/inputs.sha256"
date -u '+%FT%TZ' >"$out/V/start"
"$bin" 9101 24 "$out/V" 2>"$out/V/run.log"
tail -n 2 "$out/V/run.log"
date -u '+%FT%TZ' >"$out/V/end"
