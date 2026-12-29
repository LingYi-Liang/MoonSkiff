#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out="${1:?pass a fresh output directory}"
mkdir "$out"
cp .build/r5/pins.json "$out/"
bin=.build/r5/locality
sha256sum round5/{locality.cu,PROTOCOL.md,prepare.py,build.sh} round5/repeat/{PROTOCOL.md,run.sh} "$bin" > "$out/inputs.sha256"
for spec in 'E 1101' 'F 1401'; do
    read -r phase seed <<< "$spec"
    date -u '+%FT%TZ' > "$out/$phase.start"
    "$bin" "$seed" 24 3 16 > "$out/$phase.csv" 2> "$out/$phase.log"
    tail -2 "$out/$phase.log"
    date -u '+%FT%TZ' > "$out/$phase.end"
    if [[ "$phase" = E ]]; then sleep 2; fi
done
