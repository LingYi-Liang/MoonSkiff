#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
out="${1:?supply a fresh output directory}"
bin=.build/r6/dynamic
mkdir "$out"
cp .build/r6/pins.json "$out/"
sha256sum round5/{locality.cu,prepare.py} round6/{dynamic.cu,PROTOCOL.md,prepare.py,build.sh,run.sh} "$bin" > "$out/inputs.sha256"
for spec in "A 2101" "B 2401"; do
    read -r label seed <<< "$spec"
    date -u '+%FT%TZ' > "$out/$label.start"
    "$bin" "$seed" 24 "$out/$label-probes.csv" > "$out/$label.csv" 2>"$out/$label.log"
    tail -2 "$out/$label.log"
    date -u '+%FT%TZ' > "$out/$label.end"
    if [[ "$label" = A ]]; then sleep 2; fi
done
