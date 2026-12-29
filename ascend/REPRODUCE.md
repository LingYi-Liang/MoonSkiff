# Replay on Ascend

Run these commands from the repository root. The [experiment design](README.md) describes what each number measures. A full comparison with the archived CUDA trial order uses the supplied plans.

## Verify without a card

Python 3.12, standard library only. The top-level command covers both Ascend studies and all seven CUDA studies.

```sh
python3 -B -X utf8 verify.py
```

To check just the Ascend paths, including agreement with the CUDA tables, run

```sh
python3 -B -X utf8 ascend/check.py
python3 -B -X utf8 ascend/check_trace.py
```

The checker verifies recorded outputs. It does not execute a CUDA or NPU kernel. CI additionally runs `python3 -B ascend/host_check.py` to rebuild the schedules and the FP64 reference with g++. The following Bash commands show the individual checks. These host builds use no accelerator headers. We reproduced the archived files with g++ 13.3 and libstdc++ on x86-64 Linux. A different standard library can change the shuffle order, and libm can change the last digits. Keep the original plans for matched comparisons.

```bash
set -eu
tmp=$(mktemp -d)
g++ -std=c++17 -O3 ascend/attention/draw.cpp -o "$tmp/draw"
g++ -std=c++17 -O3 -DHOST_ONLY ascend/attention/replay.cpp -o "$tmp/reference"
g++ -std=c++17 -O3 -DHOST_CHECK ascend/copy/probe.cpp -o "$tmp/check-copy"
"$tmp/draw" 47189 > "$tmp/a.plan"
"$tmp/draw" 61253 > "$tmp/b.plan"
for tag in a b; do
    cmp "$tmp/$tag.plan" "ascend/attention/$tag.plan"
    "$tmp/reference" "$tmp/$tag.plan" "$tmp/$tag.ref"
    cmp "$tmp/$tag.ref" ascend/attention/raw/reference.csv
done
"$tmp/check-copy" round4/dynamic/raw/a/geometry.csv unused 47189 host
"$tmp/check-copy" round4/dynamic/raw/b/geometry.csv unused 61253 host
```

## Device measurements

The tested combination is an Ascend 910B2, Linux aarch64, CANN 9.1.0, g++ 11.4 and Python 3.12.16. See the recorded [attention](attention/record.json) and [copy-only](copy/record.json) versions. Use a CANN development installation with its environment loaded, logical device 0 available, `ASCEND_HOME_PATH` set, and `npu-smi`, `g++` and `bisheng` on PATH. The attention driver checks for 910B2. The device code targets `dav-2201`. Nothing here installs a package or downloads weights. Use a fresh, writable, executable directory on each run. Run one benchmark at a time on an otherwise idle card.

### Full cycle with attention

```bash
set -eu
repo="$PWD"
mkdir -p replays
job=$(mktemp -d "$repo/replays/ascend-attention.XXXXXX")
cp ascend/attention/{a.plan,b.plan,native.asc,replay.cpp,controller.py} "$job/"
(
    cd "$job"
    python3 -B -u controller.py prepare
    python3 -B -u controller.py formal
)
python3 -B -X utf8 ascend/check.py --run "$job"
printf 'Results in %s\n' "$job/results"
```

`prepare` builds the writer, attention and host driver, runs the numerical and missing-KV controls, and tests R=1 and 16. `formal` checks the prepared files, runs A then B and writes a private evidence archive. Use the results in the new directory for your machine. The archived acceptance rule applies to these two complete processes, with no outlier filtering. Compare your own batched and individual timings before drawing any cross-machine conclusion.

For the optional independent diagnostic, keep the same shell and run after `formal` has finished.

```bash
(
    cd "$job"
    msprof --application="./replay a.plan profile_check trace" --output=./prof --runtime-api=on --task-time=on
)
```

### Copy-only control

This is a separate experiment. It has a single stream and no writer or attention. It deliberately builds the same descriptor lists for all four arms.

```bash
set -eu
mkdir -p replays
copy_job=$(mktemp -d "$PWD/replays/ascend-copy.XXXXXX")
cp ascend/copy/{run.py,probe.cpp} "$copy_job/"
for tag in a b; do
    cp "round4/dynamic/raw/$tag/geometry.csv" "$copy_job/$tag.trace"
done
(
    cd "$copy_job"
    python3 -B -u run.py
)
```

The controller prints the name of the ZIP even on failure. Use only runs with `COMPLETE`, successful smoke and full checks, and 1,008 measurements per process. For a separate trace, enter the newly created evidence directory containing the executable and run `msprof --application="./probe ../a.trace profiled 21391 smoke" --output=./profile --runtime-api=on --task-time=on`.

## Public data boundary

The archive includes the executed source, numeric records and validation logs, plus two reduced timeline tables. The comparison uses the original unprofiled records. The tables in [traces](traces/) are filtered diagnostics. The [exporter](export_trace.py) maps matched host calls to sequential numbers, subtracts the first retained timestamp, and keeps only task category, relative times, submission mode and reported copy fields. Empty fields do not apply. For the batch records `reported_bytes=0` and `reported_direction=other` reflect missing size and direction metadata, even though the data checks passed.

To make a comparable extract locally, point the exporter at the generated `msprof_*.json` timeline from a single run.

```sh
python3 -B ascend/export_trace.py path/to/msprof_timeline.json replays/my-trace.csv
```

The exporter expects the recorded CANN schema and kernel names. A new runtime or compiler may change them. The archive checker expects the original trace geometry, so keep new extracts separate. Full profiler archives, runtime databases, device topology, host paths, and account details stay outside the public distribution. Review all files in your own replay directory before sharing.
