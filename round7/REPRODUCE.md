# Replay the GPU-resident HiSparse experiment

## Offline analysis

From the repository root run the commands below with Python 3.12 or later.
The numerical analysis is standard library only. No model or GPU is required.

```sh
python3 -B round7/analyze.py
python3 -B round7/analyze.py --repeat
python3 -B round7/timeline.py
python3 -B round7/holdout/check.py
python3 -B round7/skew/analyze_skew.py
for m in 8 16 64; do
    python3 -B round7/analyze.py --misses "$m"
    python3 -B round7/timeline.py --misses "$m"
done
```

The root `verify.py` also checks the manifest. Recomputing tables can detect
archive or analysis changes. Device outputs must be rechecked on a GPU.

## Build

The CUDA programs ran on one RTX 5070 Ti, Windows driver 621.01, WSL2,
NVCC 13.0.88, cuBLAS 13.1.1 and CUDA 13 CUPTI. Clocks were not locked.
No GPU code was executed by Python. Run the shell commands from the
repository root. A fresh checkout needs the three Apache-2.0 vLLM source
files listed in [the pinned manifest](raw/pins.json) in `.build/r5/sources`.
Get them with GitHub CLI via `python3 -B round7/prepare.py --fetch` or
provide the same Git blobs yourself. Earlier Round 6 cache entries work.
The device code and NVIDIA shuffle macros are checked before extraction.

```sh
export CUDA_VISIBLE_DEVICES=0 ARCH=sm_120
export NVCC="$(command -v nvcc)"
export CUDA_LIB_ROOT="$(dirname "$(dirname "$NVCC")")"
python3 -B round7/prepare.py
bash round7/build.sh
mkdir -p replays/smoke
.build/r7/overlap 73 1 replays/smoke
```

Set `CUDA_LIB_ROOT` to the CUDA 13 cuBLAS installation prefix instead
when using a split toolkit. It must have include and lib (or lib64)
directories. Make the shared libraries available in the loader path.
Tracing is in a separate binary. Set `WITH_CUPTI=0` at build time for
timing only. The trace reader targets CUDA 13 kernel activity records.
Allow host RAM for four independent pinned stores of about 288 MiB each,
and several GiB of free VRAM. Use an idle GPU for comparisons.

## Fresh data

Use a new directory on every run. Both A/B and C/D use the same binary.
Only A/B is the original primary result. The follow-up scripts expect the
base build and a successful smoke run. The trajectories are synthetic.
A run includes two streams, per-step dependencies, numerical checks and a
fault control. A/B also includes a separate comparison of every linked
step across all parallel arms against the serial reference at startup.

```sh
bash round7/run.sh replays/primary measure
python3 -B round7/analyze.py --raw replays/primary --out replays/primary/stats
bash round7/run.sh replays/trace trace
python3 -B round7/timeline.py --raw replays/trace --out replays/trace/stats
bash round7/repeat/run.sh replays/repeat
python3 -B round7/analyze.py --repeat --raw replays/repeat --out replays/repeat/stats
bash round7/holdout/run.sh replays/holdout
python3 -B round7/holdout/check.py --raw replays/holdout --out replays/holdout/stats

bash round7/skew/build.sh
bash round7/skew/run.sh replays/skew
python3 -B round7/skew/analyze_skew.py --raw replays/skew --out replays/skew/stats

python3 -B round7/density/prepare.py
bash round7/density/build.sh
for m in 8 16 64; do
    bash round7/density/run.sh "$m" "replays/m$m"
    python3 -B round7/analyze.py --misses "$m" --raw "replays/m$m" --out "replays/m$m/stats"
    # Optional evidence pass. Each density needs a separate CUPTI build.
    bash round7/density/profile.sh "$m" "replays/t$m"
    python3 -B round7/timeline.py --misses "$m" --raw "replays/t$m" --out "replays/t$m/stats"
done
```

For host telemetry, sample `nvidia-smi` in a separate terminal during the run.
The original CSVs use a UTC timestamp supplied by the host and the following
fields sampled about once a second. Values are whole-device observations.

```sh
nvidia-smi -i 0 --query-gpu=timestamp,name,driver_version,temperature.gpu,utilization.gpu,memory.used,clocks.sm,pcie.link.gen.current,pcie.link.width.current,power.draw --format=csv -l 1
```

## Review the evidence

- `samples.csv` records trajectory means, not individual token latency.
  Event and wall intervals include the same 28 graph replays and logical
  input staging. The host waits for the final stream join. There is no
  per-step CPU round trip in timing.
- `numeric.csv` records independent FP64 checks. The attention validator
  reads the synthetic original host rows by logical ID. Each GEMM comparison
  uses the actual BF16 operands, not an end-to-end FP64 transformer.
- `timing.csv` reports campaign medians. `pairs.csv` reports paired savings
  of the first method relative to the second. The same convention applies
  to `schedules.csv`. `choices.csv` separates nominal from clear winners.
- GPU markers bound the 28-step CUPTI windows. `timeline.csv` reports medians
  over steps per trace. The overlap fraction uses the union of follower
  activity intervals as its denominator. Overlap is not a hardware utilization
  counter. Per-kernel instrumentation is absent in primary timing.
