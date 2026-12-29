# Reproduce Round 5

From the repository root on Linux or WSL2, use a CUDA 13 toolkit with
`cudaMemcpyBatchAsync`, a C++17 host compiler, Python 3.12+ for analysis, and a
CUDA device that supports mapped pinned memory. The recorded runs used one
RTX 5070 Ti, Windows driver 621.01, CUDA compiler 13.0.88, CUDA runtime 13000
and `sm_120`. The timed code is standalone C++/CUDA with native device code
from the two source pins. No wheel, Python dispatch or model is timed.
The original CUDA bodies are Apache-2.0 code from vLLM. The source material
is retrieved separately, with attribution preserved in the extracted files.

## Verify saved results

```sh
python3 -B round5/analyze.py
python3 -B round5/analyze.py --control
python3 -B round5/analyze.py --repeat
```

The root `verify.py` also checks the archive hashes. This recovers the tables
from saved measurements and checks the logged counts. To check device outputs
again, actually rerun the binaries.

## Build

The only extra source input is `csrc/hisparse_kernels.cu` at two commits.
Save the raw files with LF endings to `.build/r5/sources/` as
[main.cu](https://raw.githubusercontent.com/vllm-project/vllm/4a2c723e0c5d83b5d08f5632f4e572add4d4c86a/csrc/hisparse_kernels.cu)
and [pr.cu](https://raw.githubusercontent.com/vllm-project/vllm/d5e599e64ac36cdee9b632263c2d637f12ce950d/csrc/hisparse_kernels.cu).
Alternatively use `python3 -B round5/prepare.py --fetch` with GitHub CLI.
The preparer verifies the source Git blob IDs and refuses a mismatch.
Both sources are already cached in the original local checkout. The upstream
CUDA file, benchmark driver and resolver had the same three blob IDs at the
later main snapshot `d4d63d6ed69306619adcbe93dd72eb596b4e2312`.

```sh
export CUDA_VISIBLE_DEVICES=0
export NVCC="$(command -v nvcc)" ARCH=sm_120
python3 -B round5/prepare.py
bash round5/build.sh
.build/r5/locality 71 1 1 4 > .build/r5/smoke.csv
```

`prepare.py` extracts vLLM's 32-lane constants, load/store definitions,
row functions, compact gather kernel and launch-grid calculations. The
C++ entry passes the fixed geometry and stream in place of Torch's tensor
checks and dispatch. PR #77386's separate launch-bounds change to the
non-compact gather plan is outside this measurement.

## Rerun

Use a fresh path for each campaign. The shell drivers do not replace prior
raw directories. Recalculate the primary grid first. C/D and E/F have
separate protocols. Reuse the same primary executable for E/F.

```sh
mkdir -p replays
bash round5/run.sh replays/primary
python3 -B round5/analyze.py --raw replays/primary --out replays/primary/stats
bash round5/control/run.sh replays/control
python3 -B round5/analyze.py --control --raw replays/control --out replays/control/stats
bash round5/repeat/run.sh replays/repeat
python3 -B round5/analyze.py --repeat --raw replays/repeat --out replays/repeat/stats
```

Each arm is validated before timing in every cell and seed. Timing uses
16 back-to-back launches after three warmups. `event_us` divides the CUDA
event interval by 16, including any stream gaps. `wall_us` also includes
event recording, CPU submission and the final wait, amortized over 16.
Neither estimates a single online request's latency. Host batches are
prepared outside timing, including the coalescing step.

The archived `telemetry.csv` files came from a separate host query to
`nvidia-smi` roughly once per second. Temperature is in °C, memory in MiB,
frequency in MHz, utilization in percent and power in W. They include other
desktop activity. To observe another run, use a separate host terminal and
stop sampling when the command ends.

```sh
nvidia-smi -i 0 --query-gpu=timestamp,name,driver_version,temperature.gpu,utilization.gpu,memory.used,clocks.sm,pcie.link.gen.current,pcie.link.width.current,power.draw --format=csv -l 1
```
