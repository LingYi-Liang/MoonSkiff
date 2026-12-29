# Dynamic compact refill · reproduction

From the repository root run `python3 -B verify.py` to verify the archive
and recompute all six studies, without a GPU. To recheck just Round 6, run the two commands below.

```sh
python3 -B round6/analyze.py
python3 -B round6/chain/stats.py
```

## GPU build

A/B and C/D ran on a single RTX 5070 Ti (sm_120) in WSL2, Windows driver
621.01, CUDA 13.0.88, C++17. Host telemetry is in [A/B](telemetry.csv)
and [C/D](chain/telemetry.csv). The desktop was shared. These are
whole-GPU samples at roughly one-second intervals. The test uses about
288 MiB of pinned KV storage plus pinned indices and device buffers. It
needs mapped pinned memory and CUDA 13 batched copies.

The CUDA resolver and compact gather come from
[vLLM d4d63d6e](https://github.com/vllm-project/vllm/blob/d4d63d6ed69306619adcbe93dd72eb596b4e2312/csrc/hisparse_kernels.cu#L351-L863).
The alternative row copy comes from
[PR #77386](https://github.com/vllm-project/vllm/pull/77386). Both CUDA
files are byte-identical to the corresponding Round 5 inputs. All three
upstream files have their Git blob IDs checked by [prepare.py](prepare.py).
Apache-2.0 vLLM source files are retrieved separately and their notices
are retained in generated includes. Supply these raw files with LF endings
under `.build/r5/sources`.

- [main.cu](https://raw.githubusercontent.com/vllm-project/vllm/d4d63d6ed69306619adcbe93dd72eb596b4e2312/csrc/hisparse_kernels.cu)
- [pr.cu](https://raw.githubusercontent.com/vllm-project/vllm/d5e599e64ac36cdee9b632263c2d637f12ce950d/csrc/hisparse_kernels.cu)
- [cuda_compat.h](https://raw.githubusercontent.com/vllm-project/vllm/d4d63d6ed69306619adcbe93dd72eb596b4e2312/csrc/core/cuda_compat.h)

The original checkout has the local cache. In another checkout, optionally
run `python3 -B round6/prepare.py --fetch` using GitHub CLI to get missing
files. No model, runtime wheel, PyTorch or network is needed for a cached build.

```sh
export CUDA_VISIBLE_DEVICES=0 ARCH=sm_120
export NVCC="$(command -v nvcc)"
python3 -B round6/prepare.py
bash round6/build.sh
.build/r6/dynamic 31 1 .build/r6/check-diag.csv > .build/r6/check.csv
mkdir -p replays
bash round6/run.sh replays/r6-primary
python3 -B round6/analyze.py --raw replays/r6-primary --out replays/r6-primary/stats
bash round6/chain/run.sh replays/r6-chain
python3 -B round6/chain/stats.py --raw replays/r6-chain --out replays/r6-chain/stats
```

Each shell driver requires a fresh output directory. The timed code uses
native CUDA streams and events. The runner mirrors the
[upstream launch and layout](https://github.com/vllm-project/vllm/blob/d4d63d6ed69306619adcbe93dd72eb596b4e2312/csrc/hisparse_kernels.cu#L1277-L1356)
for one non-speculative query per request, specializing the 64-row block,
1,024-thread resolver and a 512-thread compact gather. For this card the
resolver used 8,193 hash entries and 75,300 bytes of dynamic shared memory.
Its optional device lookup table is absent. The live host algorithms and
Wide are MoonSkiff comparisons. Python, Torch validation, extra layers,
attention and service queueing are outside the measurement.

Each wall row in A/B is a separate step. In the probe tables, pack_interval_us
for full is an empty CUDA event bracket. Use the wall table to compare arms,
not the sum of component medians. The C/D table has one amortized timing per
chain. [Protocol](PROTOCOL.md) · [Chain protocol](chain/PROTOCOL.md)
