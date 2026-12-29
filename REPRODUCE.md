# Reproduction

For the headline comparison, see [CUDA Round 4](#write-and-eviction-round-4) and [Ascend C on 910B2](ascend/REPRODUCE.md). The two measured paths use the same page maps and trial order.

For sparse refill, see [Round 5 static plans](round5/REPRODUCE.md), [Round 6 dynamic plans](round6/REPRODUCE.md) and [Round 7 overlap with attention and GEMM](round7/REPRODUCE.md). The top-level verifier includes all seven CUDA studies, their controls and both Ascend studies.

Use Python 3.12 at the project root. No installation, GPU or network is required to reconstruct the archived numerical tables.

```sh
python3 -B -X utf8 verify.py
```

The verifier checks raw-file digests, trial coverage, geometry, archived validation records and derived tables. It cannot revalidate GPU outputs without rerunning the benchmarks. Round 1's HTML is reconstructed. The existing static PNGs are checked by digest. No clocks are locked.

## Rebuild the figures

The [batching chart](scripts/compare_figure.py) reads the [paired wall-time comparisons](ascend/results/batching.csv). Run `python3 -B ascend/check.py --write` to rebuild the Ascend tables from the recorded runs.

The [figure generator](scripts/refill_figure.py) uses the packed, 32-miss attention window in [trace T](round7/results/timeline.csv). It reads median kernel durations and overlap fractions from the table. Trace U is an independent repeat. Both traces are reconstructed from CUPTI intervals during verification. The chart compares the main per-layer gather with a leader-only control and a 16-block bundle. Bundling and block count change together in this comparison.

```sh
python3 -B scripts/compare_figure.py --check
python3 -B scripts/refill_figure.py --check
```

Omit `--check` to regenerate the English and Chinese SVGs for wide and narrow screens.

## Maintain the archive

[CPU-only CI](.github/workflows/verify.yml) checks that every tracked file except `SHA256SUMS` appears in the manifest, runs the verifier, rebuilds the [host controls](ascend/host_check.py) with g++ and checks for changes to tracked content. It does not build device code or fetch vLLM sources. The maintainer command below uses Git to enumerate files and reads their bytes from the working tree. Stage intentional changes, including any new paths, before running it.

```bash
python3 -B -X utf8 scripts/manifest.py --write
git diff -- SHA256SUMS
python3 -B -X utf8 verify.py
```

Review each changed digest before staging the manifest. Preserve the original runs and use a new output directory for new measurements.

## Fixed layout (Round 3)

The measured configuration was an RTX 5070 Ti, Windows host with WSL2, driver 621.01, NVCC 13.0.88 targeting sm_120, Python 3.12.3, PyTorch 2.14.0+cu130, NumPy 2.3.5 and FlashInfer 0.7.2. Use an existing compatible environment with a C++17 compiler, ninja, the CUDA toolkit and FlashInfer FA2 support. JIT preparation is outside timed intervals. The scripts do not install dependencies. GPU 0 must be available, with working `nvidia-smi` telemetry and permission for pinned host allocations. Use a fresh relative output directory on each rerun. This is a fixed-seed numerical regression test. A different toolchain can change FP32 fingerprints. Report the discrepancy before comparing latency.

For Linux or WSL with complete `nvidia-smi` support, use a shell in which `python3` has the listed packages and `nvcc` and `ninja` are on PATH. Optionally export `NVCC`, `NINJA_DIR` and `KV_PY`. Build once per machine.

```bash
set -eu
export ARCH=sm_120
bash round3/build.sh
bash round3/build-bridge.sh
bash round3/build-split.sh
RUN="replays/r3-$(date -u +%Y%m%dT%H%M%SZ)"
python3 -B round3/launch.py smoke --root "$RUN"
python3 -B round3/launch.py a --root "$RUN"
python3 -B round3/transfer.py seal --root "$RUN"
python3 -B round3/launch.py b --root "$RUN"
python3 -B round3/bridge.py "$RUN"
python3 -B round3/run_split.py "$RUN"
python3 -B round3/analyze.py --root "$RUN" --out "$RUN/results"
python3 -B round3/transfer.py score --root "$RUN" --out "$RUN/results"
python3 -B round3/split.py --root "$RUN" --out "$RUN/results"
```

For Windows host monitoring with WSL execution, run the three build commands inside WSL first. Then in Windows PowerShell set `$env:KV_WSL` to the distribution name, `$env:NVCC` and `$env:KV_PY` to absolute Linux executable paths and `$env:NINJA_DIR` to the Linux directory containing ninja. Run the Python commands above with a Windows Python 3.12 interpreter, using `$RUN = "replays/r3-$(Get-Date -Format yyyyMMdd-HHmmss)"`. The launcher runs the benchmark in WSL and queries the GPU from Windows. This is the path used for the archived runs. The timing grid excludes smoke. Smoke covers an additional Q=13. Each run also uses Q=128 as a numerical control.

## Write and eviction (Round 4)

Use the same environment and device as Round 3. The batch test and dynamic request test require the CUDA 13 signature of `cudaMemcpyBatchAsync`, a driver with batch support, and pinned buffers. The primary C++ run and the dynamic test need no Python packages. The challenge reuses the FA2 installation. The dynamic build extracts the writer from the recorded source using sed. Run from the repository root.

```bash
set -eu
export ARCH=sm_120
bash round4/build.sh
bash round4/challenge/build.sh
bash round4/dynamic/build.sh
RUN="replays/r4-$(date -u +%Y%m%dT%H%M%SZ)"
for part in round4 round4/challenge round4/dynamic; do
    for tag in smoke a b; do
        python3 -B "$part/run.py" "$tag" --root "$RUN/$part"
    done
done
python3 -B round4/analyze.py --root "$RUN/round4" --out "$RUN/round4/results"
python3 -B round4/challenge/audit.py --root "$RUN/round4/challenge" --out "$RUN/round4/challenge/results"
python3 -B round4/dynamic/verify.py --root "$RUN/round4/dynamic" --out "$RUN/round4/dynamic/results"
```

The measured Windows and WSL setup uses the same environment variables described above. Compile in WSL, then run the launchers and analysis in Windows PowerShell. In place of the Bash loop use the following commands.

```powershell
$RUN = "replays/r4-$(Get-Date -Format yyyyMMdd-HHmmss)"
foreach ($part in @("round4", "round4/challenge", "round4/dynamic")) {
    foreach ($tag in @("smoke", "a", "b")) {
        python -B "$part/run.py" $tag --root "$RUN/$part"
        if ($LASTEXITCODE -ne 0) { throw "Run failed" }
    }
}
python -B round4/analyze.py --root "$RUN/round4" --out "$RUN/round4/results"
python -B round4/challenge/audit.py --root "$RUN/round4/challenge" --out "$RUN/round4/challenge/results"
python -B round4/dynamic/verify.py --root "$RUN/round4/dynamic" --out "$RUN/round4/dynamic/results"
```

## Earlier experiments

These are separate campaigns. Their grouped layouts change more than release timing. Rerun only if needed. Use Linux bash from the repository root and an existing CUDA toolchain. NumPy is needed for the FP64 references. The commands below reuse the archived geometry specification, never replace archived results and do not create publication assets.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 ARCH=sm_120
RUN="replays/r1-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p replays
mkdir "$RUN"
bash build.sh
python3 scripts/check_reference.py "$RUN/reference.json"
python3 scripts/run.py calibration --root "$RUN"
python3 scripts/forecast.py "$RUN"
for stage in session-a session-b barrier; do
    python3 scripts/run.py "$stage" --root "$RUN"
done
python3 scripts/analyze.py "$RUN" "$RUN/results"
bash build-extra.sh
python3 scripts/followup.py "$RUN"
python3 scripts/extra_tables.py "$RUN" "$RUN/results"
python3 scripts/facts.py "$RUN" "$RUN/results"
python3 scripts/dashboard.py "$RUN/results"
```

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 ARCH=sm_120
RUN="replays/r2-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p replays
mkdir "$RUN" "$RUN/ref"
cp round2/confirm-plan.json "$RUN/"
bash round2/build.sh probe sweep
.build/r2-probe "$RUN/ref"
python3 round2/reference.py "$RUN/ref" "$RUN/reference.json"
python3 round2/launch.py a "$RUN"
python3 round2/transfer.py freeze --root "$RUN"
python3 round2/launch.py b "$RUN"
python3 round2/launch.py confirm "$RUN"
python3 round2/analyze.py --root "$RUN" --out "$RUN/results"
python3 round2/transfer.py score --root "$RUN" --out "$RUN/results"
```

The earlier confirmation reuses the archived subset selected from Round 2. Reruns do not turn it into a new blind sample. The archived Round 3 transfer rule was chosen after inspecting process A and sealed while B was still running. The rerun instructions seal it before starting B.
