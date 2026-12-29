#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
bin="${NVCC:-$(command -v nvcc || true)}"
[[ -x "$bin" ]] || { echo 'An installed CUDA compiler is required' >&2; exit 1; }
export CUDA_HOME="$(dirname "$(dirname "$bin")")"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:${NINJA_DIR:-$CUDA_HOME/bin}:$PATH"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$HOME/.cache/kv-movement-lab}"
export MAX_JOBS=2 NVCC_THREADS=1 FLASHINFER_NVCC_THREADS=1 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
exec "${KV_PY:-python3}" -B round4/challenge/bench.py "$@"
