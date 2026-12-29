# Third-party notices

MoonSkiff's original source, documentation, figures and synthetic benchmark
records are available under the [Apache License, Version 2.0](LICENSE).
The license does not change the terms of external projects, tools or datasets.

## vLLM HiSparse

Copyright contributors to the vLLM project

[Apache-2.0](https://github.com/vllm-project/vllm/blob/5259aa0aff8e73ccce547c7593114587bc0e1727/LICENSE) · [License text](LICENSE)

The published tree contains the preparation scripts and hashes. The original
vLLM files and the generated CUDA headers live in the local build directory,
outside the archive. Offline verification needs neither. GPU reproduction
uses the files below, supplied locally or fetched with the explicit
`--fetch` option. Each input is checked against its recorded Git blob ID.

| Use | Upstream input | Local record |
| --- | --- | --- |
| Round 5 baseline | [HiSparse kernels at 4a2c723e](https://github.com/vllm-project/vllm/blob/4a2c723e0c5d83b5d08f5632f4e572add4d4c86a/csrc/hisparse_kernels.cu) | [Pins](round5/raw/pins.json) |
| Rounds 5–7 comparison | [HiSparse kernels at d5e599e6](https://github.com/vllm-project/vllm/blob/d5e599e64ac36cdee9b632263c2d637f12ce950d/csrc/hisparse_kernels.cu) from [PR #77386](https://github.com/vllm-project/vllm/pull/77386) | [Extraction](round5/prepare.py) |
| Round 6 baseline | [HiSparse kernels](https://github.com/vllm-project/vllm/blob/d4d63d6ed69306619adcbe93dd72eb596b4e2312/csrc/hisparse_kernels.cu) and [CUDA macros](https://github.com/vllm-project/vllm/blob/d4d63d6ed69306619adcbe93dd72eb596b4e2312/csrc/core/cuda_compat.h) at d4d63d6e | [Pins](round6/raw/pins.json) |
| Round 7 baseline | [HiSparse kernels](https://github.com/vllm-project/vllm/blob/5259aa0aff8e73ccce547c7593114587bc0e1727/csrc/hisparse_kernels.cu) and [CUDA macros](https://github.com/vllm-project/vllm/blob/5259aa0aff8e73ccce547c7593114587bc0e1727/csrc/core/cuda_compat.h) at 5259aa0a | [Pins](round7/raw/pins.json) |

[Round 5](round5/prepare.py) extracts the compact gather kernels and helpers,
then adds a standalone launcher. [Round 6](round6/prepare.py) extracts the
residency resolver and selected CUDA macros. [Round 7](round7/prepare.py)
reuses the same upstream blobs and adapts MoonSkiff's own driver for GPU
planning. The upstream [Python runtime](https://github.com/vllm-project/vllm/blob/5259aa0aff8e73ccce547c7593114587bc0e1727/vllm/v1/hisparse/runtime.py)
is a reference for the layer dependencies. MoonSkiff does not run the
vLLM serving stack. The vLLM kernel header credits SGLang's HiSparse
swap-in algorithm. No separate SGLang source is fetched.

If redistributing a build or extracted headers, retain applicable upstream
copyright, attribution and license notices and identify modified files.

## External tools and libraries

The following are separate installations. Their libraries, binary packages
and font files are not bundled with the results.

- GPU programs use the NVIDIA CUDA Toolkit, runtime, cuBLAS, CUPTI and driver
  utilities under [NVIDIA's terms](https://docs.nvidia.com/cuda/eula/index.html).
- Ascend programs use Huawei CANN, the BiSheng compiler, Ascend C,
  AscendCL and msprof. These are external tools subject to their own terms.
  The [published extracts](ascend/traces/) contain measurements of the
  synthetic workload. No vendor headers, runtime libraries or profiler
  binaries are distributed. See the [CANN Runtime project](https://gitcode.com/cann/runtime)
  and [MindStudio Profiler](https://gitcode.com/Ascend/msprof).
- Some reference checks and attention comparisons use
  [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE),
  [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) and
  [FlashInfer](https://github.com/flashinfer-ai/flashinfer/blob/main/LICENSE).
- Rendering the original Round 1 PNGs uses
  [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE).
  The verifier checks the archived PNGs by digest and rebuilds the README
  figures with the Python standard library.

[Reproduction instructions](REPRODUCE.md) list the measured toolchain.
All workloads use synthetic inputs. The [upstream search snapshot](round7/review/search.json)
records public pull request metadata for context, separate from the measurements.
