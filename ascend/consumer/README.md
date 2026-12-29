# Ascend v0.2 · GQA consumer controls

[中文实验说明](README.zh-CN.md) · [Measurement protocol](PROTOCOL.md) · [Frozen v0.1 replay](../attention/replay.cpp)

**Local development. Device build, numerical checks, timings and profiling are pending.** This directory compares three ways to consume the same interleaved pages. All three execute the v0.1 writer and its original transfer loop.

| Consumer | Compute | Per-layer KV reads requested by the code |
| --- | --- | ---: |
| [single](../attention/native.asc) | AIV, one query and one head | 1 GiB |
| [pair](pair.asc) | AIV, two heads sharing K and V tiles | 512 MiB |
| [cube](cube.asc) | Cube QKᵀ, Vector softmax, Cube PV | 32 MiB |

KV read requests exclude all non-KV traffic and do not measure HBM or link traffic. Each layer has 8 MiB of unique KV. All variants transfer 64 MiB in each direction per cycle. The staged Cube version also writes and reads 16 MiB of shared scratch per layer. It may lose to AIV. All three kernel launches and both workspace passes are inside the critical path.

### Design

The [driver](driver.cpp) includes the archived replay with two symbol renames for its entry point and its attention callback. The timed `Engine::run` body, byte checks, ready events, and copy ordering remain the same. Three binaries implementing the consumer paths are linked into one process. Only the CPU dispatch choice changes between measured blocks.

- The [pair kernel](pair.asc) shares each K/V read and conversion within the adjacent GQA pair. It keeps two sets of logits and accumulators. The scratch required for reducing QK borrows one not-yet-live PV accumulator. The four tile buffers, normalizers and queues request 180 KiB of UB.
- The [staged kernel](cube.asc) forms a 32-row tile from the same 16 query positions of both heads. Each QK job handles one page. ND-to-NZ copies read either the input strides or the existing page planes. K is already in the transposed RHS orientation. V requires a fragment transpose. The Vector stage normalizes 2,048 scores per row and splits each probability into a rounded BF16 value and a BF16 residual. Each PV tile holds V in L0B for both products and accumulates all 16 pages in FP32. Two strided stores restore the original query layout.
- One 16 MiB scratch allocation is reused serially on the compute stream. Do not launch concurrent consumers on this scratch. This is a fixed-shape single-card benchmark.

### Local verification

From the root, on Linux or WSL with Python 3.12 and g++ supporting C++17, run

```sh
python3 -B ascend/consumer/host_check.py
python3 -B ascend/consumer/tests/test_controls.py
python3 -B ascend/consumer/tests/mutations.py
python3 -B ascend/consumer/host_check.py --sanitize
```

The [host subset model](tests/intrinsics.hpp) runs the actual three operator bodies without the device launch syntax. It checks addressed extents, local storage budgets, tile transformations and the specified reduction order. It compares all eight layers to an [independent FP64 implementation](validation.hpp). `--quick` tests one matched layer. The longer run includes zero values, uniform logits, and spikes at both ends and the 127/128 page boundary. Omitting the residual must violate the numerical gate. The mutation checks change temporary copies only. The parser tests use fixture data only. No local test produces NPU performance measurements.

This model cannot validate BiSheng code generation, actual asynchronous hazards, all device-side numeric modes, physical traffic, or performance. Static interface checks used the [CANN 9.1.0 matrix sample](https://gitcode.com/cann/asc-devkit/blob/e5451c7feba11f9e259f4fbc19c4bf82f8c0496c/examples/01_simd_cpp_api/00_introduction/02_matrix/matmul_basic_api/matmul_basic_api.asc) and [matrix API definitions](https://gitcode.com/cann/asc-devkit/blob/e5451c7feba11f9e259f4fbc19c4bf82f8c0496c/include/basic_api/kernel_struct_mm.h). The bundle includes no SDK files.

### Stage without a card

```sh
python3 -B ascend/consumer/on_card.py stage MoonSkiff-v02-inputs.zip
```

The script refuses to overwrite a bundle and checks the archived inputs. Keep its SHA-256 with the run. Use an empty directory to extract it. The ZIP is the device input set, not a full checkout.

### On an already provisioned 910B2

Only after obtaining a device, with a CANN development environment and `ASCEND_HOME_PATH` loaded, from the directory containing the uploaded ZIP, run

```bash
set -eu
mkdir job
python3 -m zipfile -e MoonSkiff-v02-inputs.zip job
cd job
python3 -B -u consumer/on_card.py prepare run
cat run/smoke.accuracy
```

Review the C++ and BiSheng logs, the data checks, all three output errors and the zero-KV sentinel before spending time on the full run. Run the following commands in the same job directory after all checks pass.

```sh
python3 -B -u consumer/on_card.py formal run
python3 -B -u consumer/on_card.py audit run
```

Recover `run/evidence.zip` first. Profile separately only if time allows.

```sh
python3 -B -u consumer/on_card.py profile run
```

Recover `run/diagnostic.zip`, even if its schema check fails. A failed diagnostic may contain logs only. The [trace parser](profile_trace.py) is intentionally strict about task types, names, stream boundaries and attachment to host calls. Check any new schema on the raw trace before interpreting a missing field. All profiler artifacts remain private until reviewed.

For offline readback, extract the input ZIP into an empty directory, extract the successful evidence ZIP into its `run` subdirectory and run `python3 -B consumer/on_card.py audit run` there, from the directory containing `consumer`. Verify the printed archive hashes independently. A failed run should keep logs and use a fresh directory for any retry. A local `run/STOP` file asks the driver to stop at a cell boundary. No script provisions, stops or releases a cloud instance. Manage the device budget and shut down through the provider.
