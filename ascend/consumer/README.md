# Ascend v0.2 · GQA consumer controls

[中文实验说明](README.zh-CN.md) · [Measurement protocol](PROTOCOL.md) · [Frozen v0.1 replay](../attention/replay.cpp)

**Resident GQA ran 8.82× faster. Batching still had no clear winner.** In a new paired run on one 910B2 with CANN 9.1.0, replacing the original vector kernel with staged Cube + Vector cut the complete replay by 30.75% with one contiguous run per layer and by 10.54% with 16 runs per layer, holding individual copies fixed. All arms use the v0.1 writer and transfer loop. These times cover a synthetic eight-layer replay.

### Three clocks

Times in ms. Resident GQA includes launches and one final wait. The reload interval starts after eviction and ends at the last attention result. The full cycle also includes the page scan, writer and eviction. All columns use the new session. Transfer columns use individual copies. Each entry is the median of 12 sweep medians, seven trials each.

| Consumer | Resident GQA | Reload + GQA, R=16 | Full cycle, R=16 | Full cycle, R=1 |
| --- | ---: | ---: | ---: | ---: |
| Single-head AIV | 5.994 | 6.649 | 11.581 | 10.320 |
| Two-head AIV | 5.512 | 6.198 | 10.806 | 9.778 |
| Cube + Vector | **0.680** | **5.040** | **10.360** | **7.147** |

Both new consumers won 12/12 resident comparisons against the control. At R=16 with individual copies, Cube + Vector won 11/12 reload intervals and 10/12 full cycles. The two-head AIV full cycle won only 7/12. With both directions batched, the full-cycle Cube comparison was inconclusive. [Consumer comparisons](measured/results/consumers.csv)

### The apparent reversal

The primary test compares individual copies against batching both directions at 16 runs per layer. Positive paired differences favor batching. The median of paired differences and the difference between pooled medians can have different signs.

| Consumer | Individual → batched, ms | Median paired saving, µs | Batched wins | Decision |
| --- | ---: | ---: | ---: | --- |
| Single-head AIV | 11.581 → 10.729 | +37.33 | 7/12 | Unclear |
| Two-head AIV | 10.806 → 10.904 | −6.54 | 6/12 | Unclear |
| Cube + Vector | 10.360 → 10.980 | +13.47 | 6/12 | Unclear |

The pooled medians alone suggest a 7.35% saving with the original kernel and a 5.99% regression with Cube. Neither meets the [decision rule](PROTOCOL.md#decision-rule). Changing only reload to batch with individual eviction took Cube from 5.040 to 5.055 ms for reload + GQA, with 7/12 batched wins. Across six run counts, three consumers and five prespecified transfer contrasts, zero of 90 full-cycle comparisons and zero of 90 reload comparisons cleared the gate. This leaves equivalence unproven.

[All transfers](measured/results/transfers.csv) · [Paired sweeps](measured/results/sweeps.csv) · [Changes in winner](measured/results/changes.csv)

### Where the time went

In the separate R=16 individual-copy trace, the next layer was always ready by the time the original consumer finished its previous layer. The staged version waited at all seven inter-layer boundaries. Summing positive gaps between the end of the previous layer and the next ready event gives **3.500 ms**, excluding the first layer. The fraction of active reload time overlapping attention fell from 89.92% to 13.87%. Batching both directions still left 3.528 ms of gaps for Cube. Each arm has one profiled window. The gaps do not establish recoverable savings.

The trace reports AI_CORE → AI_VECTOR_CORE → AI_CORE for the three stages. R=16 host copy calls fell from 256 to 9 while device copy tasks stayed at 256. All 2,400 batch-associated copies in the diagnostic reported zero bytes and direction `other`. Treat these fields as missing. We checked 288 layer dependencies. [Windows](measured/results/windows.csv) · [Layers](measured/results/trace-layers.csv) · [Relative task events](measured/trace.csv)

**Exploratory analysis.** Within each sweep subtract R=1 reload + GQA from R=16, then take the median. With individual copies this adds 0.138 ms for the original, 0.168 ms for two-head AIV and 1.777 ms for Cube. Across the four transfer modes the Cube gap spans 1.679–1.777 ms, with R=16 slower in 12/12 sweeps each. The two levels use different maps. Forming contiguous runs from scattered pages would incur costs outside this comparison. [Fragmentation results](measured/results/fragmentation.csv)

Giving all 18 consumer × run-count cells equal weight and picking each cell's fastest transfer mode in hindsight saves 0.43% over the best fixed mode. Fitting on A and evaluating on B costs 0.44% against a fixed strategy fitted on A. Swapping the split saves 1.21%. These comparisons exclude selection costs. [Static vs lookup](measured/results/headroom.csv)

### Correctness and implementation

Every preflight and formal process compared 1,048,576 outputs per consumer with an independent FP64 implementation. Both AIV versions matched bitwise, with max absolute error 2.90×10⁻⁷. The Cube variant reached 2.03×10⁻⁶ max absolute error and 2.48×10⁻⁶ relative L2 error. The missing-layer control, all byte checks and repeated fingerprints passed. [Numerical checks](measured/raw/a.accuracy) · [Toolchain](measured/raw/meta.json)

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

Run `python3 -B ascend/consumer/check_record.py` from the repository root to rebuild all comparisons and diagnostic windows using Python 3.12 alone. The [input manifest](measured/inputs.json) binds the pre-run protocol and device sources. The first preflight incorrectly appended `.ref` twice. We fixed the prefix in the driver, rebuilt all kernels and reran preflight in a new directory before collecting any ranked data.

For a private diagnostic, `python3 -B ascend/consumer/trace_extract.py path/to/msprof_timeline.json new-trace.csv` exports only the relative-time fields required to replay the audit. The original timeline and profiler databases stay outside the repository.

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

For offline readback, extract the input ZIP into an empty directory, extract the successful evidence ZIP into its `run` subdirectory and run `python3 -B consumer/on_card.py audit run` there, from the directory containing `consumer`. Verify the printed archive hashes independently. Each output ZIP carries its own `SHA256SUMS`. Keep the archives separate.

The frozen device audit compares derived tables as strings. On another platform, recompute in a fresh copy of the raw files without the `results` subdirectory. Different math libraries produced a maximum difference of 2.22×10⁻¹⁶ percentage points on Windows for the descriptive `paired_ratio_change_pct` column. The repository checker permits only that column to differ by up to 10⁻¹² percentage points. Digests, raw times and decisions must match exactly.

Keep logs after failure and use a fresh directory for any retry. A local `run/STOP` file asks the driver to stop at a cell boundary. No script provisions, stops or releases a cloud instance. Manage the device budget and shut down through the provider.
