# v0.2 · Does changing the GQA consumer change the value of batching?

Status: local design for an Ascend 910B2 single-card run. No v0.2 device timings are included. Freeze the staged input ZIP hash before renting or measuring. Do not replace a failed device experiment with CPU timings.

## Primary question and controls

At R=16, compare **both directions batched vs individual calls**, first within each consumer and then across consumers. The primary endpoint is full-cycle wall time. A second comparison fixes individual eviction and batches only the reload. Always publish the six R levels, all four arms and non-decisions. Compare with a newly measured single-head control in each process. Never use a previous machine session as the denominator for v0.2 speedups.

| Consumer | Schedule | Logical KV read requests per layer |
| --- | --- | ---: |
| single | Unchanged v0.1 AIV. One query row and one query head per work item. | 1 GiB |
| pair | AIV. The two query heads for one KV head share a load and BF16 conversion. | 512 MiB |
| cube | 32-row tiles, two heads times 16 queries. Cube QKᵀ, Vector softmax, Cube PV. | 32 MiB |

Read volumes are derived from explicit KV transfer instructions. They exclude Q, scores, probabilities, outputs and all cache effects. They are not measurements of HBM traffic or speed. The cube arm also reads/writes an 8 MiB FP32 score slab and an 8 MiB two-part BF16 probability slab per layer (32 MiB of additional logical global transfers per layer). This is a staged implementation. No fusion or concurrent Cube/Vector execution is assumed. Both new consumers are experimental.

## Hold constant

- Run the unchanged [v0.1 host engine](../attention/replay.cpp), writer and single-head kernel from [native.asc](../attention/native.asc). Reuse the exact archived plans a.plan and b.plan, including every warmup, position and submission order. No new page selection, packing, graph capture or per-arm scratch allocation.
- Eight layers, 16 × 128-token pages per layer, 32 pinned host slots per layer, 512 KiB per page. 64 MiB D2H then 64 MiB H2D. Same generated BF16 inputs (MT19937 seed 47291), Q=64, Hq=16, Hkv=8, D=128, S=2048, full history, FP32 output. No mask, no model weights.
- The host clock in Engine::run covers finding maximal contiguous spans, KV writing, extraction/submission of copies, eviction completion, per-layer reload and readiness, attention and final synchronization. One eviction stream shared with reload, one consumer stream. No change to the number of host waits or to the descriptors. All variants allocate the same scratch before timing. Only the cube arm uses it. The consumer dispatch and three device launches are on the clock.
- Individual copies run in the scan. A batch covers the entire eviction or one reloaded layer. The four arms are plain, save_batch, load_batch and both. A batch changes neither the number of ready events nor the scope of a layer's fence.
- Hold the device, image, compiler flags, input hash, binary hashes, launch settings and validation policy fixed for both processes. Do not run another benchmark, profiling tool, telemetry polling loop or competing job during formal timing. Keep all samples, including stalls. A changing external load must be disclosed.

## Sequence

1. Preflight the exact device, compile locally on the NPU host and run smoke on R=1,16. Validate every consumer against the common oracle. Require all three variants. On any failure retain the logs, stop and diagnose before a new complete run.
2. Execute processes A then B, with 6 sweeps each. Each consumer gets 16 initial warmups. In each sweep and R, run a block per consumer with two warmup quartets and seven measured quartets. Preserve v0.1's timing/check separation by immediately replaying all measured maps and all arms outside that block's timing. Each fixed R uses all six consumer orders once in each process; B reverses each slot order. This is a fresh within-session comparison. The additional consumers change run cadence relative to v0.1.
3. Separately measure resident eight-layer attention with two warmups and seven trials per consumer per sweep. Each direct wall time includes launch and one final wait, with no KV writer, host copies or per-layer fences. This is not kernel-only device time.
4. Each formal process must contain 3,024 measurements and 3,024 replay checks plus 126 direct times. Two processes total 6,048 full cycles, 6,048 replay checks and 252 direct times. Check all positions against the plans. No profiler data enter any decision.
5. After formal completion only, collect one short diagnostic on R=1 and 16 with plain and both. Verify actual AIC and AIV task types, writer → eviction → layer readiness → attention order, the 288 layer boundaries and overlap time between H2D and compute. Measure from the first H2D task to the last attention store. Report the independent diagnostic as single windows, not as a replicated performance result.

## Correctness gates

Before any measured block, compare every direct output (1,048,576 FP32 values per consumer) with dense scalar FP64 attention built from independent unpaged inputs. Require finite results, max absolute error <2e-5 and relative L2 <1e-4. The AIV pair output must equal the v0.1 output bit for bit. The cube path uses rounded BF16 hi and residual terms in PV and must meet the same two FP64 bounds. Zeroing layer 4 must yield zero for that layer. Output fingerprints must repeat across smoke/A/B. For every replay, poison buffers, verify the active host payload and all device KV bytes against independent canonical data, then compare all output bytes with that consumer's direct result. A replay check covers the same configuration outside the clock, not an observation of every timed output.

## Decision rule

Reduce the seven values within each sweep to one median. Compare the resulting 12 paired values using the v0.1 rule: both process medians agree on direction, the faster arm wins at least 10/12, and the pooled slower/faster median ratio is at least 1.03. Record ties. Report savings as 100 × (1 − after median / before median), plus median paired differences.

Classify **pair reversal** only when both consumers have a clear winner for that pair and the signs differ. An inconclusive to clear transition is an emerging winner. A shift in the nominal minimum is not enough. The paired change in log time ratios is descriptive and cannot rescue an unclear comparison. If resident attention does not speed up under the same gate, do not attribute any batching change to faster compute. If it speeds up but wall time does not, report both facts. Changing the consumer also changes memory requests, synchronization and traffic, so this experiment alone cannot isolate a hardware unit or predict serving throughput.
