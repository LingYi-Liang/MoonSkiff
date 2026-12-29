# Ascend 910B2 · KV transfers with and without attention

[中文](README.zh-CN.md) · [Reproduce](REPRODUCE.md) · [CUDA control](../round4/dynamic/PROTOCOL.md) · [All timings](results/comparisons.csv)

The [v0.2 follow-up](consumer/README.md) repeats this workload with three kernels. Resident GQA got 8.82× faster, while the gap between scattered and contiguous reloads grew. All results below are from v0.1.

At 16 contiguous runs per layer, batching both directions cut the CUDA replay from 3.324 to 2.741 ms. On the Ascend replay the corresponding medians were 12.960 and 12.950 ms. In that second case each implementation won six paired sweeps. There is no reliable evidence of a full-cycle gain on this Ascend setup.

## What is matched?

The [CUDA experiment](../round4/dynamic/replay.cu) and [Ascend driver](attention/replay.cpp) replay the same 504 measured page maps, in the same 2,016 trial positions. One map assigns 16 pages to 16 distinct slots out of 32 on the host. Each layer uses that map in a separate region. A run is a group of adjacent logical pages that also occupy ascending consecutive slots.

- Eight layers, 16 pages per layer, 128 tokens per page and 512 KiB per page. A cycle evicts 64 MiB to pinned host memory, then brings 64 MiB back.
- BF16 inputs generated with seed 47291, FP32 accumulation and output. Each of 64 independent query rows has 16 heads sharing eight KV heads of width 128. Each head attends to all 2,048 historical tokens.
- Each trial starts with a supplied map. The timer includes finding contiguous spans, writing interleaved K/V pages, building any batch descriptors, submitting copies, waiting for eviction, reloading layer by layer and waiting for the final attention output. Allocation, page placement, compilation and validation are outside the timer.
- Each quartet uses individual calls, batched eviction only, batched reload only, and both batched, in randomized order. The batch path groups all eviction descriptors in one call and issues one reload batch per layer. The consumer waits on an event for its own layer.

The two systems have different hosts, links, runtimes and kernel implementations. CUDA uses the [V4 consumer](../round2/shared.cuh). The [Ascend C implementation](attention/native.asc) uses 48 AIV blocks, including a page writer and a vector attention kernel with max-subtracted softmax. The rental image lacked the A2 Transpose binary for the initial ACLNN attempt. That attempt stopped before timing. The successful implementation uses the installed BiSheng compiler and reads the interleaved pages directly. This experiment does not establish peak Cube performance, a chip ranking, or an LLM serving speedup.

## How to read a win

A and B are separate processes with different page sequences. Each starts with 16 warmups. In each of six sweeps, every fragmentation level gets two warmup quartets followed by seven timed quartets. Take each arm's median of seven, then the median of the resulting 12 sweep values. Savings are 100 × (1 − batched median / individual median).

We call a comparison only if both process medians agree on direction, the faster method wins at least 10 of 12 matched sweeps, and the slower/faster ratio is at least 1.03. A tie or small difference is inconclusive. R=16 was the primary replication point. See the [12 sweep pairs per condition](results/sweeps.csv) and [all fragmentation levels](results/batching.csv).

| R | RTX 5070 Ti savings | Wins | Ascend 910B2 savings | Wins |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.67% | 10/12 | 0.14% | 5/12 |
| 2 | 2.24% | 10/12 | 0.03% | 7/12 |
| 4 | **3.41%** | 12/12 | −0.30% | 4/12 |
| 8 | **7.20%** | 12/12 | 0.15% | 8/12 |
| 12 | **11.14%** | 12/12 | −0.37% | 8/12 |
| 16 | **17.54%** | 12/12 | 0.08% | 6/12 |

At R=16 on Ascend, median host time to issue the writer and eviction fell from 295.27 to 255.44 µs. Time to issue the reload, synchronization operations and attention fell from 387.16 to 350.10 µs. Both won 12/12. But the corresponding phases including completion waits went from 6.322 to 6.290 ms and from 6.637 to 6.641 ms. Each median is calculated separately. The first phase finishes before attention starts, so attention overlap alone cannot explain the lack of a clear gain.

## Correctness

Each measured map and arm is replayed outside timing with poisoned destinations. The driver checks every active host byte, all restored KV bytes and the 1,048,576 FP32 output elements against direct attention. It also checks that zeroing layer 4's KV makes that layer return zeros. These checks cover the replays, not the individual timed outputs.

For the direct baseline, [3,072 scalar FP64 comparisons](results/references.csv) sample layers 0, 3 and 7, heads 0, 1, 6 and 15, and query positions 0 and 63. Maximum absolute error was 4.18 × 10⁻⁸, with relative L2 error 1.97 × 10⁻⁷. The acceptance bounds were 2 × 10⁻⁵ and 10⁻⁴ respectively. [A checks](attention/raw/a.check) · [B checks](attention/raw/b.check) · [CPU reference](attention/raw/reference.csv)

## Separate diagnostics

The earlier [copy-only probe](copy/probe.cpp) used one stream, byte patterns and identical descriptor preparation for all four arms. It has its own [two-process summary](copy/raw/summary.csv). Do not subtract it from the attention study to estimate compute time. The CUDA comparison above always uses the full attention path.

In the separate [msprof diagnostic](results/overlap.csv), the profiled R=16 cycles had 256 host copy calls for individual submissions and nine for batches. Both had 256 device copy tasks. The fraction of active reload time overlapping attention was 87.64% and 88.50%, respectively. These are single diagnostic windows, excluded from ranking. Device task counts cannot be read as counts of physical bus transactions.

A trace caveat matters here. Across the two [sanitized extracts](traces/), all 6,304 tasks linked to batch calls carried zero reported bytes and direction `other`. Payload checks succeeded. Treat these fields as unavailable for bandwidth calculation. This observation is scoped to the recorded CANN 9.1.0 environment. [Task counts](results/trace-counts.csv) · [Export policy](REPRODUCE.md#public-data-boundary)
