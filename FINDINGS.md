# MoonSkiff · KV cache experiments

[Overview](README.md) · [中文](README.zh-CN.md) · [Study index](#inspect-or-reproduce) · [Reproduction](REPRODUCE.md)

## Batching on CUDA and Ascend

The [Ascend studies](ascend/README.md) pair a transfer-only control with an Ascend C reproduction of the CUDA Round 4 dynamic experiment. At 16 runs per layer, batching both directions saved 17.54% on an RTX 5070 Ti and had an inconclusive 0.08% difference on an Ascend 910B2. Host submission time dropped in both implementations. [Paired observations](ascend/results/sweeps.csv) · [Decision rule](ascend/README.md#how-to-read-a-win)

The seven CUDA studies below were measured on one RTX 5070 Ti. Rounds 1–4 follow a dense prefix from host memory to attention. Rounds 5–7 examine sparse decode with the vLLM HiSparse gather.

## Overlap, interference and request mix

Round 7 keeps the miss plan on the GPU. One leader and three follower layers share the indices. The consumer runs indexed BF16 attention and cuBLAS projection with explicit per-layer dependencies. We time the joined work and independently trace GPU kernel intervals.

<picture>
  <source media="(max-width: 640px)" srcset="docs/refill-en-compact.svg">
  <img src="docs/refill-en-wide.svg" alt="In CUPTI trace T, median attention time rose from 137.9 to 171.2 microseconds with per-layer refill, despite 99.3% copy overlap.">
</picture>

In the attention-only window the leader runs attention while three follower layers refill. In trace T the per-layer kernel overlapped attention for 99.3% of its combined active time. Median attention time rose from 137.944 to 171.178 µs. In trace U it rose from 138.105 to 171.564 µs at 99.2% overlap. Intervals between kernels are excluded from the denominator. These traces do not identify the constrained resource.

The [skew control](round7/skew/PROTOCOL.md) times all four layers. With 64 misses per request, bundling the followers into a 16-block grid saved 7.1–7.2% against the baseline. Reducing the grid to 16 blocks **without** bundling already saved 5.3–5.4%. The additional saving from bundling was about 2%, below the 5% decision threshold. See [paired comparisons](round7/skew/results/pairs.csv) before attributing the full improvement to fusion.

With 32 misses per request and shuffled source rows, a held-out comparison found a real pairwise reversal. Bundling the three followers won 22 of 24 seeds without background compute. With GEMM, the tiled strategy won 23 of 24. Across all seven strategies, no cell showed a clear overall winner changing from idle to loaded under the predeclared rule. The primary second process saw a substantial change in desktop load, so the primary, repetition and holdout are reported separately. This is a controlled four-layer replay, not model serving.

The reversal asks a narrower question than beating the baseline. In the [C/D repeat](round7/repeat/results/timing.csv), with GEMM, permuted sources and packed destinations, the tiled method took 123.70 µs versus 137.50 µs for the 64-block bundle. The mainline gather took 117.59 µs. Its difference from the tiled method did not clear the [paired rule](round7/repeat/results/pairs.csv). The [tiled kernel](round7/refill.cuh) also has a scatter fallback. The timing comparison alone cannot establish a benefit from contiguous copies.

[Measurement protocol](round7/PROTOCOL.md) · [Holdout](round7/holdout/results/check.csv) · [CUPTI analysis](round7/results/timeline.csv) · [Upstream assessment](round7/UPSTREAM.md)

## From logical Top-K to ready KV

Round 6 replays 32 stateful steps through the vLLM CUDA residency resolver. For a 1.125 MiB refill at 98.4375% hot hits, a device gather beat even the faster of two CPU-planned batches in 17 of 18 conditions under the paired decision rule. One was inconclusive. The packed CUDA Graph case took 65.12 µs on main, 107.49 µs with bounded index readback and 161.55 µs with full readback. All three measure synchronized step wall time.

On a one-sided shuffle, the median CPU time building the bounded batch list stayed near 2 µs. Time inside the CUDA batch API rose from 9.84 to 233–234 µs. A separate chain test removed the host wait at each step boundary. The host alternatives still did not win. This is synthetic single-layer decode, without the model or attention kernel.

[Protocol](round6/PROTOCOL.md) · [Step timings](round6/results/timing.csv) · [Host phases](round6/results/stages.csv) · [Chained replay](round6/chain/results/timing.csv)

## Same bytes, same hit rate, different address order

Round 5 changes the host row map and the device slot map independently. Every call refills 1,024 rows of 1,152 bytes at a fixed 98.4375% implied hit rate. Across two full grids and a narrower control, no change of just one map produced a clear winner switch between the vLLM main kernel and the proposed load-before-store kernel in [#77386](https://github.com/vllm-project/vllm/pull/77386).

One-sided shuffles did give the main kernel a consistent lead over preplanned batched copies. In the targeted CUDA Graph control, shuffling only destination slots moved batch time from 21.94 to 91.40 µs. Holding the list at 1,024 entries produced 94.16 and 94.05 µs. The packed batch beat main on the event clock in this control, but that lead did not meet the decision rule on the host clock or either full grid. A host-prepared batch cannot be substituted directly for a device-generated plan.

[Source pins and protocol](round5/PROTOCOL.md) · [Primary data](round5/raw/) · [Fixed-count control](round5/control/results/) · [Independent repeat](round5/repeat/results/)

## Write, evict, reload, attend

With 16 disjoint host runs per layer, interleaving pairs of layers when writing the cache reduced full cycle latency by 9.69% in Eager and 7.26% in Graph with the custom V4 consumer. That experiment issued one CUDA copy per run. At the original 8-run focus point, neither reduction cleared the decision rule.

We challenged the high-fragmentation result with new page orders, FlashInfer FA2, and CUDA 13 batched copies. At 16 runs, **retaining layer-major storage and just batching the copies saved 16.70–19.21%** across the two consumers and two execution modes. With both layouts using batches, the paired layout had zero clear wins across 16 combinations. The study does not establish equivalence between layouts.

In a separate V4 Eager test with changing addresses, building the actual copy list on the clock, batching both directions reduced full-cycle latency from **3.324 ms to 2.741 ms** at 16 runs. At 1 and 2 runs the evidence was inconclusive. The page assignment itself was supplied. These are synthetic prefix operations on one device. No model-level speedup is claimed.

[Lifecycle protocol](round4/PROTOCOL.md) · [Batch comparison](round4/challenge/results/comparisons.csv) · [Changing addresses](round4/dynamic/results/comparisons.csv)

## What changed when we controlled the layout?

With a fixed physical layout and the same copy calls, vary only which producer event an attention layer waits for. Compare release every 1, 2, 4 or 8 layers over two execution modes, eight fragmentation levels and twelve query counts. Each of the following comparisons covers 192 settings.

| Consumer change | Nominal best gate changed | Both winners met the stability rule |
|---|---:|---:|
| Custom V0 → V4, FP32 output | 24 | 0 |
| Custom V4-BF → FlashInfer FA2, BF16 output | 24 | 0 |

- **Starting early matters.** Layer-by-layer release beat waiting for all eight layers in 763 of 768 two-way comparisons. None of the delayed options reliably beat layer-by-layer release. The four-way test returned a clear winner in 172 settings, all layer-by-layer. The other settings were inconclusive.
- **Kernel speedup is a poor proxy for joint latency here.** With CUDA Graphs, FlashInfer delivered a geometric mean 1.262× compute-only speedup over V4-BF (CUDA events, 12 shapes). With H2D included at layer-by-layer release the ratio was 1.007× (synchronized wall time, 96 shapes). Just one of those joint comparisons met the rule.
- **Changing the number of copy calls can still help.** At a previously observed crossover, a post hoc test kept the two-layer layout and gate fixed. Combining adjacent copies from 64 × 1 MiB to 32 × 2 MiB cut V4 joint latency by 2.97% in Eager and 7.49% in Graph. V0 did not clear the same test. This is a result for one shape.

For the fixed-layout study, a clear win requires a pooled slower/faster ratio ≥ 1.03, consistent direction across both processes and at least 10 wins in 12 paired sweeps. Each sweep uses the median of seven measured trials after two warmups. A clear four-way winner must beat each alternative. These are repeatability checks. The grid shares hardware, sessions and page geometries.

## Inspect or reproduce

```sh
python3 -B -X utf8 verify.py
```

Python 3.12 standard library only for offline verification. GPU builds for rounds 5–7 use pinned vLLM sources. [GPU commands and environment](REPRODUCE.md) · [Rounds 1–4 export provenance](EXPORT.json)

| Study | Question | Inputs and results |
|---|---|---|
| Ascend · copy | Does batching pinned transfers reduce completion time? | [Driver](ascend/copy/probe.cpp) · [Copy summary](ascend/copy/raw/summary.csv) |
| Ascend · attention | Does the CUDA Round 4 result transfer to the 910B2 replay? | [Kernels](ascend/attention/native.asc) · [Study](ascend/README.md) · [中文](ascend/README.zh-CN.md) · [Timings](ascend/results/comparisons.csv) |
| 1 | How do prepacking and readiness together affect performance? | [Protocol](protocol/ROUND1.md) · [Summary](SUMMARY.md) · [中文](ROUND1.zh-CN.md) · [Raw](runs/) |
| 2 | Does improving the CUDA consumer change the preferred packing? | [Five kernels](round2/README.md) · [Protocol](round2/PROTOCOL.md) · [Results](round2/results/) |
| 3 | Which effects survive constant layout, byte count and copy sequence? | [Protocol](round3/PROTOCOL.md) · [Paged FA2](round3/bench.py) · [Gates](round3/results/gates.csv) · [Kernel timings](round3/results/compute.csv) · [Raw](round3/raw/) |
| 3, controls | How much do the old submission order, packing and request sizes matter? | [Native schedule](round3/BRIDGE.md) · [Equal halves](round3/SPLIT.md) · [Paired contrasts](round3/results/split.csv) · [Selection replay](round3/results/transfer.csv) |
| 4 | Does the gain survive writer cost and a stronger transfer API? | [CUDA writer](round4/cycle.cu) · [Six paths](round4/challenge/PROTOCOL.md) · [Dynamic replay](round4/dynamic/PROTOCOL.md) · [Results](round4/results/) |
| 5 | Does compact refill depend on source or destination locality? | [Runner](round5/locality.cu) · [Controls](round5/control/PROTOCOL.md) · [Outcomes](round5/README.md) · [Recompute](round5/analyze.py) |
| 6 | Does the static result survive resolution, readback and dynamic submission? | [Runner](round6/dynamic.cu) · [Findings](round6/README.md) · [Controls](round6/chain/PROTOCOL.md) · [Reproduction](round6/REPRODUCE.md) |
| 7 | Which refill strategy wins with concurrent compute? | [Runner](round7/overlap.cu) · [Attention and GEMM](round7/compute.cuh) · [Miss rates](round7/density/PROTOCOL.md) · [Request order](round7/skew/PROTOCOL.md) · [Findings](round7/README.md) |

## Scope

Rounds 1–4 use eight ordered layers, 2,048 prefix tokens per layer, 16 query heads, eight KV heads and head dimension 128. Q counts query rows. All prefix pages participate. Inputs are BF16. Rounds 1–3 exclude packing. Round 4 includes layout formation and eviction, starting from device-resident projections. Graph construction, FlashInfer planning, memory allocation and page selection are outside the timer. Round 5 isolates a single sparse decode refill without the attention consumer. The synthetic inputs contain no external weights or user traces. The desktop GPU was shared and clocks were unlocked.

For BF16, an initial 0.002 absolute-only criterion failed on one FlashInfer output at Q=128. The formal runs used the same mixed bound for both BF16 consumers plus relative L2 < 0.005. [Archived errors](round3/results/summary.json) include the original failures. No full-model latency, throughput or cross-hardware speedup is claimed.
