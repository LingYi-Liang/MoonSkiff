# MoonSkiff · 月舟

[简体中文](README.zh-CN.md) · [Studies](FINDINGS.md) · [Reproduce](REPRODUCE.md) · [Apache 2.0](LICENSE)

**What does KV cache refill cost when it overlaps attention?** MoonSkiff is a CUDA benchmark that replays host-to-GPU transfers alongside attention and GEMM. It times both streams to completion and traces the kernels in separate runs.

<picture>
  <source media="(max-width: 640px)" srcset="docs/refill-en-compact.svg">
  <img src="docs/refill-en-wide.svg" alt="RTX 5070 Ti, CUPTI trace T. Attention took 137.9 µs with no follower copies, 171.2 µs with per-layer copies at 99.3% overlap, and 139.0 µs with bundled copies at 99.8% overlap.">
</picture>

The first layer ran attention while the next three refilled their caches. With one copy kernel per layer, **99.3% of active copy time** coincided with attention. Attention itself took **24% longer** than it did without those copies. A second trace measured 138.1 → 171.6 µs at 99.2% overlap.

[Trace data](round7/results/timeline.csv) · [Interval calculation](round7/timeline.py) · [CUDA kernels](round7/refill.cuh) · [Measurement protocol](round7/PROTOCOL.md)

## Same bytes, different payoff

In a separate test, we timed a **four-layer replay** including attention and projection. Each layer refilled 2,048 rows (2.25 MiB) across 32 requests. We varied how those misses were distributed and compared one 64-block launch per follower with a single 16-block launch for all three followers.

| Requests × misses | Baseline | Bundled | Paired savings |
| --- | ---: | ---: | ---: |
| 32 × 64 | 869.9 µs | 807.1 µs | **7.1–7.2%** |
| 16 × 128 and 16 × 0 | 822.8 µs | 808.7 µs | 1.6–1.8% |
| Same requests, reordered | 820.8 µs | 807.2 µs | 1.5–1.7% |

**The baseline moved most.** The bundled kernel stayed near 808 µs per step. Its advantage over the [pinned vLLM gather](round7/raw/pins.json) cleared the decision threshold only for uniform misses. Reducing the grid from 64 to 16 blocks without bundling already saved 5.3–5.4% there.

Each time is the median across 48 seeds. Each seed uses the middle of three runs, timed over 12 steps and reported per step. Savings are paired by seed. The range spans two 24-seed batches, each requiring ≥5% median savings and ≥21 wins. Only the last two rows isolate request order.

[Raw samples](round7/skew/raw/) · [Timings](round7/skew/results/timing.csv) · [Paired comparisons](round7/skew/results/pairs.csv) · [Request construction](round7/skew/PROTOCOL.md)

## Rebuild the evidence without a GPU

From the repository root with Python 3.12, run

```sh
python3 -B -X utf8 verify.py
```

The verifier checks file hashes, recomputes the tables for all seven studies and rebuilds the charts from recorded data. It uses the standard library, with no downloads. [Rerunning device kernels](REPRODUCE.md) is a separate step.

## Which comparison do you need?

| Engineering question | Reproducible control |
| --- | --- |
| Should I change the KV layout? | [Rounds 1–2](FINDINGS.md#inspect-or-reproduce) vary packing and the GQA kernel. [Round 3](round3/PROTOCOL.md) fixes physical layout and changes only when attention can start. |
| Can batching replace a layout change? | [Round 4](round4/challenge/PROTOCOL.md) counts writing, eviction, reload and attention with two consumers, including FlashInfer FA2. |
| Can the CPU prepare the copies cheaply enough? | Compare a [prebuilt list](round5/PROTOCOL.md) with [dynamic resolution, readback and submission](round6/PROTOCOL.md). The device gather won 17 of 18 dynamic cases. |
| Should the runtime switch strategies under load? | [Round 7](round7/holdout/PROTOCOL.md) confirmed a reversal between two methods with GEMM. No stable change of the overall winner among seven methods was established. |

**Scope** · One RTX 5070 Ti, synthetic requests, unlocked clocks. These are controlled replays with CUDA kernels. No full-model serving latency, throughput, Ascend results or cross-device speedups have been measured.

[v0.1 research preview](FINDINGS.md) · [Reproduction and environment](REPRODUCE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
