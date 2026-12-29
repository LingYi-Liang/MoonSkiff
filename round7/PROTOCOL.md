# Round 7 · a shared-index decoder under load

Primary decisions fixed after smoke tests 73/74 and before either measured
campaign. A smoke CUPTI trace suggested gaps between separate follower
launches during attention. The bundled alternatives were added for this
reason, before formal timing. Do not pool pilot, trace and timing data.

## Question

With all miss planning on the GPU, does adding useful concurrent work
change the faster refill policy? Compare one workload at a time at a fixed
host and device map. A flip within a pair does not establish a new overall
winner. A separate comparison checks whether overlapping is better than
serializing **the same** computation and movement.

## Shared plan

One group has one leader and three distinct followers. Single-token decode,
32 requests, Top-K 2,048 unique historical rows per request, 32 new misses,
64-token pages, 4,096 hot and 8,192 host slots per request. Reuse Round 6
priming and dynamic trajectories. Each step has 64,512 hits, 1,024 misses
and 1.125 MiB of new KV per layer. A group reads 4.5 MiB (3.375 MiB in
followers). All layers have distinct pinned-host and device allocations
with finite signed BF16 data. Packed/packed, permuted source, permuted
destination and spread/spread are separate strata.

Like vLLM, the GPU resolves logical Top-K once, fills the leader with the
mainline compact gather, then records readiness for the consumer. All arms
use the identical GPU plan, destination slots, and leader. Follow-up work
has no D2H index readback, CPU descriptor creation, host wait or CPU-side
decision based on misses. The precomputed logical Top-K is input data.
We include its per-step 256 KiB device copy into fixed graph addresses.
The CPU generates the synthetic history, launches graphs and checks results
outside the timed chain. The GPU performs the address translation, hit test,
LRU update, compaction and any extra tile planning.

## Follower strategies

* main — unmodified vLLM compact body, 32×2 CTAs, 512 threads each.
* pr77386 — upstream PR's load-first body, same launch.
* bound16 — main with an 8×2 grid and the original row grid-stride loop.
* wide — four warps per payload, 256 blocks, from Round 5.
* tiles — the GPU tests 32-row groups for joint ascending adjacency once.
  Copy straight spans with 256 threads per request, falling back to the
  PR row helper for scatter. Include all planning in timing.
* bundle, bundle16 — issue one kernel for three follower payloads with
  64 or 16 blocks, respectively. Each warp reuses its pair of physical
  indices across the three layers. Their readiness is delayed until the
  whole bundle finishes. No CPU step-specific information is used.

Copies read mapped host memory with SM instructions. They are not copy
engine submissions. A block count is not an SM reservation.

## Workloads and dependencies

* idle — resolver and four fills only. Baseline for the flip test.
* attn — compute real indexed latent attention on the ready leader.
* gemm — an independent BF16 projection after leader readiness.
* combined — leader attention output feeds its projection.
* pipeline — four sequential attention/projection pairs. Each layer waits
  for its own refill. A residual projection slice produces the next query.

The input has four query heads per request, scaled dot products over 576
BF16 features, softmax over all 2,048 slots and a 512-feature latent value
from each selected row. Our CUDA kernel uses 64-token split reductions and
FP32 accumulation. cuBLAS GEMM uses [32, 2048] × [8192, 2048]^T with
BF16 inputs and FP32 output. Inputs are synthetic and no full model is run.

Parallel work runs on a second CUDA stream. The copy stream joins it before
the next step, so a timing covers **both** branches. Serial places the same
work after all follower fills. Alone runs only the common leader plus its
work and is excluded from strategy rankings. Pipeline has no alone case.

## Decision rule

Use A=4101..4124, B=4401..4424 in separate processes on one unlocked
desktop GPU. Shuffle maps per seed and shuffle the 67 graph variants per
map. One trajectory = four warmup steps then 28 dynamic measured steps,
one completion fence per chain. Restore identical tag/LRU/payload images
per trajectory. No outlier rejection. Primary observation is joined chain
wall time / 28. CUDA events bracket the same chain as a sensitivity check.

Use the Round 6 threshold: at least 5% median paired savings and at least
21/24 strict wins **within each** campaign. Compare to idle within the same
map and strategy pair. An overall reversal needs a winner that beats all
six rivals before and after, with different winners. Report nominal ranks,
undecided cases, pairwise flips, and parallel vs serial separately. Results
are descriptive and correlated across comparisons. A claim for an upstream
optimization additionally needs a consistent benefit vs main in the linked
pipeline, and evidence on the upstream model path.

## Validation and profiling

Check all four hot buffers (except omitted followers in alone), final LRU,
tags, last-step physical attention indices and compact lists. Compare
last-step output fingerprints across schedules and arms. In a separate
check, compare every step of each parallel pipeline to serial main on one
map per process. Require a missing follower fault to be detected.
Independently check one request at steps 0 and 31 at every layer of the
serial pipeline and for independent GEMM. Compare all four attention heads
to CPU FP64 (relative L2 < 0.005 and maximum absolute error < 0.0025)
and ten columns per projection to CPU FP64 (error ≤ 0.0002 × (1+|ref|)).

Collect CUPTI concurrent kernel records using a separate executable and
seeds 4701 and 4801 on packed/packed and spread/spread. GPU marker kernels
bound each trajectory. Compute the intersection of the follower and compute
kernel interval unions, with the resolver and leader excluded. Record
follower kernel durations, inter-kernel gaps and compute durations. These
are traced diagnostics, not SM counters, memory bandwidth or primary timing.
