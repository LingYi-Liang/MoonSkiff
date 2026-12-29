# Round 2 — change the consumer, keep the transfer

Frozen before the full sweeps. Q=1,8,13,32,96,128 were used in kernel bring-up.
This is an optimization and repeatability study, not a forecast test.
V0 is the frozen Round 1 CUDA consumer. V1 shares K and V across its two
query heads. V2 shares them across two query rows as well (V1 for Q=1).
V3 uses 16x8x16 BF16 MMA, two-component BF16 probability approximation, FP32
accumulators and an eight-row, two-head query tile. V4 also stages each
head/page in shared memory for reuse across warps, with ldmatrix. Record
regressions at small Q; no after-the-fact substitution in the main maps.

Use the two original geometry seeds 40903 and 83077; the sorted page plans
must match Round 1. All 5 consumers run in the same process per session.
No changes to data, canonical packing, transfer calls, event gates, memory
copy streams, query workload or FP32 output format. Use separate seeds for
the enlarged randomized ordering. Each process uses 6 sweeps × 7 paired
trials plus two warmups per cell. Shuffle all 40 joint arms within each
trial. Shuffle the 10 compute-only arms within a preloaded packing. Collect
one set of transfer-only timings shared by all consumers. Reject NaNs, a
layout-dependent result in the same variant, or max absolute difference vs
V0 of 1e-5 or larger. Check all 64 MiB of transfer at Q=1; separately
compare all versions at Q=128 against an independent FP64 reference,
absolute tolerance 2e-5. Use the original fixed input seed.

Grid, synchronized wall-clock primary timing, per-sweep medians, aggregation,
and clear winner rule from protocol/ROUND1.md apply unchanged to each map:
both processes and pooled results agree, second/best >= 1.03, best beats
every rival in at least 10/12 sweep medians. Isolated kernel pair speedups
are reported separately using CUDA event time at fixed G1, with wall-clock
as a cross-check. A packing includes real contiguous grouping as well as
readiness width. No conclusion about a full service, other kernel family or
other hardware.

Strict strategy reversal = different clear four-way winners, same mode, R,
Q, in both maps. Compare V0 to each later version and successive pairs.
For speed-driven counts also require the later variant to be faster at
isolated G1 (both process medians, pooled ratio >= 1.03 and >=10 paired wins).
Report nominal flips separately. Also inspect pairwise strategy reversals
using the same 3% / both sessions / 10-of-12 criterion on each pair. A
pair reversal cannot establish a four-way winner. If there are strict V0-to-V4
or clear pairwise flips, check a small preselected subset with a new seed
and report confirmation separately; do not edit the maps. No claims of
family-wise significance. All samples retained.
