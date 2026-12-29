# Round 6 · dynamic compact refill

Fixed after a functional smoke run (seed 31, excluded) and before formal data.
Test whether the favorable packed cell for a precomputed CUDA Graph batch
in Round 5 survives resolving the plan and constructing a new list on every step.

## Input and state

Replay one leader layer of single-token decode, 32 requests × 2,048
request-relative Top-K inputs. Each request has 8,192 host slots, 4,096 hot
slots and 64 rows per page. Physical block zero is reserved. Pages are backed
by pinned host memory with no optional resident device table. Inputs are
synthetic, designed to isolate the two address maps. This run does not
generate model scores or run a full attention or serving workload.

Each case starts with an empty cache. Two disjoint all-miss requests per
state fill it. Twelve all-hit steps stable-partition the initial LRU using
successive bits of the desired rank. Verify every resulting tag and LRU slot.
Each arm restores the same post-priming state once. Between steps the real
vLLM resolver updates that state. 2,016 entries per request stay hot. Every
64th logical rank selects a new historical row. Each of 32 successive steps
therefore has 1,024 actual misses across requests and 64,512 hits (98.4375%).
Each row holds 1,152 synthetic bytes, or 1,179,648 bytes of H2D payload per step.

The independent 3×3 axes are packed (32 consecutive slots per request), perm
(the same slots shuffled), and spread (one slot per page in shuffled page
order). Source uses changing query indices. Destination follows the evolving
LRU. A fixed seed keeps the other axis identical, verified by map fingerprints.
A source or destination slot refers to the position in a buffer, not an OS page frame.

## Paths

All paths run the 64-row mainline residency kernel. It resolves logical
indices, emits compact source, destination and count tensors on the GPU,
updates LRU and creates physical attention indices. No device arm reads
the plan back. See [source pins](raw/pins.json).

| Arm | Action after the resolver |
| --- | --- |
| main | vLLM compact gather |
| pr77386 | Same compact gather with the pinned PR's load-first row copy |
| wide | Round 5 four-warp-per-row experiment |
| full | Download both complete plan tensors and counts to pinned memory in one 524,416-byte slab, wait, build a run list, submit one batch |
| pack64 | GPU packs up to 64 entries per row plus counts. Download 16,512 bytes, wait, check for overflow, build and submit as above. Fall back to full on any count above 64. |
| known | Diagnostic oracle. Run the same resolver but provide a precomputed CPU list, or a graph for each step with that list baked in. No runtime plan wait or build. |

Only the first five are eligible live paths in this experiment. The two
host paths are native CUDA prototypes. They allocate the arrays once. Each
step they merge positive consecutive source and destination addresses within
the same request. The metadata transfer is **additional** to the fixed KV
payload. The 64-entry bound is an optimization with a tested fallback, not
a required miss count. The oracle is an informative counterfactual only.

## Timing

The input is ready on the GPU before the clock starts. Time each step with
a monotonic host clock, starting immediately before launch and stopping
after the consumer stream waits on the layer-ready event and synchronizes.
No amortization over repeated copies of an unchanged plan. All arms pay the
same final synchronization. Full and pack64 pay an additional intermediate
host wait. Device methods replay one graph for resolver plus gather. Live host
methods replay the resolver through the D2H copy, then build a CPU list and
submit a dynamic batch outside capture. Eager uses native calls on the same
stream. The logical Top-K producer, Python dispatch, replay data staging,
allocation, capture, validation, model execution and later layers are excluded.

Host paths record four contiguous intervals. Return includes resolution,
optional packing, D2H and synchronization. Build is CPU address and range
construction. Submit includes CPU time inside the batch API. Tail runs to
the consumer boundary. API time can overlap transfer and does not identify
a hardware queue. Their per-step sum must equal wall time within rounding.

A separate Eager pass uses CUDA events for resolver, packing interval,
D2H and batch. Even steps use full, odd steps use pack64. These probes
include stream gaps, are not subtracted from main results and are excluded
from the winner analysis. The no-pack interval gives an empty event bracket.

## Validation and decision

- Two fresh processes, A seeds 2101–2124, B seeds 2401–2424. Randomize the
  nine cases per seed and the 12 arm/mode trajectories per case. Save all
  32 steps, excluding the first four per trajectory as warmup. Never drop
  slow steps. Each process also runs a wrong-step list negative control.
- Verify the compact mappings, counts, output indices and every changed
  payload word after every step. Verify the entire hot buffer, final tags
  and LRU against a reference after each trajectory. Also check the
  sidecar at 0, 1, 31, 32, 64, 65 and 2,048, including mixed counts.
- Primary unit: median wall latency over 28 measured steps per seed.
  Report each campaign separately and pooled across the 48 seed medians.
  Also report p95 across all measured steps as a descriptive tail metric.
- Reuse Round 5's rule. A clear win needs at least 5% median paired savings
  and at least 21 strict wins in 24 seeds in **each** campaign. A reversal
  requires clear opposite winners when changing only one address axis in
  the same launch mode. Compare main with each live host path separately
  and with the faster of their two seed medians (an optimistic bound).
  Compare main vs PR separately. The all-live winner must beat each
  alternative. Keep unresolved cells. No claims of equality or generality.
