# Round 4 — pay for the layout

**Decision fixed before full timing.** Round 3 isolated a benefit from coalescing
copies on an *already packed* prefix. The deployment question is whether that
benefit survives actually creating the layout. Use the RTX 5070 Ti, the same
64 MiB logical prefix and exact V4 consumer. No model, network or NPU. Synthetic
K and V projections already on device enter an actual slot-mapped KV write.
Run layer outputs in order, write one whole layer per invocation. A ready cache
is then evicted from device, later loaded and consumed. No inference, cache
lookup, serving queue or reuse between jobs. Timed operations use preallocated
buffers. Device eviction is D2H followed by a host-visible completion boundary.
A fresh reload transfers all 64 MiB and performs prefix attention over eight
layers. There is no artificial sleep or flush in between. Time the full cycle
with the host clock. Synchronize at the end of eviction and each reload.

## Paths

| Path | Device write | Eviction and conversion | Host | H2D + consumption |
|---|---|---|---|---|
| layer | L=1 | 8R contiguous D2H calls | L=1 | 8R, F=1 |
| cpu | L=1 | 8R D2H, then a single-thread 128-page memcpy pass between pinned pools | L=2 | 4R, F=2 |
| pitched | L=1 | 8R 2D D2H calls into alternating page slots | L=2 | 4R, F=2 |
| gpu | L=1 | one 64 MiB device transpose then 4R D2H | L=2 | 4R, F=2 |
| native | L=2 | 4R contiguous D2H calls | L=2 | 4R, F=2 |

L=2 is [4,16,2 layers,2 K/V,128,8,128]. For native, the slot-address expression
changes in the write kernel. It still receives [layer,K/V,token,head,feature]
and writes to paged memory. There is no materialized L=1 copy. A runtime must
support this layout at the writer *and* every reader. The other P2 paths assume
only the reload consumer accepts P2. The CPU control packs once, before the
first reload and outside any CUDA graph, always within wall time. Its time is
also reported separately. No claim of an optimized host packer. The same
active page locations are used across paths. The map describes fragmented
host run order. Device pages are dense. Input generation, allocation, graph
capture, validation and the initial placement of projection inputs are excluded.
The eviction stream starts after all writer kernels on the same stream. The
original two-stream C++ consumer schedule is reused without changes. No
layerwise overlap between the writer and eviction is modeled here.

## Protocol

Primary decision at the previously determined R=8, Q=64, one reload. Check
Eager and Graph separately. Also measure R=1,4,16 at Q=64 and R=8 at Q=1,32,96.
At Q=64 add four consecutive reloads with the same prefix for R=1,8,16.
Use two independent runs (seeds 61417, 94747), 6 sweeps per run, 2 random
warmups and 7 randomized paired trials for the ten arms in each cell.
Smoke tests are excluded. Keep every trial. Use the median of sweep medians.
A clear speedup requires layer/alternative >= 1.03, same direction in both
processes and >=10 of 12 paired sweep wins. Apply the same rule in reverse.
Report host pack times, write+evict, and aggregate reload times separately.
Never add marginal medians to reconstruct joint latency. Report per-process
ratios and paired differences. Grid cells are correlated engineering tests.
N=4 is a repeated read control with the same synthetic query tensor for
all four reloads. A production hit distribution is outside this experiment.
Device slots are identity-mapped through a runtime int64 slot table. Device
writer input and eviction output remain allocated during the study. Separate
reload storage ensures the consumer uses only the bytes restored from host.

Validate each path and execution mode for each cell before timing. Poison
unwritten host destinations, verify each active byte after eviction and the
whole GPU store before eviction checks, invalidate the reload destination
before each validation restore, check all restored bytes and every V4 output against a
standalone baseline. Track FP64 spot errors for the baseline. Host buffers are
reused across trials, so the test does not model production cold-cache misses.
Sizing, host time and copy counts refer to CUDA API calls, not DMA descriptors.
Report changes to this protocol before collecting final timing.
