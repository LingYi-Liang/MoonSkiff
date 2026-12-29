# Changing request addresses, V4 Eager only

This final control was chosen after the static-geometry challenge. The
unmodified layer-major layout won with batched copies there. This benchmark
keeps that layout and the V4 writer and consumer fixed. Change the host page
map between every pair of successive trials at each R and build the actual
copy lists inside the clock. No graph replay or FlashInfer here.

One 64 MiB prefix. Each trial starts with a supplied table mapping 16 dense
device pages to 16 of 32 pinned host slots per layer. Pick R=1,2,4,8,12,16.
Draw a random composition of 16 into R positive run lengths, then shuffle
their physical order, with a gap between runs and a randomized initial
offset. Each randomized quartet shares the same input page table. The map
is available at entry, as it would be after a placement decision. Allocation
and choice of pages are excluded. Each arm separately scans for maximal
runs, derives the addresses and lengths, and submits the transfers.
Scratch storage is allocated once. Unbatched calls are issued in the
enumeration loop without a separate descriptor array.

Four paths use ordinary per-run copies or CUDA 13 stream-ordered batches,
independently for D2H and H2D. One batch covers the entire eviction and one
per layer covers a reload. Wait for D2H completion, then reload with
layer-by-layer consumption, Q=64. Include two host completion waits in the
total wall clock. Report the two phases, host issue time and total separately.
Measure 2 processes (seeds 47189 and 61253), 6 sweeps each, 2 shuffled
warmups followed by 7 shuffled trials per arm and R. No samples removed.
Use the same process agreement, 1.03 ratio and 10/12 paired sweep rule.
Compare both directions batched against ordinary copies and against each
single-direction change. R=16 is the replication point. Report all R.

After timing each R in a sweep, replay every measured map and every arm
outside the clock with poisoned destinations. Check all active host bytes,
all restored device bytes and exact agreement with the fixed baseline V4
output. This is a replay validation, not a claim about individual timed
outputs. Keep row-level addresses as logical slot IDs, never raw pointers.
No production queue, allocator cost, model weights, PCIe competition study
or NPU measurements are included.
