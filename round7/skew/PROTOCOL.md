# Skew guard for the 64-miss observation

This focused falsification test was chosen after the density sweep showed
a linked-pipeline win vs main at 64 misses per request. The smaller grid
walks request rows in strides of eight, which could be sensitive to batch
order. Check this before suggesting the cheaper launch change to upstream.

At fixed 2,048 misses across 32 requests, use three cases.

* Uniform: 64 misses per request.
* Balanced: 16 requests with 128 and 16 with zero, heavy requests first.
  The 8×2 grid sees two heavy rows for each x coordinate.
* Concentrated: reorder those same requests, mapping all heavy rows to
  x=0..3 and all zero rows to x=4..7. Keep logical request histories,
  physical KV addresses, query and activation tensors identical by request.
  Verify the canonicalized input and the last output after undoing the
  permutation. Only this pair isolates order. Uniform changes the miss mix.

Use permuted sources and an initially ordered LRU. Run 16 changing steps
so each active request can introduce up to 2,048 distinct new entries.
Drop four warmups. Keep the same per-layer payload (2.25 MiB), resolver,
seven-way study's graph DAG, event joins and compute shapes. Compare only
main, bound16, bundle, bundle16 on the five workloads, all parallel. Verify
every hot buffer and final plan, counts, tags, LRU and indices after each
trajectory. Use G seeds 10101..10124 and H seeds 10401..10424. One seed
observation is the median of three randomized passes on the same inputs.
Smoke seed 36 is excluded. Apply the same ≥5% and ≥21/24 in each group to
wall latency. Compare both limits vs main, bundle16 vs bound16 and the two
orders within each method. These groupings deliberately stress imbalance
and give no estimate of frequency in a serving workload.
