# Controlled miss-density challenge

The primary study uses 32 misses per request. A/B suggested that bundling
at 16 blocks helped the short attention window but did not reliably win
in the complete pipeline. Before observing C/D or the following measurements,
check whether workload-specific reversals depend on the refill/compute
ratio. These are separate exploratory results. Do not replace A/B.

Repeat the same 4×67 design with 8, 16 and 64 misses. All arms in a contest
still use the same 32 requests, 2,048 Top-K indices per request, 64-row
pages, 4,096 hot slots and 8,192 history. Insert a new miss every K/M
positions. Use even stripes of K/M slots for spread and shuffle their order.
At M=64 this uses two rows per page. At M=8 or 16 the stripes span more
than one page. Require 32*M < hot_size - (K-M) to retain non-repeating
destinations across the entire timed chain. The resolver, CUDA graphs,
compute, checks and decision thresholds remain unchanged. Specialization
only changes the synthetic trajectory, its CPU oracle and validation
dimensions. Require all payloads and outputs to pass the same checks.

Use independent series per M, E seeds 6101..6124, F seeds 6401..6424,
adding 1000 for M=16 and 2000 for M=64. Do not treat a faster arm at a
different miss rate as a flip. Compare idle to a loaded condition within
one rate, map and mode. As before require at least 21/24 paired wins
and ≥5% median savings in both series. Report all tested rates. Pair
switches are exploratory given multiple comparisons. Do not promote
a runtime change based on a single pair or a single-layer window.
