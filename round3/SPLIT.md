# Post hoc control at R=8, Q=64

Selected after reading the primary experiment and the old-schedule bridge.
Do not pool these samples with either. This is the only Round 2 V0 to V4
crossing that survived independent confirmation. The bridge held release
at two layers when switching from 64 to 32 copies but also changed layout.
Adapt Round 1's pair_split control to this point for both kernels.

Use two new processes, geometry seeds 73693 and 29287, six sweeps each.
Randomize twenty arms in each of two warmups and seven measured trials.
Test Eager and Graph separately in the original C++ schedule. Each runs
V0 and V4 on the following 64 MiB joint paths, plus two copy-only controls
for the last two paths.

| Arm | Physical layers per group | Ready every | H2D calls | Each |
|---|---:|---:|---:|---:|
| layer | 1 | 1 | 64 | 1 MiB |
| delay | 1 | 2 | 64 | 1 MiB |
| split | 2 | 2 | 64 | 1 MiB |
| pair | 2 | 2 | 32 | 2 MiB |

Use medians of each sweep's trial medians. For each pair, a clear benefit
requires a ratio of at least 1.03, both process medians in agreement, and
at least 10 wins over 12 paired sweeps. Record all comparisons below
regardless of outcome. Also record per-process ratios and host submission
time. Validate all bytes for each arm in every sweep, plus all joint
outputs against the corresponding consumer across paths and execution modes.

1. delay minus layer includes the native event and submission schedule.
2. split minus delay holds release, byte count, request count and size
   fixed. It changes the layout, buffers and access order.
3. pair minus split holds addresses, layout, release and order fixed.
   The two adjacent halves of each transfer become one API call. Check
   both the joint and isolated H2D paths.
4. pair minus layer is the total effect. pair minus delay is the combined
   packing contrast from the bridge.

No assumption about the physical transaction count of a CUDA graph.
Differences between medians are an accounting identity along this path,
not independent additive effects applicable to other sizes or layouts.
