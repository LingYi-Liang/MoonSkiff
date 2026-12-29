# Portability check (supplemental, before reading the joint results)

Fixed after the pilots and after starting process A. No model fit on the
new joint sweeps has been inspected. Does a kernel update make Round 1's
lookup useless? Reuse the exact lookup choices in runs/predictions.csv.
Evaluate on the same 68 hold-out shapes per mode in process B only.
Contrast three alternatives: always G=1, refresh X,Y in the overlap
equation using only the four copy-only and seven compute-only calibration
conditions in process A, and rebuild a 4x7 table using process A joint
wall times. Also evaluate the frozen Round 1 formula and a new V0 table
from process A on each version. Use the Round 1 interpolation, timings and
regret definition. Report the complete series including reversals and
losses. These are same-device comparisons, not proof for unseen hardware.
No changes to the formula or grid after inspecting results.

The fresh-seed confirmation is conditional on a strict or pairwise flip.
Its input grid is fixed to R=8,12,16, Q=8,12,24,32,48,64,96. Compute
the same medians on an independent 8 sweeps x 7 trials. Recheck only the
previously reported switches, retaining all misses. Require the same two
preferred groups, margin >=3% and at least 7 of 8 sweep medians beating
each rival in both versions. The third process checks joint time only.
Secondary pairwise confirmations use the same rule on that pair only.
