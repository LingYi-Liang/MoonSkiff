# When does earlier KV availability beat a faster bulk transfer?

[Interactive results](results/index.html) · [Phase map](results/phase.png) · [Detailed report in Chinese](README.md) · [Protocol](protocol/ROUND1.md) · [Reproduction](REPRODUCE.md)

This is one measurement on an RTX 5070 Ti under WSL2. Each sample reloads 64 MiB of host-prepacked BF16 K and V for eight logical layers. Each layer runs two actual CUDA kernels for grouped-query attention over 2,048 history tokens. The work uses synthetic inputs, fixed layer order and independently supplied queries. It excludes host packing, graph construction, projections, MLPs and model serving. The primary metric is synchronized wall time, including submission. Q means independent query rows per layer. R means host runs per group. G means layers packed and released together.

### Result

At R=16 and Q=32 in eager execution, an eight-layer bulk copy took **1.287 ms**, vs **1.449 ms** for layer-wise transfers. When consuming the same prefix, the ordering reversed. The bulk pipeline took **2.715 ms**, vs **1.906 ms** for layer-wise readiness. Both pairwise comparisons agreed in 12/12 sweep medians. G=1 and G=2 split their wins 6–6 in this cell. In a separate control, keeping layer-major packing and all 128 calls unchanged, allowing early consumption cut wall time from **2.842 to 1.911 ms**.

Only 104 of 192 combinations met the predeclared margin and repeatability checks. Layer-wise won 100 of those, two-layer packing won four. At Q=32, early release had the largest relative gain of the five Q values measured in all six fixed-layout control series. The global maximum is unknown.

### Predictive result

In each mode the predictions covered 68 held-out shapes. For each cell, regret is measured time of the selected group divided by the measured minimum, minus one. Eager mean regret was 1.071% for always choosing one layer, 0.375% for an independently calibrated pipeline model, and 0.088% for a bilinear table. Graph replay mean regret was 0.483%, 0.445% and 0.127%, respectively. These are within-grid results. The table used more joint calibration shapes and the winner of the forecast comparison cannot be extrapolated to a new backend.

### Check the evidence offline

Run `python -B scripts/verify.py` with Python 3.12. It checks the frozen input records and regenerates the summary tables and dashboard, without NVIDIA drivers, a package installer or GPU jobs. The separate [follow-up](protocol/FOLLOWUP.md) is excluded from the original map. No Ascend measurements have been made.
