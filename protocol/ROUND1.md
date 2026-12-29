# Round 1 · RTX 5070 Ti · H2D + GQA

Frozen before the calibration and confirmation sweeps. Earlier bring-up at R=1,16
and Q=1,8,32,64 guided the grid. Those eight cells are all in calibration and
are excluded from predictive testing. The bring-up used identical CUDA kernels,
counted row 0 twice in the CPU sample for Q=1 and lacked the optional full
reference export. Its samples are never merged with the study.

## Unit of measurement

A single request fragment reads 8 logical history layers. Each restores 16
pages of 128 tokens, 8 KV heads, 128 BF16 features, K and V. Exactly 64 MiB
cross the link per timed load. A fixed logical page order is split into R runs
with one unused page separating physical runs in each pinned Host group.
Permute run order and the placement of the larger runs per sweep. Destination
pages are dense. No Host packing cost is timed. This is a resident, correctly
laid-out cache, not an in-request format conversion.

G in {1,2,4,8} is the layer packing width and the number of layers released
together. H2D submission count is 8R/G, independent of Q. All four layouts are
prebuilt. The main CUDA path uses a nonblocking transfer stream and a
nonblocking compute stream joined by events. Each layer executes actual
softmax(Q K^T / sqrt(128)) V over 2048 cached tokens with a deterministic,
two-kernel FP32 reduction and BF16 inputs. Q is the number of independent
query rows per layer with 16 query heads. Inputs for all layers are provided,
there is no self/suffix attention, cache update, projection, MLP, sampling,
weight loading or service queue. The compute stream enforces layer order.
The GPU buffer is reused across requests after completion.

## Study design

- R grid 1,2,3,4,6,8,12,16. Q grid 1,2,4,6,8,12,16,24,32,48,64,96.
- Separate eager and CUDA Graph replay maps. Graph construction, H2D planning,
  allocator setup, one initial validation and two warm-ups per configuration
  are outside timing. Every trial permutes 8 (execution mode, G) pairs.
- Calibration uses R=1,4,8,16 and Q=1,4,8,16,32,64,96. Four sweeps, seven
  trials each. Publish predictions before two new processes run the full grid,
  each with six sweeps and seven trials per cell. The two processes change the
  random order and Host placement. No deletion of slow samples.
- A separate control reuses each packing width unchanged and delays the
  compute stream until all 8 layers are loaded. Compare against immediate
  group release at R=1,8,16 and Q=1,8,32,64,96. 8 sweeps, seven trials.
- Primary end point is synchronized wall time from before first event enqueue
  until final event completion. Also save CUDA event duration and CPU enqueue
  time. Neither is an isolated PCIe or kernel bandwidth measurement. Per-sweep
  median, then median of sweeps. Independent copy-only and compute-only
  controls use the same operations without the second stage.
- Label a cell decisive only if both processes agree on the fastest G,
  runner-up time / best time >= 1.03 and the same G beats each other G in at
  least 10 of 12 sweep medians. Otherwise flag ambiguity. This is a stability
  convention, not a family-wise statistical significance claim. No inference
  of universal crossover thresholds.
- Validate every candidate's outputs bitwise against eager G=1 before timing.
  Check every KV byte for each geometry, mode and group width at the first
  grid Q. CPU checks on sampled coordinates plus independent NumPy FP64
  validation of the full Q=128 consumer. Stop on errors.
- Preserve raw timings, geometry, checks, exact CLI, hardware and hashes.
  Windows nvidia-smi telemetry samples the entire display GPU. No clock
  locking, closing user apps, accounts, traffic, or GPU rental.

## Prediction test

For each mode, a simple overlap predictor uses separately calibrated
copy-only and compute-only CUDA event medians per G. Interpolate in R and Q
independently, then predict max(copy, calc) + min(copy, calc)/(8/G).
Compare against all fixed choices, calibrated best fixed (equal-weight mean
relative regret), closest calibrated cell in log2 distance, bilinear timing
interpolation and a simple R/Q threshold on G=1 versus 8. The threshold
minimizes calibration mean regret including the two constant choices. Ties
use smaller G unless the threshold itself is tied, then the smaller cutoff.
Test all 68 non-calibration cells in each mode. Regret = chosen wall time /
oracle wall time - 1. Report pooled mean, median and P95 across the grid,
plus each new session, not just accuracy on the easiest cells. No fee for
selecting a prebuilt layout is charged. Policy choice is a design comparison,
not an in-service claim about free layout switching.
