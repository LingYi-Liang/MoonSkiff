# Round 5 · independent source and destination locality

Protocol locked after a one-seed smoke test (71, excluded) and before A/B timing.
On a single RTX 5070 Ti, can changing only one row map switch the preferred
implementation of a compact decode refill?

## Source and contract

Use the decode `hisparse_gather_compact` device code and grid selection in
[vLLM main at 4a2c723e](https://github.com/vllm-project/vllm/blob/4a2c723e0c5d83b5d08f5632f4e572add4d4c86a/csrc/hisparse_kernels.cu#L1427-L1481)
and [PR 77386 at d5e599e6](https://github.com/vllm-project/vllm/pull/77386).
`prepare.py` checks both Git blobs, extracts the CUDA routines verbatim and
checks the shared pieces outside the row copy. The harness replaces the Torch
wrapper with aligned, preallocated buffers. All timed calls are C++/CUDA.
Upstream's [runtime](https://github.com/vllm-project/vllm/blob/4a2c723e0c5d83b5d08f5632f4e572add4d4c86a/vllm/v1/hisparse/runtime.py#L1081-L1090)
passes separate source and destination tables. Its [benchmark](https://github.com/vllm-project/vllm/blob/4a2c723e0c5d83b5d08f5632f4e572add4d4c86a/benchmarks/kernels/benchmark_hisparse_gather.py#L25-L33)
uses the same consecutive table twice. Packed reproduces those values in two
allocations to keep the argument contract and allocation count identical.

All cells have 32 independent plan rows, K=2048, 32 valid misses per row, 64
slots per page, 1152 bytes per payload row (the GLM BF16 row width).
Every invocation reads 1024 payload rows from a 72 MiB pinned host allocation
and writes them to a 72 MiB device hot pool. This is 1,179,648 **logical** H2D
bytes and 64,512/65,536 implied hot hits (98.4375%). Header, translation and
bus traffic are not measured. No hit search is executed. No query, model,
attention, cache admission, sequence sharing or end-to-end latency is modeled.

## Paired design

Each side independently selects one of five address patterns, relative to
its own request's 2048 slots. A seed assigns exactly one map per side/pattern.
The map of the unchanged side is identical across each matched comparison.
The same logical payload is scattered into the relevant host slots in all cells.

* packed — slots 0..31 in order.
* perm — same slots shuffled. This isolates order with a dense footprint.
* runs4 — eight separated four-row runs on eight shuffled pages.
* pages — one selected row per page, visited in page order.
* random — the exact slots in pages, independently shuffled within each request.

Slot locality means layout within a virtual buffer. GPU physical page frame
numbers and OS pinning topology are not observed. The inactive tail is masked.
No two active destinations alias. The full destination including unwritten
rows is checked against independently generated payload words and poison
before timing each arm in each cell.

* main — production warp-per-miss kernel from the main pin.
* pr77386 — load up to four 16-byte vectors per lane before storing.
* wide — experimental 128 threads per row, eight 512-thread blocks per plan row.
  Same device inputs, specialized to aligned 16-byte payloads and dense hot pages.
* batch — CUDA 13 `cudaMemcpyBatchAsync` on a prebuilt host list, merging only
  joint ascending consecutive runs within a request. Same data, different
  metadata availability. Report separately as a host-known counterfactual.
  No D2H copy of indices, planning or graph creation is timed.

A uses seeds 101–124, B uses 401–424. Randomize the 25 cells within a seed,
then the four arms × Eager/Graph within each of three passes. Warm up each arm
three times immediately before each timing. One timing covers 16 calls of
the same plan on one stream, bracketed by CUDA events and a host clock with
completion synchronization. Graph replays a single captured call. Do not
discard outliers. The interval per call can include launch gaps. Averages
of repetitions are not independent samples. The shared desktop is not clock-locked.

## Decision

Primary metric is CUDA event time per invocation, separately per launch mode.
Use the median across three passes per seed. For a pair X/Y report the
median of the 24 paired savings 100 × (1 − time_X/time_Y) separately per
campaign. X clearly beats Y only with at least 5% median savings and at least
21 strict wins out of 24 **in each campaign**. Apply the same test to wall
time as a sensitivity check. These are practical robustness filters, not
significance tests. No inference across machines.

Report three pools independently: main vs PR, all three device-only arms,
and all four with preplanned batch. A cell needs a clear win over every
other candidate to have a winner. A reversal requires two such cells with
different winners and exactly one changed axis within the same mode and pool.
Also count pairwise reversals separately. An undecided cell is not a tie
or proof of equivalence. A nominal winner is the smallest pooled median.
