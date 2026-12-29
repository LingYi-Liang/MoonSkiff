# Fixed physical layout and compute release

Frozen after a pilot at R=1,16 / Q=1,8,13,32,96,128 and before the full grid.
Scope: one host-prepacked synthetic 64 MiB prefix, eight independent ordered
layers, 16 pages of 128 tokens, 8 KV heads, 16 Q heads, D=128, BF16 input.
Queries are noncausal over the cached 2048 tokens. No suffix attention,
model weights, online packing, logit sampling, device clock lock or TTFT.

Use Round 1's archived geometry, including each process and sweep. All arms
use one dense [layer,page,K/V,token,kv-head,feature] arena. Same ordered
8R H2D calls of the same sizes and addresses and eight producer events per
request. Queue all H2D operations on a non-blocking stream before submitting
the eight attention calls on the second stream. Consumer layer i (zero based)
waits for the event of layer floor(i/F)*F+F-1. Thus every F=1,2,4,8 path
has eight waits and identical issue order. F=8 waits for every layer, but
does not change physical packing or coalesce copies. Round 2 changed packing
and gates together and interleaved CPU submission, so its absolute times
are not directly pooled with this round.

Use V0, V4 as in Round 2 (FP32 output). Compare V4-BF (V4 with final page
merge rounded to BF16 at the store) vs FlashInfer 0.7.2 paged FA2 with BF16
output. One shared page table, all pages active, identical page order. Plans,
workspace setup, warmups, capture, verification outside timing. Joint latency
is wall time through the terminal event. Eager includes host wrapper overhead.
Favor Graph Compute-only CUDA events to compare device consumers. Graph node
optimization and physical DMA task count are not inferred from API counts.

Correctness: CPU FP64 full reference across Q, bounds checked for each
implementation, bitwise equality across gates and modes within each
implementation. V0/V4 at Q=128 must reproduce archived hashes, FP32 atol
2e-5. V4-BF must equal BF16 conversion of V4. FlashInfer has no FP32-output
variant here. The initial BF16 pilot absolute-only tolerance 0.002 failed for
FlashInfer on 1 of 2097152 scalars (max 0.002133031, relative L2 0.00260115).
Keep reporting the old count. For the formal BF16 runs use the same mixed
bound on BOTH BF16 outputs: abs(error) <= .002 + abs(reference)/128 and
relative L2 < .005. Passing it does not mean bitwise parity between kernels.

Use 2 processes, 6 sweeps per process, seven paired randomized trials with
two warmups, 8 R values x 12 Q values. Four-way rule as in Round 2: both
process medians and the pooled winner agree, second/best >= 1.03 and wins
against every rival in at least 10/12 sweeps. Separate two-way contrasts
use the same margin, consistency and win count. Report median times, losses
of fixing F=1 vs per-cell best, and the pre-existing R=8,Q=64 crossover.
Check all cells. Tests are engineering reproducibility checks, not population
confidence intervals. No claims about untested architectures.
