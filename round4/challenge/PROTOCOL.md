# Are the gains confined to V4 or to one copy API?

This follow-up was designed after seeing Round 4's native results. Confirm
R=16, Q=64 with new geometry seeds. Check R=1, 8 and 12 as contrasts. Each
case has one write, one eviction, and one reload with prefix attention.
Same dimensions, CUDA writer, deterministic BF16 inputs and host-visible
barriers as Round 4. Here all arms share the exact same pinned arena as well
as one reload destination. Time from before writer dispatch to eviction
completion, then from there to consumer completion. Descriptors are prepared
outside the timed region for every path. No CPU packing. Compare paths only
inside this experiment. Python eager dispatch differs from C++ submission.

All six paths run V4 with FP32 output and FlashInfer 0.7.2 FA2 with BF16
output separately. The latter reads a strided paged NHD view into the same
allocation. No explicit transpose or intermediate layout conversion is made.
The 2-layer page stride is 524288 BF16 elements. Both use identical K/V and
query inputs. All eight layers issue in order, with one consumer wait per
group. Each layer calls the same native wrapper, which submits copies only
when the group starts.

| Path | Physical layers per group | D2H descriptors | H2D descriptors | API |
|---|---:|---:|---:|---|
| layer | 1 | 8R | 8R | asynchronous copies |
| pair | 2 | 4R | 4R | asynchronous copies |
| split_save | 2 | 8R | 4R | split each D2H into adjacent halves |
| split_load | 2 | 4R | 8R | split each H2D into adjacent halves |
| batch_layer | 1 | 8R | 8R | CUDA 13 batched copies |
| batch_pair | 2 | 4R | 4R | CUDA 13 batched copies |

Use cudaMemcpyBatchAsync with stream-ordered sources and no placement or
overlap hints. Issue one batch for all D2H copies after the eight writer
kernels and one batch per ready group for H2D. There are no dependent copies
inside a batch. No assumption about hardware transactions or graph lowering.

Primary replication compares layer with pair at R=16. The stronger test
compares batch_layer with batch_pair, and batch_layer with pair. The two
split controls separately challenge the role of eviction and restoration.
Report layer vs batch_layer and pair vs batch_pair too. Use two processes
with seeds 96181 and 45949, six sweeps each, two warmups and seven trials
with randomized arm order. Use the same 1.03 ratio, per-process agreement
and 10/12 paired wins, separately by Eager and Graph. Guard against winner
selection by reporting every contrast. These engineering tests do not yield
an independent confidence interval per cell.

Every arm must reconstruct the full 64 MiB in device storage, host and
reloaded device storage after poisoning, and match the complete reference
output of its own backend byte for byte across both runs. CPU FP64 bounds
and reporting of the earlier BF16 absolute-only failures follow Round 3.
Library planning, graph capture, allocation and verification are untimed.
A two-point smoke and preliminary API/stride checks are excluded.
