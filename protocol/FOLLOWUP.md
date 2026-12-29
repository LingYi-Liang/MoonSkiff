# Targeted follow-up · predeclared after inspecting sessions A and B

This is a post-hoc mechanism check. It is not a third input to the primary
phase map or its prediction test. All modes use the original device code.
Question: why does G=2 sometimes beat G=1 at high fragmentation?

Re-run R=1,16 by Q=1,8,12,24,32 using 8 sweeps and 9 paired trials per
condition in each of eager and graph, seed 31299. Compare six paths:

| Path | Physical grouping | Layers released together | Copies per source run |
|---|---:|---:|---:|
| layer | 1 | 1 | 8 |
| delay2 | 1 | 2 | 8 |
| pair_split | 2 | 2 | 8 |
| pair | 2 | 2 | 4 |
| wait_all | 1 | 8 | 8 |
| bulk | 8 | 8 | 1 |

The pair_split path splits each original pair DMA request into two consecutive
equal chunks. At R=16 that is 512 KiB each. No source or destination change,
no new readiness signals, no extra bytes, no change to the consumer. The
driver is still free to schedule or combine the calls. Do not interpret
a difference as a count of physical copy-engine commands. delay2 vs layer
keeps the data locations and count constant but changes readiness and
the number of synchronization actions. These are not orthogonal effects.

Report all cells, times and paired directions, including inconclusive ones.
Use the same FP64 and byte reference established in the main study. Archive
the inputs, differential source, and raw logs separately.
