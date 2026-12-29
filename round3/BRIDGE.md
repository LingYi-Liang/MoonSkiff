# Near the old crossover

Supplement to the new fixed plan, selected from Round 2 before examining the
full new joint timings. Reuse the original C++ submission schedule verbatim,
including its native event count and CPU issue order. Run 8 sweeps of 7
synchronized trials at R=8,16 and Q=1,32,64,96, with V0 and V4, Eager and
Graph, and seven (packing, release) settings: (1,1), (1,2), (1,4), (1,8),
(2,2), (4,4), (8,8). Keep every sample and require identical results within
each consumer across all layouts and gates. The old R=8,Q=64,Eager cell was
chosen in advance because it survived the previous independent confirmation.

For g>1, report the paired cost terms, in microseconds, at fixed consumer:
  T(g,g)-T(1,1) = [T(1,g)-T(1,1)] + [T(g,g)-T(1,g)].
The first term in this bridge includes the old event overhead and CPU issue
timing. The second combines copy coalescing and the consumer's memory layout.
The new primary experiment separately fixes all eight producer markers and
eight waits. Do not pool bridge times with the primary timings. Apply the 3%
and 7/8 paired-wins requirement to supplement comparisons. Single process,
no population claim.
