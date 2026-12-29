# Confirmation C/D · number of batch entries

This is a follow-up selected **after** A/B, not part of the primary grid.
The largest contrast was the cost of the batch API when just one side was
permuted. The packed batch had a favorable point estimate vs main but it
did not reach the decision rule. Keep that negative result intact.

Repeat the packed/perm 2×2, with exactly the same slots on each side. Change
only the mapping of logical payloads to slots. New seeds C=701..724,
D=901..924. Increase passes per seed from 3 to 15 to reduce sensitivity
to short disturbances. Still 16 submissions per timing and 3 warmups.
Use all four original arms and a fifth control, rows, which deliberately
issues exactly 1024 entries of 1152 bytes in a single cudaMemcpyBatchAsync
even when both sides are contiguous. It differs from batch only in the range
list. These are API entries, not measured hardware transactions. No address
planning or host readback is timed.

Same decision rule as A/B: paired medians, >=5% and >=21/24 wins per
campaign, separately for Eager and graph. Repeat the original winner pools
without rows. For the diagnostic control, compare batch vs rows and the
cost of the one-sided permutations within rows. An effect confined to batch
supports a descriptor-count explanation for that API on this GPU. It does
not identify a specific driver mechanism. Host-known schedules cannot be
assumed available on the real vLLM compact path.
