# V · one prespecified check on new seeds

C/D produced just one wall-time pair reversal among 336 comparisons.
This is exploratory. Before a further run, freeze the candidate pair and
map. Check only whether the C/D direction survives 24 new matched seeds
9101..9124. Use the original executable, including its order randomization,
all other cases and their checks. Do not mine any other V cell for new
winners or use V to rescue the A/B result.

For 32 misses per request, source permuted, destination packed, expect
the 64-block bundle to beat tiles in idle, and tiles to beat the same
bundle in GEMM. Each direction must have ≥5% median paired savings and
≥21/24 strict wins in V on wall time. Report event time only as sensitivity.
This does not constitute a seven-way winner change or an end-to-end result.
