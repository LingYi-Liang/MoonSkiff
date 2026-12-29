# C/D sensitivity check · keep the consumer wait on the GPU

Selected after A/B showed higher synchronized step latency even for the
precomputed batch. Repeat the packed, source-only permutation and
destination-only permutation cases with new seeds 2701..2724 and 3001..3024.
The 28 timed steps now have **one** final host fence. Retain the layer-ready
event and consumer stream wait each step. Include a 256 KiB D2D copy per
step to feed the next logical Top-K into fixed graph addresses in the same
stream. There is no attention or feedback from an autoregressive sampler.
This is a back-to-back throughput sensitivity check. A/B stays primary.

Hold the resolver and both host algorithms constant. Skip Wide. Replay the
main gather in two extra controls. Split inserts a host fence after resolution,
then enqueues main separately. Mirror adds the same pack64 and D2H copy before
that fence, discards the returned list, then also enqueues main. In Graph mode
these controls replay a front graph followed by the same eager main launch.
They separate the return from a split submission but cannot isolate an API
internally. Known retains one prebuilt list per step and per-step graphs,
so it is excluded from the live choice.

As in A/B, warm the first four steps and use the same independently verified
state at the start of each arm. Omit in-chain audit kernels. Verify the last
step and the final LRU, tags and all bytes after each trajectory. All miss
destinations across the 32 steps are disjoint. The per-seed observation is
now the full timed interval divided by 28. Apply the same two-campaign 5%,
21/24 decision rule to wall time. CUDA events additionally bracket the entire
chain. Never pool C/D with synchronized A/B measurements.
