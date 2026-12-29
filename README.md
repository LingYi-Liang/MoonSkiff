# MoonSkiff · 月舟

[简体中文](README.zh-CN.md) · [Results](FINDINGS.md) · [Reproduce](REPRODUCE.md) · [Apache 2.0](LICENSE)

**Does batching KV transfers speed up the whole attention step?** MoonSkiff replays the same page maps on CUDA and Ascend C, timing KV writes, host offload, reload and grouped-query attention (GQA).

<picture>
  <source media="(max-width: 640px)" srcset="docs/batching-en-compact.svg">
  <img src="docs/batching-en-wide.svg" alt="Time saved by batching both directions at 16 contiguous runs per layer. RTX 5070 Ti saved 17.54% and won 12 of 12 paired sweeps. Ascend 910B2 showed a 0.08% difference and won 6 of 12, inconclusive.">
</picture>

Each point compares batching with individual copies **on the same machine**. The two runs use the same 504 page maps and 2,016 trial positions. The hosts, memory links and attention kernels differ.

| 16 runs per layer | Individual | Batched | Batched wins |
| --- | ---: | ---: | ---: |
| RTX 5070 Ti · CUDA V4 | 3.324 ms | **2.741 ms** | 12/12 |
| Ascend 910B2 · AIV | 12.960 ms | 12.950 ms | 6/12 · inconclusive |

On the 910B2, batching cut host copy calls from **256 to 9**. The independent `msprof` trace still showed **256 device copy tasks** in both cases. Submission got faster in all 12 paired sweeps, but the complete step had no clear winner at any of the six fragmentation levels.

[All six points](ascend/results/batching.csv) · [Paired sweeps](ascend/results/sweeps.csv) · [Ascend C kernel](ascend/attention/native.asc) · [CUDA replay](round4/dynamic/replay.cu) · [Trace analysis](ascend/README.md)

**What if attention gets faster?** In a [separate 910B2 run](ascend/consumer/README.md), staged Cube + Vector cut eight-layer resident GQA from 5.994 to 0.680 ms. With 16 runs per layer and individual copies, full-cycle time fell 10.54%. Batching still had no clear advantage. The chart above retains the original v0.1 control.

## Check the data locally

From the repository root with Python 3.12, run

```sh
python3 -B -X utf8 verify.py
```

No accelerator, downloads or third-party packages are needed. The verifier checks the archive, matches maps and trial order, recalculates results and checks the figures. For new device measurements, see the [CUDA instructions](REPRODUCE.md) and the [Ascend instructions](ascend/REPRODUCE.md).

## Other experiments

| Question | What we measured |
| --- | --- |
| Does a faster attention kernel change the best layout? | [Five GQA kernels](round2/README.md) changed the nominal winner at 65 of 192 points. One change survived the full decision rule and retest. |
| How soon should attention start? | With [layout and copy order fixed](round3/PROTOCOL.md), releasing each layer beat waiting for all eight in 763 of 768 comparisons. |
| Can the host plan copies cheaply enough? | With [dynamic resolution and index readback](round6/README.md), the device gather won 17 of 18 cases. |
| Does 99% overlap mean the copy is free? | In a [separate sparse replay](FINDINGS.md#overlap-interference-and-request-mix), 99.3% of follower copy time overlapped attention. Attention took 24% longer. |

**Scope** · Seven CUDA studies and three Ascend studies on synthetic inputs, with one card per system. The comparison measures the effect of a change within each implementation. It cannot isolate chip architecture, rank peak hardware performance or predict model-serving throughput.

[Study index](FINDINGS.md#inspect-or-reproduce) · [Measurement rules](ascend/README.md#how-to-read-a-win) · [Third-party notices](THIRD_PARTY_NOTICES.md)
