# 月舟 · MoonSkiff

[English](README.md) · [实验结果](FINDINGS.md) · [复现指南](REPRODUCE.md) · [Apache 2.0](LICENSE)

**批量搬运 KV Cache，算上 Attention 还能快多少？** 月舟用 CUDA 和 Ascend C 重放同一批页表，从写入 KV、卸载到主机、逐层回载，一直计时到分组查询注意力（GQA）计算完成。

<picture>
  <source media="(max-width: 640px)" srcset="docs/batching-zh-compact.svg">
  <img src="docs/batching-zh-wide.svg" alt="每层 16 个连续段时，相对逐段搬运，双向批量在 RTX 5070 Ti 上节省 17.54%，12 组全赢。在昇腾 910B2 上名义差为 0.08%，12 组赢 6 组，未决。">
</picture>

图中每个点都和**该机器上的逐段搬运**比较。两端逐项匹配了 504 份页表和 2,016 个计时位置。两台机器的主机、内存链路和 Attention 实现不同。

| 每层 16 段 | 逐段 | 批量 | 批量胜次 |
| --- | ---: | ---: | ---: |
| RTX 5070 Ti · CUDA V4 | 3.324 ms | **2.741 ms** | 12/12 |
| 昇腾 910B2 · AIV | 12.960 ms | 12.950 ms | 6/12，未决 |

在 910B2 上，主机复制调用从 **256 次减到 9 次**，独立的 `msprof` 追踪中两种方案仍各有 **256 条设备复制任务**。主测点的 12 组配对中，批量方案每次都更快完成提交，但计入等待和计算后，六档碎片度均未分出稳定赢家。

[六档结果](ascend/results/batching.csv) · [逐轮数据](ascend/results/sweeps.csv) · [Ascend C 源码](ascend/attention/native.asc) · [CUDA 对照](round4/dynamic/replay.cu) · [昇腾详解](ascend/README.zh-CN.md)

**Attention 快了以后呢？** [另一次 910B2 对照](ascend/consumer/README.zh-CN.md)中，Cube + Vector 把常驻 KV 的八层 GQA 从 5.994 ms 降到 0.680 ms。每层 16 段、固定逐段搬运时，完整周期缩短 10.54%。双向批量仍未稳定胜出。上图保留 v0.1 原始对照。

## 无卡复核

在仓库根目录用 Python 3.12 执行

```sh
python3 -B -X utf8 verify.py
```

只需标准库，无需联网。校验器检查文件摘要、页表和执行顺序，从计时记录重算结果并校验图表。要重新上机测量，请看 [CUDA 复现指南](REPRODUCE.md)和[昇腾复现指南](ascend/REPRODUCE.md)。

## 其他实验

| 工程问题 | 实验结果 |
| --- | --- |
| 加速 Attention 会改变最优布局吗？ | [五版 GQA 内核](round2/README.md)让 192 个测点中的 65 个换了名义赢家，只有 1 个通过严格判据和复测。 |
| 何时放行计算？ | [固定布局和搬运顺序](round3/README.md)后，逐层放行对比等齐八层，在 768 个对照里赢了 763 个。 |
| 让 CPU 生成列表划算吗？ | [计入动态索引解析和回传](round6/README.md)后，设备端 Gather 在 18 个工况里稳定赢了 17 个。 |
| 搬运重叠率 99% 还会拖慢计算吗？ | 在[另一组稀疏回填实验](round7/README.md)中，99.3% 的后续层回填时间与 Attention 重叠，Attention 仍多耗时 24%。 |

**测量范围**　七轮 CUDA 实验和三轮昇腾实验，均为单卡、合成输入。对照反映各自实现内优化前后的差异，不能据此单独归因于芯片架构、推断硬件峰值或整模型吞吐。

[实验索引](FINDINGS.md#inspect-or-reproduce) · [判胜方法](ascend/README.zh-CN.md) · [第三方声明](THIRD_PARTY_NOTICES.md)
