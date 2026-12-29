# 月舟 · MoonSkiff

[English](README.md) · [七轮实验](FINDINGS.md#inspect-or-reproduce) · [复现指南](REPRODUCE.md) · [Apache 2.0](LICENSE)

**KV Cache 回填与 Attention 几乎完全重叠，还要付出多少代价？** 月舟是一套 CUDA 基准测试。它重放主机到 GPU 的回填，让搬运和计算并行，计时直到两条流都完成，再单独追踪 Attention 和 GEMM 的执行时间。

<picture>
  <source media="(max-width: 640px)" srcset="docs/refill-zh-compact.svg">
  <img src="docs/refill-zh-wide.svg" alt="RTX 5070 Ti 的 CUPTI 追踪 T。无后续层回填时 Attention 耗时 137.9 µs，逐层回填时为 171.2 µs，重叠率 99.3%。合并回填时为 139.0 µs，重叠率 99.8%。">
</picture>

逐层回填时，后三层回填内核有 **99.3% 的活跃时间**与第一层 Attention 重叠。但第一层 Attention 比单独运行时多花了 **24%** 的时间。第二次追踪也观察到相同现象，重叠率为 99.2%，耗时从 138.1 增至 171.6 µs。

[时间线](round7/results/timeline.csv) · [重叠率算法](round7/timeline.py) · [搬运内核](round7/refill.cuh) · [第七轮详解](round7/README.md)

## 同样搬 2.25 MiB，收益为什么会缩水？

另一组实验计时覆盖**连续四层的回填、Attention 和投影**。固定 32 个请求，每层共缺 2,048 行，改变缺失在请求间的分布。基线为后三层各启动一次 64 个线程块的内核，合并方案把这三次回填交给一个 16 块的内核。

| 每个请求缺多少行 | 基线 | 合并回填 | 配对节省 |
| --- | ---: | ---: | ---: |
| 32 个各缺 64 行 | 869.9 µs | 807.1 µs | **7.1%–7.2%** |
| 16 个缺 128 行，其余全命中 | 822.8 µs | 808.7 µs | 1.6%–1.8% |
| 上一行的请求重新排序 | 820.8 µs | 807.2 µs | 1.5%–1.7% |

**变化最大的是基线。** 合并方案始终在每步 808 µs 附近。只有缺失均匀时，它相对[固定版本的 vLLM Gather](round7/raw/pins.json) 才达到判胜门槛。此时即使保持逐层回填，只把线程块从 64 个减到 16 个，也已节省 5.3%–5.4%。

每次连续计时 12 步，换算为每步耗时。每个种子重复 3 次取中位数，表中再取 48 个种子的中位数。节省比例按种子配对，区间两端为两批各 24 个种子的中位数。每批均须至少赢 21 次且节省中位数不低于 5%。只有后两行单独检验了请求顺序。

[原始记录](round7/skew/raw/) · [耗时表](round7/skew/results/timing.csv) · [配对结果](round7/skew/results/pairs.csv) · [负载构造](round7/skew/PROTOCOL.md)

## 没有 GPU 也能复核

在仓库根目录用 Python 3.12 执行

```sh
python3 -B -X utf8 verify.py
```

脚本只用标准库，无需联网。它校验归档文件，从已记录的数据重算七轮结果，并核对首页图表。要重新测量设备性能，请按[真机复现指南](REPRODUCE.md)运行。

## 从你遇到的问题开始看

| 工程问题 | 可以复现的对照 |
| --- | --- |
| 要改 KV 布局，还是让计算早点开始？ | [第一轮](ROUND1.zh-CN.md)改变分组，[第二轮](round2/README.md)优化 GQA 内核，[第三轮](round3/README.md)固定布局和复制调用，只改变放行时机。 |
| 原布局改用批量复制，能省掉重新排布吗？ | [第四轮](round4/README.md)把写入、卸载、回载、Attention 一起计时，并用 FlashInfer FA2 复测。 |
| 让 CPU 生成搬运列表划算吗？ | 对照[第五轮预建列表](round5/README.md)和[第六轮动态索引](round6/README.md)。计入索引回传、建表和提交后，设备端 Gather 在 18 个工况中稳定胜出 17 个。 |
| 计算负载改变时，要不要切换策略？ | [第七轮](round7/README.md)用新种子确认了两种方案在叠加 GEMM 后发生反转。七种方案的全局最优策略仍未观察到稳定切换。 |

**测量范围**　单张 RTX 5070 Ti，合成请求，未锁频。当前没有完整模型的服务时延、吞吐量、昇腾真机数据或跨硬件加速比。

[v0.1 研究预览](FINDINGS.md) · [复现环境](REPRODUCE.md) · [第三方声明](THIRD_PARTY_NOTICES.md)
