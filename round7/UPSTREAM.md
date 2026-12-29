# 上游判断 · shared-index HiSparse

**建议保留受控实验，暂缓运行时 PR。** 已经有真实的共享索引回填路径。这里验证的是在单张桌面卡上，改动并发度和合并边界会怎样影响它。上游还没有确认这个具体设计。

## 影响和范围

1. **谁会受影响。** vLLM 使用同一个稀疏索引器的多个层在纯 decode 中可复用同一份缺失行计划。上游 [runtime](https://github.com/vllm-project/vllm/blob/5259aa0aff8e73ccce547c7593114587bc0e1727/vllm/v1/hisparse/runtime.py#L1092-L1151) 已在设备端做决策，并对每层记录独立就绪事件。回填与正在运行的层同时占用设备资源。这个路径对兼容的同组多层有意义，不能推至每种 KV connector。
2. **证据。** [上游设计说明](https://github.com/vllm-project/vllm/blob/5259aa0aff8e73ccce547c7593114587bc0e1727/docs/design/hisparse.md#L323-L350)明确要求同时测复制与整体时延。[#63801](https://github.com/vllm-project/vllm/pull/63801) 已合入有界复制网格，现有 compact gather 上限 64 块。只证明 16 块在某些窗口更快，不能推导应该替换这一默认值。
3. **排重。** [检索快照](review/search.json)覆盖 vLLM 429 条 PR，含 178 开放、164 合并、87 关闭未合并。比对变更文件并复核 8 条触及 `csrc/hisparse_kernels.cu` 的开放 PR。未看到同样的三层单次启动、两档网格对照实现。相邻的 [#77386](https://github.com/vllm-project/vllm/pull/77386) 改行拷贝指令顺序，[#77205](https://github.com/vllm-project/vllm/pull/77205) 对 QSA 使用主机打包和 Copy Engine，[#72694](https://github.com/vllm-project/vllm/pull/72694) 调整驻留优先级，[#77100](https://github.com/vllm-project/vllm/pull/77100) 调整缓存来源选择。[#74126](https://github.com/vllm-project/vllm/pull/74126) 已处理流池混用。未发现单独指派或正式接受的同题任务，检索不能排除未公开工作。
4. **若后续推进。** 先用实际 vLLM 模型重放主线 64 块与限块的差异，保留每层独立事件。如果确有剩余收益，再讨论跨层合并。合并会延迟第一个后续层的可用时间，还需处理真实跨层步幅、分离布局、多个 index group、图重放地址稳定性、空计划和不同 follower 数量。不得为了判断是否合并而在热路径读回 GPU 计数。
5. **验证缺口。** 本轮是合成 Top-K 的真实 CUDA 计算。未运行完整模型、线上请求、TP/DP 或 NPU。自写 Attention 与实际生产 backend 存在资源占用差异。需要多种真实命中轨迹、至少一台目标服务器、一致的模型精度、TPOT 和尾延迟证据。集成会增加内核、指针生命周期和就绪事件的维护成本。
6. **结论。** [原有纯搬运微基准](https://github.com/vllm-project/vllm/blob/5259aa0aff8e73ccce547c7593114587bc0e1727/benchmarks/kernels/benchmark_hisparse_gather.py#L14-L46)不覆盖资源竞争。可以先与上游讨论需不需要最小的并行与串行对照，前提是能复现真实回归。不要将整套月舟实验或固定阈值送入主线。

## 昇腾与投稿习惯

昇腾侧另核查 241 条 PR（95 开放、89 合并、57 关闭未合并）。[#25560](https://github.com/vllm-project/vllm-ascend/pull/25560) 已讨论四层组资源竞争，[#26131](https://github.com/vllm-project/vllm-ascend/pull/26131) 合入 950 的 URMA 预取。另有 [FP8 双通道](https://github.com/vllm-project/vllm-ascend/pull/28466)、[混合回填预算](https://github.com/vllm-project/vllm-ascend/pull/29112) 和 [A3 AICPU SDMA](https://github.com/vllm-project/vllm-ascend/pull/28918) 方向。本轮无昇腾真机数据，也没有理由重提这些路径。

按近期更新抽样两仓各 25 条已合并 PR。vLLM 25 条来自外部 fork，21 条没有自动关闭 issue 的关联。两个自开同作者的关联样本分别约 4 和 3 分钟后开 PR，均未指派。昇腾 25 条也都来自 fork，24 条没有自动关闭关联，另 1 条约 6 分钟且有指派。样本支持普通修复能直接开 PR，但新策略有设计取舍，仍需先讨论。不自动关闭 issue 也不代表正文没有相关链接。

本轮只读核查公开数据，未认领、发帖、评论、开 PR 或请求审查。
