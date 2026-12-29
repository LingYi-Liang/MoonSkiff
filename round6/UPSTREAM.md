# 上游取舍 · 2026-12-29

**当前不提交主机批量复制优化，也不据此否定 #77386。** 先保留可复现实验。唯一考虑的候选是给现有 HiSparse 基准加可选的动态回放，但还需要上游使用场景证据。

1. **实际使用路径。** vLLM 的 [decode 回填](https://github.com/vllm-project/vllm/blob/d4d63d6ed69306619adcbe93dd72eb596b4e2312/vllm/v1/hisparse/runtime.py#L1092-L1131)在设备上计算缺失行、更新 LRU，再从主机读取 KV。当前实现已经绕开了主机索引回传。对比方案的额外开销不是现有 vLLM 的性能损失。
2. **需求依据。** [现有微基准](https://github.com/vllm-project/vllm/blob/d4d63d6ed69306619adcbe93dd72eb596b4e2312/benchmarks/kernels/benchmark_hisparse_gather.py#L14-L49)专测连续地址下的独立 Gather。它不能回答每步更换计划后的耗时，但这符合其原始范围。本轮未发现维护者要求新增该模式。
3. **排重。** 以 HiSparse、gather、replay、descriptor 和 benchmark 等组合检索，核对了 198 条公开 PR 的文件清单（97 开放、74 合并、27 关闭未合并）。[原始基准 #63801](https://github.com/vllm-project/vllm/pull/63801)已合入。[#73659](https://github.com/vllm-project/vllm/pull/73659) 已包括 QSA LRU 的模型级对照。[#77386](https://github.com/vllm-project/vllm/pull/77386) 已测随机源地址和模型，[#77205](https://github.com/vllm-project/vllm/pull/77205) 已讨论碎片化批量拷贝与计算重叠。没有找到给同一脚本添加本轮动态控制的实现。没有独立对应 issue、正式认领或设计批准。核对至 bf8bc156，主线内核、宏、runtime 与基准源码的 Git blob 均未改变。
4. **最小范围。** 只有得到需求或真实回归后，才考虑在原脚本中增加可选的逐步变化 Top-K、初始 LRU 和设备端校验，保留现有纯 Gather 模式。不要把 MoonSkiff 的主机原型、新配置或额外同步塞进推理路径。
5. **实测与缺口。** 在 5070 Ti 上，主机方案无稳定胜点。设备侧 main 与 PR 的对比未分出稳定胜者。现有结果不足以证明已有优化在真实服务上选错。单层探针不能替代真实模型的访问轨迹、多层预取和并发计算，尤其不能外推至 H200 或昇腾。上游增加测试还需维护版本、设备和状态恢复逻辑。
6. **下一道门槛。** 在同一真实 Top-K 轨迹中，若动态基准能可靠发现静态基准遗漏的已部署路径回归，或维护者明确需要这类诊断，再讨论投稿。此前不新增 PR。

抽查最新 25 条已合并 PR，22 条来自外部 fork，23 条没有自动关闭 issue 的关联。两个同作者关联样本从开 issue 到提 PR 分别约 3 和 2 分钟，均未指派。社区样本不能代替对新基准范围的认可。
