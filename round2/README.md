# 5070 Ti · GQA 与 KV 回载复测

**主测 368,256 条，另用新页序复测 47,040 条。** V0→V4 有 65/192 格换了名义赢家，仅 Eager、R=8、Q=64 通过四策略反转判据和独立复测。主测 V0 的 G1/G2 为 2.918/3.066 ms，V4 为 1.523/1.448 ms。新页序分别为 2.933/3.092 与 1.540/1.476 ms。V3 的三个严格候选均未通过新页序确认。V4 纯计算加速不适用于小 Q。

**旧策略能否复用。** 用 A 重新校准后在 B 的每模式 68 个留出点评分。V4 沿用上轮查表与重新查表的平均选择损失分别为 Eager 0.753% / 0.130%、Graph 0.431% / 0.336%。预测生成时 B 刚开始采集，尚未读取 B 计时。此项为附加检验。

[五版相图](results/phase.svg) · [纯计算](results/kernel.csv) · [逐格墙钟、事件与提交](results/phase.csv) · [反转](results/changes.csv) · [独立复测](results/confirm_switches.csv) · [旧表迁移](results/regret.csv)

V0 复用原核。V1 一次读取供两头使用。V2 复用到两行，单行退回 V1。V3 以 8 行 × 2 头做 BF16 MMA，并将 softmax 权重拆为高低两个 BF16 分量参与 PV，FP32 累加。V4 加 64 KiB 共享内存页，使用 cp.async 和 ldmatrix 在 warp 间复用。仍使用同一归并核。浮点运算顺序有变化。[完整 CPU FP64 对照](reference.json)只覆盖既定合成输入。

- **主测**　[规则](PROTOCOL.md)。载荷固定为 64 MiB 的预排布锁页 KV，8 层，各 2048 历史 token。每版 192 格，Eager 与 Graph 分开。G 是物理打包与放行宽度。Q 是独立查询行数，R 是每组主机连续段数。时延限于该前缀注意力片段，不含打包、建图或服务调度。
- **判读**　变化表的 nominal 统计名义切换，strict 要求前后版本各自在四方比较中达到稳定判据，strict_faster 还要求固定 G1 纯计算明显变快。确认表的 all 和 pair 分别是四方和两两复测，不能相加。[独立复测方案与成本评分](TRANSFER-CHECK.md)。
- **复核**　在项目根目录执行 `python -B round2/check.py`。只读原始资料，无需显卡。 GPU 复跑见 [REPRODUCE.md](../REPRODUCE.md)。
