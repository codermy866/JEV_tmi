# 最邻近工作及复现等级

本表为定向核查，未覆盖所有数据库。既有实现链接和版本见 [历史审计](../sampling_final/05_literature_audit.md)。

|工作|与本研究的关系|
|---|---|
|[ABMIL，ICML 2018](https://proceedings.mlr.press/v80/ilse18a.html) 与[作者实现](https://github.com/AMLab-Amsterdam/AttentionDeepMIL)|同类注意力比值聚合，本项目用标量值头及固定临床偏置|
|[Jacobian 正则](https://arxiv.org/abs/1908.02729) 和 [Dropout，NeurIPS 2013](https://proceedings.neurips.cc/paper/2013/hash/38db3aed920cf82ab059bfccbd02be6a-Abstract.html)|局部导数和随机删失已有理论基础。M11 约束门控导数，不能代表所有输入正则|
|[PointGuard，CVPR 2021](https://arxiv.org/abs/2103.03046)|子采样投票抵抗点云改动。这里针对确定性池化在固定配额下求最小有符号值|
|[AEM，MICCAI 2025](https://papers.miccai.org/miccai-2025/0056-Paper5183.html)、[概率平滑](https://arxiv.org/abs/2507.14932)、[ASMIL，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/dea9b4b6f55ae611c54065d6fc750755-Abstract-Conference.html)|M31 熵、M32 平滑为统一头适配，未拟合概率后验。历史 ASMIL 仅用教师监督|
|[CoCoMIL 预印本原文](https://arxiv.org/html/2612.40613v1)|式 2–3 约束联合注意力质量，4.2.4 涵盖有界分数下精确 Softmax 决策，4.3 隔离熵梯度。未核实官方源码。按原文实现固定 CAP 和 SOE，比例 0.1205，熵权重 0.1，替换为本项目的二分类帧头。对降序概率，逐段取剩余概率累积与包络增量累积之比最大的前缀，按该段包络总量归一化。各段缩放因子单调，段内前缀可行，满足 KL 投影最优性条件。核查约束和自动微分。仅比较完整分类，未复制原文全部证书|
|[StableMIL 代码](https://github.com/theeeqi/stableMIL)、[DSMIL](https://github.com/binli123/dsmil-wsi)、[ACMIL](https://github.com/dazhangyu123/ACMIL)|前者依赖 WSI 区域聚合与坐标，当前缺等价空间输入，未以相邻正则冒充。后两者使用历史同输入适配结果，仅比较分类|
|[最小紧凑解释，2026 预印本](https://arxiv.org/abs/2605.12575)、[Dinkelbach 1967](https://ideas.repec.org/a/inm/ormnsc/v13y1967i7p492-498.html)|寻找存在的充分子集与对所有子集作保证量词不同。分式求根有明确先例|
|[主动采样，MICCAI 2024](https://papers.miccai.org/miccai-2024/771-Paper2052.html)、[时序早分类](https://arxiv.org/abs/2402.00857)|部分观测停止需独立校准且不能访问未来帧。本研究回顾性预算不能提供这种保证|
