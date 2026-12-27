# 最接近的已有工作

采用定向检索与既有代码审计，不作穷尽的优先权声明。代码可取得不等于完成官方复现。历史工程的[版本清单](../sampling_final/05_literature_audit.md)和[证书边界](../observation_sufficiency/01_literature_audit.md)为补充依据。

|研究|相关性及边界|
|---|---|
|[ABMIL，ICML 2018](https://proceedings.mlr.press/v80/ilse18a.html)、[ACMIL](https://github.com/dazhangyu123/ACMIL)、[AEM，MICCAI 2025](https://papers.miccai.org/miccai-2025/0056-Paper5183.html)|注意力聚合、遮挡和熵正则均已有明确先例。当前操纵对象是标量聚合的分类敏感度|
|[ASMIL，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/dea9b4b6f55ae611c54065d6fc750755-Abstract-Conference.html)、[StableMIL 仓库](https://github.com/theeeqi/stableMIL)、[概率平滑注意力](https://arxiv.org/abs/2507.14932)|稳定性、教师监督和空间平滑有相关工作。既有统一头适配不等于完整官方模型。缺 WSI 区域元数据|
|[CoCoMIL 预印本](https://arxiv.org/html/2612.40613v1)|已有稀疏打分扰动与精确判号分析。此处改变可行掩码并与基础分类器比较。固定基准损失差由单调变换直接得到|
|[ReconBoost，ICML 2024](https://github.com/huacong/ReconBoost)、[MUST，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Kim_MUST_Modality-Specific_Representation-Aware_Transformer_for_Diffusion-Enhanced_Survival_Prediction_with_Missing_Modality_CVPR_2026_paper.pdf)|模态竞争和缺模态学习领域已有训练机制。当前采用固定临床偏置和同一模态内部部分观测，未重训上述网络|
|[PCGrad 原文](https://arxiv.org/pdf/2001.06782) 与[作者仓库](https://github.com/tianheyu927/PCGrad)、[CAGrad 原文](https://arxiv.org/pdf/2110.14048) 与[作者仓库](https://github.com/Cranial-XIX/CAGrad)|投影、自适应组合及目标冲突均非新理论。M24 仅单向保护分类，M25 双向投影，未声称实现 CAGrad|
|[约束学习](https://arxiv.org/pdf/2103.05134)、[风险优化](https://sites.math.washington.edu/~rtr/papers/rtr206-RiskTutorial_INFORMS2007.pdf)、[Jacobian 正则](https://arxiv.org/abs/1908.02729)|乘子投影、CVaR、局部敏感度和协方差二次型已有基础。需用同强度对照证明引入方向性确有额外作用|

值得研究的是在同一患者、同一偏置和同一采样结构下，保护教师方向是否减少纠错损失。M21 与 M28 的权重位置对照、随机及打乱方向、等谱控制是直接证据。尚未核实所有 2025–2026 期刊和会议的官方实现，不依据检索缺失声称首创。
