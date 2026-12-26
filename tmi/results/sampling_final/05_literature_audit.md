# 相关方法与复现边界

下表按公开项目、论文页或预印本标识追踪。未核实的 DOI 与版本不作推测。统一使用 projectedA 袋、相同先验和训练预算，无法保证各架构达到作者的最优设置。

|工作与来源|依据与实际执行|
|---|---|
|[Attention-based Deep Multiple Instance Learning，ICML 2018](https://proceedings.mlr.press/v80/ilse18a.html)|[作者代码](https://github.com/AMLab-Amsterdam/AttentionDeepMIL)，重实现标量 ABMIL|
|[ACMIL，ECCV 2024](https://github.com/dazhangyu123/ACMIL)|e53d19c，重实现五分支、前十遮六及多样性|
|[AEM，MICCAI 2025](https://papers.miccai.org/miccai-2025/0056-Paper5183.html)|[b0027cf](https://github.com/dazhangyu123/AEM)，entropy 为负熵 0.1 的统一头适配|
|[ASMIL，ICLR 2026](https://github.com/Linfeng-Ye/ASMIL)|5d06227，ASMIL_ema 仅借用 EMA 教师注意力监督|
|[StableMIL](https://github.com/theeeqi/stableMIL)|67b2791，官方模型使用二维坐标、融合标签、区域索引及掩码，当前无可比的 WSI 坐标。未完成官方复现。表中 stable 仅指 q 的相邻差分平方|
|[Smooth Attention for Deep MIL](https://arxiv.org/abs/2307.09457) 与 [Probabilistic smooth attention](https://arxiv.org/abs/2507.14932)|smooth 仅为位点内邻接 logits 平方差，未实现论文完整模型或概率后验|
|[DSMIL](https://github.com/binli123/dsmil-wsi)、[CLAM](https://github.com/mahmoodlab/CLAM)、[TransMIL](https://github.com/szc19990412/TransMIL)|前两项为双流及实例监督适配，后者使用本地 vendor 层和位置编码|
|[RRT-MIL](https://github.com/DearCaat/RRT-MIL)、[DGR-MIL](https://github.com/ChongQingNoSubway/DGR-MIL)|本地 vendor 模块，256 维输入投影、四区域或五原型，窗口与中心更新见 native_external.py|

相关已有理论包括 Softmax MIL、熵正则、图平滑、Jacobian 惩罚与镜像下降。候选差异是将患者袋内位点投影能量比和有限掩码协方差引入聚合。当前结果不支持优先权或临床优势声明。未形成覆盖全部 2025–2026 会议与期刊的系统综述。
