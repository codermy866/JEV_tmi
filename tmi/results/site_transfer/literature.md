# 近期研究与本项目的区别

这是一轮对相近机制的定向检索。医学任务、监督粒度和可用校准数据不同，不把文献数字放进同一排行榜。

|文献|本轮采用的内容|证据边界|
|---|---|---|
|[QG-MIL，MICCAI 2026](https://papers.miccai.org/miccai-2026/0839-Paper3611.html)|直接使用[作者代码固定版本](https://github.com/unica-visual-intelligence-lab/QG-MIL/tree/5f4dbe93b65b949da69ecaf49a7a569878ace5eb)的 qgmil_light，一层四头、256 维，使用本研究的患者特征、临床偏置、BCE 与训练协议|作者仅开放模型定义。此为官方模型移植，未复现作者全部变体或原数据实验。计算量与标量头不同|
|[FC-MIL，IEEE TMI 2026](https://doi.org/10.1109/TMI.2026.3697015)|参考频率结构与特征干预的思路，在已知位点及路径上测试低频混合和反事实重排|原论文研究病理切片。这里直接过滤沿 OCT 扫描序号的特征，未复现其频率注意力与因果正则|
|[FGR，ICML 2026](https://proceedings.mlr.press/v306/zhang26he.html)|参考无目标域条件中的低通干预和受约束的权衡。用源侧 AUROC 作筛选底线并评价 NLL|没有实施其图像频率变换或参数梯度投影，源院筛选不提供优化步的理论保证|
|[Robust sensitivity control，MICCAI 2025](https://papers.miccai.org/miccai-2025/0792-Paper2982.html)|将敏感度目标与排序质量分开，考查阈值迁移|原研究使用少量校准样本和基于最优传输的分数匹配。这里不用目标医院的校准样本，不能声称对该方法直接优效|
|[DualCaMIL，MICCAI 2026](https://papers.miccai.org/miccai-2026/0309-Paper3710.html)|区分单帧线索与患者共性模式，检验共同偏移和组内干预|本项目无配对病理图像指导。医院和类别标记不足以识别因果机制|
|[Logit adjustment，ICLR 2021](https://openreview.net/forum?id=37nvvqkCo5)|参考类别频率校正，改为医院相对全部来源的对数优势偏置，随后改为估计临床未解释的剩余偏置|训练偏置仅由训练患者计算。类条件分布会改变，不能认定医院差异只有患病率一种原因|

本项目的具体探索是保持原冻结视觉特征与病例级网络，比较投影空间中低频结构、源侧医院偏置以及阳性分数混合分布三个可分离的问题。图平滑、对数优势、条件截距和混合分布本身均是已有数学工具。没有进行全领域首创性认定。
