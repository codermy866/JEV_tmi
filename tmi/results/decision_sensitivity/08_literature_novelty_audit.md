# 文献与原创性边界

- [Attention is not Explanation](https://aclanthology.org/N19-1357/) 讨论注意力与解释的差别，不能将该一般命题当成本研究首创。
- [Additive MIL，NeurIPS 2022](https://arxiv.org/abs/2206.01794) 已从实例对分类结果的贡献研究可解释性。本研究明确改变掩码后重新归一化，比较未中心化贡献与中心化导数。两种定义的删除干预不同。
- [AEM，MICCAI 2025](https://papers.miccai.org/miccai-2025/0056-Paper5183.html) 以熵控制注意力；[ASMIL，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/dea9b4b6f55ae611c54065d6fc750755-Abstract-Conference.html) 研究注意力稳定；[Causal ATTention MIL](https://proceedings.mlr.press/v260/wu25b.html) 从不同角度处理弱监督。此处没有对所有方法重新调参。
- [概率平滑注意力](https://arxiv.org/abs/2507.14932) 与 [StableMIL](https://github.com/theeeqi/stableMIL) 不是 M07 或 M11。原仓库核查显示 StableMIL 需要 WSI 空间坐标、融合与区域索引。当前 OCT 位点序号不具备这些信息，不声称官方复现。外部对照沿用上轮已核验同特征和同划分的适配实验，具体版本与限制见 ../sampling_final/05_literature_audit.md。pubASMIL_ema 只实现教师监督，pubACMIL 为重实现。
- [抽样理论](https://www.gesis.org/fileadmin/admin/Dateikatalog/pdf/guidelines/sampling_theory_gabler_haeder_2016.pdf) 和[比率估计](https://www.stat.berkeley.edu/users/rice/Book3ed/p227.pdf) 是已有数学基础。残差线性化、有限总体修正、Softmax Jacobian 和稳健核都不是新理论。

潜在贡献是把这些表达式落实到原生独立帧头，验证实际非线性误差、明确分母失效条件，并用等梯度及强贡献对照区分描述与训练。未发现依据宣称首次提出比率分解，也未进行穷尽式系统综述。不能用缺乏完全相同论文作为原创性证明。
