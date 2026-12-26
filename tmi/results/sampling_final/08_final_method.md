# 最终建议与双语贡献

保留 Qwen Projected + FullVar 0.1 作为研究参照。每帧取 49 个投影 token 均值，训练折标准化后经 256 维共享头产生注意力和响应。对 120 帧作全局 softmax，加交叉拟合的临床与阴道镜先验。BCE 加位点内 Jacobian 方差，推理不需要梯度。它来自历史工作，不能列为本轮新增算法。

中文贡献摘要：在同一批患者、相同采样掩码与训练预算下，分解响应幅度、空间分组和可微聚合对诊断及缺帧的影响。结果支持将幅度匹配和重复掩码列为必要对照，目前不足以主张新的分类优势。

English contribution statement. We evaluated response scaling, within-site sensitivity and differentiable pooling under matched patient splits and sampling masks. Matching OCT amplitude changed probability errors, while repeated masks reversed the apparent stability gain of a single draw. Neither candidate improved discrimination over the existing FullVar reference.
