# 数据流和认证范围

历史基点 ece118aa499ac8dcf8f964b2c6c5ca74e143c9da。984 人，303 位 CIN2+，五中心，118080 帧。按同一患者、12 位点、每位点 10 个空间位置组成袋。连续扫描不等于独立重复。研究只访问已有冻结帧缓存和授权协变量。采样空间体现位点配额，不含帧间物理距离，也不证明组内顺序有效。

study.inputs 和 structured_base.split 负责外院排除、源内特征标准化及临床加阴道镜逻辑回归。训练患者基础分数五折交叉拟合，留出者由源患者拟合。冻结特征经训练患者均值及标准差处理，截断到 ±6。jev_interval.Net 逐帧线性投影到 256 维，再经过 LayerNorm、GELU、Dropout 0.25，注意力头宽 64，值头线性标量。无跨帧归一化或位置更新。每批只前向一次，完整和子集共享随机状态。评价切换 eval。全局 Softmax 分母跨 120 帧，基础分数独立于掩码。认证从特征标准化之后的帧开始，不包含采集时重编码或设备变动。

历史 native_mil、sampling_operator、sampling_extra 的全局标量分支按版本、患者索引和重构 logit 核验。centering 中 V-half 与 V-zero 独立取入。site_budget 的分层分母、上下文网络和 CAP 重投影不使用此证书。sampling_masks、sampling_diagnostics、sampling_stats、sampling_research、sampling_repeat、sampling_amplitude 提供历史采样和统计参照，本轮实际入口见 20。原始帧级响应只在私有区读取。权重可由 logits 重建，完整袋有效掩码全真，位点由第二维给出，概率由最终 logit 计算。临床对照 OCT 置零，其注意力没有解释意义。
