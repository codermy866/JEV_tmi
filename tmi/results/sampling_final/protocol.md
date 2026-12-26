# 分析锁定
五院探索性 LOCO。固定组合不调参。主要族取多模态 FullVar 对 ABMIL、UniformReg、global_matched、random_fullvar、entropy，SI 对 FullVar，KL 空间对 FullVar、identity、shuffled，联合对 FullVar、SI、KL、Exact、UniformReg，另含两项相对 ABMIL 主效应及交互。与各外部实现全列单独校正。中心等权 AUROC，10,000 次院内按标签患者配对重采样，三个种子共享索引。阈值 0.5。预算主要对照为五帧随机抽样额外 NLL。无临床依据设定非劣界值，不作非劣声明。
源侧第一轮每外折按其余四院排序各留一验证，种子17，按院均值 AUROC 排名，平局 NLL。第二轮冻结各折最优 SI 与 KL 参数，29/43 确认。候选不超过 FullVar 不提升为最终模型。跨表征固定方法仅作探索性机制审计。
