# 跨视觉表征复核

主表征六个基线结果已知，附加复核仅用于检验外推性。三种额外视觉表征沿用历史 observation_sufficiency 的特征、softplus 形式二分类损失和完整参数。每种固定比较 ABMIL、FullVar、Oblique。每种表征每方法均训练 75 个内外折模型，外院 ABMIL 与 FullVar 逐例核对历史输出。五院等权报告 AUROC、源 90% 阈值下的敏感度与特异度、条件中点离散程度。各骨干分别比较 FullVar 与 ABMIL、Oblique 与 FullVar，所有骨干四指标共用一个附加检验族。不得根据骨干排序反选主表征。
