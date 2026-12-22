# 原创性与实现审计

本轮查阅原论文、可访问的会议记录、预印本和公开实现。以下公式是与项目比较的简化形式。检索范围不能证明全球首创，预印本不作为已通过同行评议的依据。

## MIL 与注意力

- [Shao 等，ICLR 2026，MAMMOTH](https://arxiv.org/abs/2603.22198) 将线性适配换为多头槽路由与低秩专家。直接调用[作者代码](https://github.com/mahmoodlab/MAMMOTH/tree/aeeaffcd12500ed8dddec67665a33eb129c9ed84)，8 专家、3 槽、4 头，输出重新分派至实例，维持 120 帧及相同池化器。匹配 MLP 隐层宽 245。该模型的实例依赖整袋，故没有对它套用固定实例删除恒等式。
- [ASMIL，ICLR 2026](https://guang000.github.io/ASMIL-Project-Page/) 使用锚模型、归一化 sigmoid 和随机丢弃。核查[作者训练脚本](https://github.com/Linfeng-Ye/ASMIL/blob/5d062271e1626b27a955c309d10add902311865c/Step3_WSI_classification_ASMIL.py)。本实验为 adapted，保留 EMA 注意力蒸馏 −mean(w_teacher log w)，统一为项目 softmax，使用 0.999 EMA，不复制代码中仅 NaN 时更新的条件。未完整复现锚分布与随机丢弃。
- [CAR-MIL，预印本](https://arxiv.org/abs/2609.08419) 以接近事实注意力的反事实分支研究预测改变。[Sapkota 等的分布鲁棒深核 MIL](https://proceedings.mlr.press/v130/sapkota21a.html) 涉及分布不确定性。本项目只研究给定位点内的注意力 logit 导数及有限删帧。这个导数不是训练样本影响函数。

## 方向与采集

- [Dao 等，ICML 2019](https://proceedings.mlr.press/v97/dao19b.html) 给出增强的特征平均与方差正则解释。[Shortcut Invariance，预印本](https://arxiv.org/abs/2511.19525) 使用目标方向的 Jacobian 约束。局部二次型 gᵀΣg 已有明确先例，能检验的新增部分是对宫颈位点中心化后，真实预处理差向量的特征方向是否比同谱旋转更有用。
- [MICCAI 2024 宫颈 OCT 先验激活图](https://papers.miccai.org/miccai-2024/616-Paper1307.html) 利用分割和框构造引导图。论文链接的[仓库](https://github.com/ssea-lab/AMGuided_Cervical_OCT_Classification) 本次不能匿名拉取，本队列也没有同等局部标注，未作复现。[采集元数据监督 MRI 研究](https://arxiv.org/abs/2607.11295) 与 [OCT 空间相关研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC13372379/) 提示需要区分采集变化和组织相关。这里没有物理间距及散斑标定。整图缩放与等比填充只提供显示方式差异的代理。
- [MASAM，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/94ffbc2939e18adac36eedf8d38d1ef3-Abstract-Conference.html) 自适应控制各模态参数邻域的锐度，核查[实现](https://github.com/Orange2107/MASAM-Multimodal-Adaptive-SAM/tree/713f9314bce94e70794d140ba3e3f0e93e84c3a7)。本研究冻结视觉编码器，在注意力坐标中刻画局部扰动，未做参数 SAM。

## 条件判别与排序

- [Modality Competition，ICML 2022](https://proceedings.mlr.press/v162/huang22e.html) 给出特定假设下的竞争机制；[ReconBoost，ICML 2024](https://proceedings.mlr.press/v235/hua24a.html) 交替优化不同模态。根据[作者实现](https://github.com/huacong/ReconBoost/blob/71b0cbcea66aeb195932215cdd1265953106eb95/train.py)采用 adapted 二分类残差分支，联合 BCE 加 (1−p_b(y))BCE(r,y)，没有反复更新冻结先验。参照[多模态医学数据贡献分析](https://github.com/ChristianGappGit/MC_MMD)区分模态贡献和单纯模型性能。经验 NLL 差不能等同条件互信息。
- [协变量校正 ROC](https://pmc.ncbi.nlm.nih.gov/articles/PMC3371718/) 对指定协变量条件下的分类性能建模。高斯核按风险差加权并不等价于完整协变量校正 ROC。本轮比较的是训练配对目标和外部近风险患者的排序。
- [Yuan 等，ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Yuan_Large-Scale_Robust_Deep_AUC_Maximization_A_New_Surrogate_Loss_and_ICCV_2021_paper.pdf) 研究带间隔的 AUC 代理。[AdAUC，ICML 2022](https://proceedings.mlr.press/v162/hou22b.html) 和[作者代码](https://github.com/statusrank/AUC-Oriented-Adversarial-Training)研究对抗性 AUC。[APR](https://arxiv.org/abs/1808.03908) 和[对抗二部排序泛化界](https://www.sciencedirect.com/science/article/pii/S0885064X2500069X)已有鲁棒成对训练先例。本项目候选差异是结合交叉拟合先验与位点投影椭球的局部支持函数。只有独立方向与条件任务都成立时才有理由扩大联合方法实验。
