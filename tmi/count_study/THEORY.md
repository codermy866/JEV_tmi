# 院内标签与医院间人数分配

## 问题的边界

同一患者内，若所有帧值加常数、注意力不变，则患者分数整体平移。此时中心化敏感度和非空子集对完整集合的 logit 差不动。若这一平移对某一医院的每名患者相同，院内排序也不动。绝对阈值下的分类却可改变。这给出了逻辑反例，不能推出实际医院偏移必由共同平移造成。现有二元交叉熵已经能感知绝对分数。

本实验只检验一个可能的途径。源医院病例构成会影响梯度，模型可能把医院阳性比例作为判别线索。能否限制 OCT 对这部分信息的拟合，同时保留患者间证据？所用分组单位是同一批次中的来源医院。每一项是一名患者，120 帧全量参与该患者的证据聚合。医院分组不具有解剖含义。

## 计数分解

在大小为 $n$ 的训练批次内，设 $I_h$ 为医院 $h$ 的患者集合。每人完整 logit 为 $f_i=b_i+z_i$，其中 $b_i$ 来自交叉拟合的临床和阴道镜基础分数，$z_i$ 为 OCT 分支。令 $Y_i$ 在工作模型下独立且服从 Bernoulli 分布，成功概率为 $\sigma(f_i)$。记医院阳性人数 $K_h$ 的概率质量函数为

$$
p_{fh}(k)=[t^k]\prod_{i\in I_h}\big(\sigma(-f_i)+t\sigma(f_i)\big).
$$

令 $k_h$ 为观测值，$K=\sum_h k_h$。所有损失下文使用和，代码除以 $n$ 后再加原 FullVar 0.1。标准交叉熵 $B$ 满足

$$
B=C-\sum_h\log p_{fh}(k_h),\quad
C=-\sum_h\log P_f(Y_{I_h}=y_{I_h}\mid K_h=k_h).
$$

条件似然 $C$ 在同院整体平移下不变。Drop 只使用 $C$，因此单类组对其没有学习信号。新目标保留 $C$，并把实际人数的负对数似然替换为对分布 $q_h$ 的交叉熵

$$
L=C-\sum_h\sum_jq_h(j)\log p_{fh}(j).
$$

第一版 Anchor 取 $q_h=p_{bh}$。第二版 Total 取

$$
q_h(j)=\frac{p_{bh}(j)p_{b,-h}(K-j)}{\sum_u p_{bh}(u)p_{b,-h}(K-u)}.
$$

这里 $p_{b,-h}$ 是其他医院基础预测的总人数分布。对给定总数时的联合分配分布 $Q_b(\mathbf k\mid K)$，上述计数交叉熵精确等于

$$
-\log P_f(\textstyle\sum_h K_h=K)
+\mathbb E_{Q_b}[-\log P_f(\mathbf K=\mathbf k\mid\textstyle\sum_h K_h=K)].
$$

证明是对每个符合总数的向量使用概率链式法则，然后对 $Q_b$ 求期望。独立工作模型让联合对数概率按医院相加，故只需边缘概率。Total 原样保留总量项。单医院批和全阴性或全阳性批自然退化为原始交叉熵。未对模型增加推理参数。

## 可以验证的性质

给医院内所有分数加 $\delta_h$，令 $A(u)=\log(1+\exp u)$ 和 $\mu_h=\sum_j j q_h(j)$。指数族倾斜给出

$$
\log p_{f+\delta,h}(j)-\log p_{fh}(j)
=j\delta_h-\sum_{i\in I_h}\{A(f_i+\delta_h)-A(f_i)\}.
$$

条件项消去，得到对任何有限平移都精确成立的式子

$$
(L-B)(f+\delta)-(L-B)(f)=\sum_h \delta_h(k_h-\mu_h).
$$

沿医院常数方向，梯度的差为 $k_h-\mu_h$，二阶曲率不变。Total 有 $\sum_h\mu_h=K$，故全批共同平移方向的损失变化与标准交叉熵一致。还可见给所有基础分数加同一常数时，给定总数后这个常数也会消去。分医院不同的偏差仍会传入目标。事实上，当临床分数缺少能够解释真实病变差异的信息时，该方法可能压制具有诊断价值的医院间差异。

这组等式只限制医院内梯度之和。各人的梯度仍会变化，不能声称已经分离了所有院内效应。目标中的组内条件项保持不变，也不保证训练后的院内排序不变。更没有理由由源侧的梯度恒等式推出外院阈值可靠性。

## 数值核验

- 双精度多项式系数用平衡树相乘，树深随批量对数增长。朴素卷积在大小为 n 的组内总计二次量级算术操作，当前实现按组掩码补齐。可行支持的概率若下溢则整次实验须报错，不对可行系数截断。CPU、CUDA 上以小批所有标签向量直接枚举概率，检查梯度、单组和边界值。
- 额外描述性核验使用 R4 历史源侧留院预测。按原种子重新组成批次，计算患者 logit 梯度差，正交分解为各医院组内均值及其残差。这是已有分数上的损失检验，不是新模型的训练轨迹。每个版本共 192 批，跨折反复使用同一患者。Total 组梯度和恒等式最大绝对误差约 5.33e-15，有限平移恒等式误差约 1.07e-14。全批梯度和变化最大为 4.44e-15。
- Total 的梯度差平方和中，组均值分量约占 79.13%，残差约占 20.87%。这是附加的机制检查，不能当作预测改善或真实偏移来源的比例。详见 [identity.csv](../results/count_v1/identity.csv)。

## 方法来源和原创性边界

|已有研究|对本实验的约束|
|---|---|
|[分层条件逻辑回归](https://www.statsmodels.org/stable/generated/statsmodels.discrete.conditional_models.ConditionalLogit.html)|条件化消去组截距已有成熟理论。仅移除组截距无法识别绝对分数。|
|[Shukla 等，NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/79a0c8e7ae8e403e39341ea6b0ba4c21-Abstract-Conference.html)|精确可微计数已有先例。这里有患者标签，问题在于辨别哪部分监督应保留。|
|[Nguyen 等，WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Nguyen_Robust_Learning_via_Conditional_Prevalence_Adjustment_WACV_2024_paper.pdf)|条件患病率调整依赖稳定性假设。这里未获设备或转诊路径标签，无法据此识别混杂原因。|
|[IEEE TMI 的抗标签噪声校准](https://pubmed.ncbi.nlm.nih.gov/38224509/)|标签可靠性和先验漂移均可能影响校准。本项目缺少重复病理裁决，未估计标签噪声。|
|[Navigating prevalence shifts，MedIA 2025](https://pubmed.ncbi.nlm.nih.gov/40020420/)|部署人群比例变化可影响阈值和校准。本实验没有估计目标院阳性率。|
|[Pignet 等，MICCAI 2025](https://papers.miccai.org/miccai-2025/0792-Paper2982.html)|将敏感度迁移与排序分开。文献使用校准样本匹配切片得分分布，本试验不给模型任何目标院校准样本。|
|[Zhao 和 Zhang，ICML 2026](https://proceedings.mlr.press/v306/zhao26bt.html)|类条件分布平衡是替代解释。Weight 是给定来源医院的频率比加权对照，未复现论文完整算法。|

本次检索是相关方法定向核查。值得检验的候选贡献是按临床基础风险重新分配给定总数下的来源医院计数监督及其梯度性质。不能据此声称首创条件似然、计数算法或已解决医院偏移。
