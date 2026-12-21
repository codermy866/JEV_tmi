# 宫颈 OCT 连续扫描实验

在仓库根目录进入 tmi。依赖见原 README。check 用 CPU 和合成数据，不读取患者数据。真实运行需要设置 JEV_DATA_ROOT，使用原始 stage 196–209 档案。检查 PACKED_FRAME_INDEX 的 frame 序号与原始采集顺序一致，确认无补帧、重复或排序错误。脚本只检查数字索引，无法验证设备元数据。扫描距离用帧间隔表示。

```bash
cd tmi
python spatial.py check
# 已有同一队列按 keys 排序的 private_colpo.npy 时跳过生成
test -f private_colpo.npy || python -c 'from study import colposcopy; colposcopy()'
python spatial.py pilot --gpus 2
# 正式评估
python spatial.py full --gpus 2
```

可单卡用 --gpus 1。独立进程按中心轮分。默认在 private/spatial_pilot 和 private/spatial_full 输出，已有目录会拒绝覆盖。重新运行用 --out private/new_run。保留私有文件在授权服务器。pilot 使用全部五折和种子17，含 ABMIL、swap、adjswap、weighted、shuffled。full 重新执行九组 × 五折 × 17/29/43，每组20轮，batch 64。pilot 供流程核验，若据此调整算法，full 仍为探索性评估。不能称独立确认。

## 如何解释对照

共享冻结的5120维帧特征、256维投影、训练中心标准化和临床加阴道镜逻辑回归先验。仅训练期正则使用顺序，推理时保持排列不变。每帧独立打分，因此评估时可直接在实例分数上重新归一化。

- ABMIL 无约束。variance 对整体分数停止梯度，fullvar 保留梯度。swap 为原全位点内替换，与 fullvar 对照考察归一化分母。
- adjvar 和 adjswap 只比较连续位置，分别省略或保留替换分母。原 swap 包含自身对，邻接版本不含，比较时注意正则尺度。
- weighted 为候选主模型。只连接相邻位置，用冻结标准化特征的余弦距离 d 计算 softmax(-d/tau)，在每个位点的9条边内归一化。tau 是训练中心相邻距离中位数。权重仅表示相对特征相似性，不是组织真值。weightedvar 去掉分母。shuffled 在每个位点内使用同一随机排列，随种子变化，重新计算边权，保留原 tau。
- 所有邻接项均取正反两个方向的平方均值，使用 120 倍影响分数、0.05 系数。无跨位点边。没有监督病灶定位。

## 报告

lag_*.csv 是各折训练患者按标签分层的间隔1–9平均距离。detail.csv 按中心和种子报告。summary.csv 为中心等权均值。建议先看 full120 AUROC，再看 uniform36、random36、gap36、block36 的 AUROC、敏感度和相对完整预测的翻转率。固定阈值0.5。uniform 等间隔保留首尾，random 无放回，gap 删除一个连续区间，block 仅保留一个连续区间。数字为保留总帧数。随机方案每种预算20次，先逐次算指标再平均。

paired.csv 的差值为 weighted 减 ref，按中心及类别分层对患者进行2000次配对重采样，95%百分位区间不含训练重拟合或中心抽样不确定性，未作多重校正。先看 weightedvar、adjswap、shuffled 以判断分母、权重和顺序的独立作用。若主要改善稳定性，需检查敏感度及判别力是否下降。

私有 npz 的 delta 形状为患者数 × 12 × 55，表示完整 logit 减删除区间后 logit。按长度1至10、同长度内按起点升序排列。应在相同长度内比较。idx 为原队列行号。区间只用于解释模型，无病灶标注时不能视作真实定位。
