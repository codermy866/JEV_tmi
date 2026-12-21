# 宫颈 OCT 决策效用实验

基于 89fa5bf。独立入口，旧脚本、缓存与结果不变。目标是估计模块在不同搭配中的平均增益和两两交互。所有方法为当前帧级数据的适配实验。

## 运行

在原来的 Conda 环境中进入 tmi。先核对 JEV_DATA_ROOT、病例顺序、private_colpo.npy、内折缓存与物理卡号。以下示例假定两卡空闲。若仅卡 1 空闲用 CUDA_VISIBLE_DEVICES=1 和 --gpus 1。全部预测保留在服务器。使用独占目录，相同命令可恢复已完成的折和模型。更换输入或依赖后使用新目录。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python jev_factorial.py check
python jev_factorial.py smoke
python -u jev_factorial.py pilot --gpus 2 --out private/factor_pilot
python -u jev_factorial.py full --gpus 2 --out private/factor_full
```

Pilot 仅 seed 17，Full 为 17/29/43。每种子 42 组 × 5 个外折 × (1 个外层训练 + 4 个内层训练)。Pilot 只做流程核查。正式结果不要与 Pilot 重复计数。运行期间用 grep -c '^finished ' 查看日志中的新任务数。单个模式完成后自动生成各表。

## 因素和出处

32 个组合使用 E A L U C 的所有子集，空集 base 与 ABMIL 为相同配置的重复性检查。FullVar 单独比较。以下借鉴思路，均不标成作者原始模型复现。

- E 参考 [MAMMOTH](https://proceedings.iclr.cc/paper_files/paper/2026/hash/87425754bcc35f2bc62ef4a421a772d6-Abstract-Conference.html)，共享投影外增加四个秩 8 的残差专家，按帧路由。uniform 使用相同专家并均匀混合。
- A 参考 [ASMIL](https://proceedings.iclr.cc/paper_files/paper/2026/hash/dea9b4b6f55ae611c54065d6fc750755-Abstract-Conference.html)，归一化 sigmoid 和六帧子集注意力 KL，锚为同次完整读出的停止梯度分布，无独立教师。A 是组合因素。
- L 参考 [MIL-PF](https://papers.miccai.org/miccai-2026/0657-Paper0943.html)，全患者权重与每个位点的高响应帧权重混合。只有整帧特征，不能定位组织区域。
- U 受 [SLICE-MIL](https://papers.miccai.org/miccai-2026/0968-Paper2557.html) 表征消融启发。比较未门控风险与删除某位点后重新归一化的风险，以患者 BCE 改善形成停止梯度辅助目标。输入只有先验、注意力质量、贡献与删除差，推理不读标签。EUCgate 仅保留门控。效用是训练内代理，有自拟合风险，不代表因果效应。
- C 同一帧在完整及每位点随机保留六帧时，分别以帧数乘注意力和风险偏差，匹配两种影响。EUCold 用 FullVar 替代 C，EUCvar 两者并用。空间排列在本模型中无关，shuffle 是负对照。
- fixed 和 adaptive 分别在 base 与 EUC 上测试固定及随先验置信度调整半径的两步 SAM。受 [MASAM](https://proceedings.iclr.cc/paper_files/paper/2026/hash/94ffbc2939e18adac36eedf8d38d1ef3-Abstract-Conference.html) 启发，固定先验不参与梯度。只在这两个背景检查优化器。

## 解读

主比较 EUC 减 fullvar，主指标 full120 中心等权 AUROC。effects.csv 给出五个因素的平均开启减关闭效应和十个两因素的差中差，按其余开关等权平均。另报 random36。paired.csv 含逐模型对照和中心获胜数。区间基于中心和类别内共享的 2000 次患者重采样，不含训练及新中心不确定性，未做多重校正。用 thresholds.csv 查看源中心内部选阈值后各外部中心的敏特，summary.csv 为 0.5 阈值。另查 by_center、detail、audit、robustness。峰值为进程累计峰值。

不得根据外折排名对外宣称最佳组合已验证。检查 EUC 相对 EU、UC、EC 和 EUCgate 的差值，再判断稳定性、专家与效用监督是否有独立价值。复用五中心的结果属于探索性，后续需要锁定候选进行独立确认。
