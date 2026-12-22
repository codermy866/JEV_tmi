# 宫颈 OCT 位点内有限采样实验

代码基线 aa5878696261a26d40df12b0c0f162a7a7a7b8d7。该目录新增实验程序，没有新增真实训练结果。

## 研究问题

历史 FullVar 0.1 有效帧数约 114.66/120。先检验均匀平均加位点内方差能否解释其表现。在十堰，FullVar 0.1 相对先验的 NLL 增加约 0.0342。跨中心平均改善可能掩盖个别中心退步。这些均是探索性发现。

## 固定协议

1. 复用 structured_base 的五中心、交叉拟合基础分数 b、冻结表征和 20 轮训练。三个种子 17/29/43，所有模型共用同一数据划分。患者分数为 b+αz。FullVar 0.1 是主参照，另有 FullVar 0.5、Weighted、ABMIL。
2. 每个位点独立从 10 帧无放回均匀抽 5 帧。位点内 softmax 加权得到子集分数 U_s，12 个位点等权。全帧位点分数为 z_s。令 d_s=E(U_s)-z_s。抽样分数和完整分数间均方差为 mean(d_s)^2 + sum Var(U_s)/144。在 252 个子集上直接计算两个矩。无需枚举 252 的 12 次方种组合。独立性只针对人为抽样操作，未假设组织独立。给定当前前向的帧分数与注意力，公式精确。
3. 训练损失为 BCE(b+z,y) + 0.1×108×均方差。均匀注意力下单个位点子集均值的方差为该位点总体方差的 1/9。系数 108 将正则恢复到原始平均位点方差尺度。uniform、uniform_reg、site、mc、regroup、exact 分别检验均匀平均、均匀平均加位点方差、仅分层注意力、每患者单次蒙特卡洛、固定随机分组、精确矩。MC 与精确方法期望目标相同。只在优于简单对照时讨论性能贡献。
4. 内层四个留院预测上单独求 α。raw 固定 1，avg 最小化中心等权 NLL，guard 最小化相对先验 NLL 差的均值和最大值各半，后两者限制到 [0,2]。matched 仅按内层各院的 OCT 分数标准差最小二乘匹配 FullVar 0.1。α=0 表示退回先验。检查外折实际 oct_sd，不能假定幅度已完全匹配。guard 只作用于校准层，不保证目标院无损。
5. 每个模型 20 个内折和 5 个外折，合计 750 次拟合。固定对照全部报告，不用外层选择模型。测试包含两种隔帧起点、各位点同步删除连续三帧、32 组独立半采样。half_nll 是半采样平均 NLL。翻转率使用 0.5 阈值，relative 是扰动 RMS 除以完整 OCT 分数标准差。人工缺帧无法替代真实复扫。模型仍使用 120 帧推理，不宣称采集提速。
6. 2000 次中心内按标签配对患者重采样，跨种子共用权重，12 个预定差异做 Holm 校正。仅反映现有五院内患者不确定性。评估候选 1 时要求 exact_matched 在 half_nll 上优于 FullVar 及简单对照，查看原始 AUROC 和最差中心，不能以不显著证明非劣。候选 2 比较 guard 与 avg，检查 NLL、各中心 excess、最差中心及 α 退化。没有稳定收益就退回 FullVar。独立外部数据另行确认。

## 执行

在原服务器已激活的 structured 环境、原 tmi 工作目录中运行。需正确挂载 JEV_DATA_ROOT、JEV_PHYSICAL_CACHE、JEV_OCT_BASE 以及 private_colpo.npy。使用空闲的 0、1 卡。保持原数据缓存不变。无需 MAMMOTH 或重新运行 27B。仅提取本分支的新增脚本，不切换旧工作区。

    git fetch origin experiment/site-budget-jev
    git -C "$(git rev-parse --show-toplevel)" archive FETCH_HEAD -- tmi/site_budget.py tmi/site_smoke.py tmi/run_site_budget.sh | tar -x --strip-components=1
    python site_smoke.py
    tmux new-session -d -s site_budget_v1 'bash run_site_budget.sh'

若原目录不是 git 仓库，在仓库根目录 git archive 并将这三个文件提取至原 tmi 工作目录。复用相同输入可直接重新运行，检查 private/site_budget_v1/run.log 及 results/site_budget_v1/COMPLETE。代码及输入改变时使用新目录。所有 .npz、日志、manifest 和模型缓存仅本地保留。公开前检查汇总表。CPU 合成测试使用临时目录，不能作为患者实验结果。

## 相关研究

- ASMIL, ICLR 2026，训练中的注意力稳定性 https://proceedings.iclr.cc/paper_files/paper/2026/hash/dea9b4b6f55ae611c54065d6fc750755-Abstract-Conference.html
- DTFD-MIL, CVPR 2022，伪包与双层特征蒸馏 https://openaccess.thecvf.com/content/CVPR2022/papers/Zhang_DTFD-MIL_Double-Tier_Feature_Distillation_Multiple_Instance_Learning_for_Histopathology_Whole_CVPR_2022_paper.pdf
- DoReMi, NeurIPS 2023，相对参考模型的超额损失 https://proceedings.neurips.cc/paper_files/paper/2023/hash/dcba6be91359358c2355cd920da3fcbd-Abstract-Conference.html

这些工作提供设计启发。分层抽样方差与一维凸优化均为已有数学工具，未完成首创性证明。
