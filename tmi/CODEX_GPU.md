# A6000 实验任务

在实验分支 experiment/spatial-oct-20261221 上工作。先检查 git status、git remote、nvidia-smi、PyTorch CUDA、JEV_DATA_ROOT 和 private_colpo.npy 的病例顺序。保留用户改动和旧结果。禁止提交患者数据、预测、日志和路径清单。记录代码版本与环境。只在 GPU 空闲时启动。工作目录为 tmi。

## 在独立工作分支修改 jev_interval.py

1. 保留原八组和 FullVar 正则，固定 5120 维输入、五中心 LOCO、种子 17/29/43、20 epochs、batch 64、AdamW lr 0.00012 和 weight decay 0.02。仅用源中心拟合预处理与临床加阴道镜先验。核对采集序号、重复帧和位点异常，记录未能确认的项目。
2. 修正 train_shuffle 对照。当前训练使用固定排列而推理使用原顺序。用独立随机数流为每位患者每个位点独立生成排列，按 epoch 更新，保持优化与 dropout 随机流一致。另报训练打乱模型在真实和打乱输入下的性能。保留同模型推理时反转、块打乱、完全打乱。
3. 保留 interval 的长度 2/3/4 最大正向删除影响和 calibrated 的真实峰值减16次随机峰值均值。增加一个等参数的单次随机排列区间头，区别于现有 random_interval 的16次均值。检查重复风险值时参照排列对原顺序不敏感。对比闭式删除和直接重归一化，误差超出浮点容差则停止。
4. 添加源中心内部留一中心验证选阈值，目标敏感度至少 0.90 时取特异度最高点。内部各折重拟合所有可训练部分。若缺少内折缓存，单列阻塞项，仍完成主实验。外部中心只评价锁定阈值，保留0.5结果。random36 的三帧按原索引排序，只能解释为观测顺序，另以原间隔标记不连续窗口。审计三帧时长度4通道置零的影响。
5. 新增断点续跑。按配置、代码哈希、折、种子和模型检查缓存完整性。写入临时文件后原子改名。先做 CPU check 和小批量 CUDA 冒烟测试，确认梯度、有限值和反转不变性。在同一 tmux 会话执行后续阶段，失败时保存原因，禁止静默跳过。

## 执行

在 tmi 目录导出 CUDA_VISIBLE_DEVICES=0,1 和 OMP_NUM_THREADS=4，运行以下命令。使用唯一输出目录，日志仅保存在本地。

```bash
set -euo pipefail
umask 077
run=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
python jev_interval.py check
python -u jev_interval.py pilot --gpus 2 --out private/pilot_$run 2>&1 | tee logs/pilot_$run.log
# 检查所有预期组合、病例对齐、有限值和反转不变性。通过后继续。
python -u jev_interval.py full --gpus 2 --out private/full_$run 2>&1 | tee logs/full_$run.log
```

Pilot 使用五折种子17，只核验流程。新增一组后外折训练为45组和135组，内折阈值拟合另计。不得根据外折表现挑选种子、修改模型或反复调参。

## 输出与判断

- summary.csv、detail.csv、by_center.csv 给出中心等权 AUROC、AUPRC、Brier、敏感度、特异度、翻转率、MAE 和最差中心 AUROC。按中心分别报告。
- paired.csv 主比较为 full120 下 calibrated 减 fullvar。另比较 interval、随机区间、训练打乱、weighted、ABMIL 和纯先验。补充 interval 减随机区间与同模型真实减推理打乱。按中心及类别分层做 2000 次患者配对 bootstrap，种子与扰动重复不作为独立病例。报告差值、95% CI、中心获胜数。
- thresholds.csv 记录阈值来源、各折阈值与外折敏特。robustness.csv 比较反转、块打乱、完全打乱、中心内 OCT 患者置换、随机36帧。单列 OCT-only 和仅先验结果。
- report.md 中文总结每项假设为支持、证据不足或相反，并报告失败项、运行时间、显存峰值和结果路径。若只优于 ABMIL，或正确顺序不优于匹配随机对照，不主张空间创新。禁止将区间影响解释为真实病灶定位。不得生成模拟性能或用旧实验填充缺失结果。
