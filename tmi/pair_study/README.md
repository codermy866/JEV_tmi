# 宫颈 OCT 类别条件位点匹配

[训练前方案](PLAN.md) · [公式与边界](THEORY.md) · [位点复现审计](../results/scan_replication/README.md) · [结果](../results/pair_v1/README.md)

从 tmi 目录运行。CPU 数学测试只需 NumPy、PyTorch 和项目模型定义。真实试验依赖私有环境、原始五院帧表征、阴道镜特征、训练折基线资料与此前审计的三院迁移缓存。公开包不包含患者数据、预测、模型和密钥。训练失败按任务文件原子恢复，版本变更须另用新目录。已有汇总文件复跑时检查一致性。请在空的专用输出目录重建新试验。

```bash
source private/env
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p private/pair_v1/{logs,fits}
python -m pair_study.tests cpu
CUDA_VISIBLE_DEVICES=1 python -m pair_study.tests cuda
CUDA_VISIBLE_DEVICES=0 python -m pair_study.train 0 smoke
python -m pair_study.recheck
bash pair_study/start.sh
# 额外的两个队列只负责相反方向上未执行的原模态任务，可省略。
bash pair_study/assist.sh
tmux new-session -d -s jev_pair_report 'bash pair_study/finish.sh >>private/pair_v1/logs/report 2>&1'
```

主进程 jev_pair_0 和 jev_pair_1 用划分、种子和方法的索引奇偶分配任务。辅助进程反向处理，不更改训练逻辑。主进程遇到已完成任务先验证输入签名、患者索引和有限性。若中断，仅重启退出的进程。另有可选的 balance.py 仅用于本次两卡速度不同、反向辅助进程已释放一张卡后的中段任务调度，无需用它复现。统计入口在共同协议的 384 次拟合后运行三院评估，等待原模态的另 360 次拟合后汇总。监控私有目录下的 logs，检查 verification.ok。以下步骤在拟合与统计后执行。

```bash
python -m pair_study.verify all
CUDA_VISIBLE_DEVICES=1 python -m pair_study.numerical
python -m pair_study.component_ci
for p in common internal external; do python -m pair_study.precision "$p"; done
python -m pair_study.overview
python -m pair_study.figure
```

## 运行说明

- 原有 NVML 库版本与内核驱动补丁号不同，nvidia-smi 无法提供持续利用率。本次以 CUDA 实际前后向、卡号、每任务峰值分配和进程内计时核实执行。gpu_timeline 中的 active_process_seconds 为并发进程训练秒数相加，可能超过每分钟 60 秒，不能当作整卡占用率。eval_or_save_seconds 含多项重放或保存模型的耗时，不能当单病人推理延迟。
- 首次冒烟测试使用了外院清单键名，按源清单修正为 key 后复测通过。辅助队列最初将另一卡的提前完成误判为主进度，改为按卡识别并跳过已完成项。没有改变模型定义、标签或划分。历史审核入口按原逻辑重生成了本地派生子组掩码和完成标志。这里提供单独的只读缓存核对入口，逐人核验计数与掩码，历史结果表和训练特征均保留。
- 原始全局头 1,328,258 个参数，全部配对对照各加 16,448 个参数。训练标签只用于损失，不作为视觉输入。全局临床基线单独算，不占神经网络拟合次数。Off、Swap、Cut 对同一 Exact 冻结权重做干预，沿用原工作点。Rows 和 Diag 则分别重新训练。三院真实 5 页和 10 页亚组在不同人群中，五院同一患者截取五帧属于受控压力测试。分组定义、主终点和非劣界见训练前方案。
- 10,000 次 bootstrap 对应已训练模型的患者重采样，不包含模型重训与医院抽样。各指标先在每个医院每个种子内计算，后对种子、医院等权。AP 用 average precision，ECE 用 10 个等宽区间。校准截距与斜率仅作描述，不用于重标定。Holm 检验族在每个协议内独立处理，其余统计量仅用于解释。敏感度和特异度用源侧锁定的阈值，未在外院重新求 90% 敏感度。
- 附加的冻结分解和求解误差在主训练运行中提出，按探索性报告。solver 比较三个全源模型的源侧矩阵，使用与双精度 DP 相同的目标检查单精度 DP 和均匀排列 Monte Carlo。每批在两类间共享参照排列，Rows 改变归一化定义。该项没有重新训练、增加候选或选择阈值。
