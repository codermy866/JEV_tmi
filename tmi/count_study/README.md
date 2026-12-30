# JEV-TMI 医院人数监督的可证伪性试验

方案见 [PLAN.md](PLAN.md)，推导、反例和文献见 [THEORY.md](THEORY.md)，汇总表在 [results/count_v1](../results/count_v1)。当前工作目录为 tmi。

## 复核顺序

需要原实验受控环境、两个可见 GPU、tmux、基础特征、临床源数据、各折预处理器及上轮私有预测。GitHub 不分发这些输入。数学单测只依赖 Python、PyTorch、NumPy 与 SciPy。训练前先确认 private/count_v1 及 results/count_v1 未被不同实验占用。使用同一目录恢复时会检查缓存签名和原表内容。完成标记是本次任务的本地记录，不能从其他实验复制。所有命令从 tmi 运行。

```bash
source private/env
CUDA_VISIBLE_DEVICES=0 python -m count_study.test
bash count_study/launch.sh inner
tmux new-session -d -s count_v1_next 'bash count_study/advance.sh >>private/count_v1/advance.log 2>&1'
tmux new-session -d -s count_v1_report 'bash count_study/finish.sh >>private/count_v1/report.log 2>&1'
python -m count_study.identity
```

日志和进度标记位于 private/count_v1。若中断，检查对应 log，修复后用 launch.sh inner 或 launch.sh outer 恢复未完成的阶段。只在对应的前序阶段完成后执行 select、outer 和 report。汇总的写入会逐表比对已有内容。程序遇到不同内容即停止，防止覆盖历史。只将已检查的汇总表纳入版本控制。

## 文件和分析单位

- 三院训练、两院分别预测。10 个医院组合 × 3 个种子 × 6 个新目标，共 180 次 inner 拟合，得到 360 份内层留院评价。每个外折的候选筛选只读取该折其余四院的预测。对称折共用训练数据和权重，输出仅取获准的留院切片。历史双向训练日志逐项比对，另做两次整程重放与真实批次冒烟检查。
- 四院训练、单院预测。5 个外院 × 3 个种子 × 6 个新目标，共 90 次 outer 拟合。合计 270 个新拟合，不计入重放、历史对照及后处理。训练中保留原始临床偏置和优化器。每个组合中一名患者只出现一次。inner_fits 和 outer_fits 的 elapsed 为秒，peak 为分配的 GPU 显存峰值 MiB。共享卡环境下耗时仅作记录。
- inner 和 locked 记录源侧选择。summary 和 centers 分别先按种子和按医院等权汇总。sensitivity、specificity、f1 用零 logit 固定阈值。se、sp、worst_se、worst_sp 用源侧阈值。raw_oct_sd 是校准前的分支标准差。mid 是全分数的类平衡中点，gap 是阳性均值减阴性均值。ci 里的 mid_sd 先在每个种子内求五院总体标准差再平均。跨折模型不同，另用 held_pairs 和 mechanism 比较相同拟合在两个留出医院的表现。
- paired 以 method 减 ref。效应量区间为逐项双侧百分位区间，holm 在指定比较族内校正。descriptive 列为补充检查。校准组在每次抽样中重拟合斜率和截距，校准后同步变换阈值。正斜率保持排序、敏感度和特异度。校准组只报告考虑重拟合的概率损失，以及不受单调变换影响的排序、源侧工作点区间。源侧模型选择不随重采样重新训练。
- 共享病人和共同训练集会带来相关性。固定模型的区间不包含重新采集、重新训练、模型选择和新医院抽样的不确定性。既有五中心的历史结果已知。所有结果限于探索。

## 完成后核验

```bash
test -e private/count_v1/report.ok
python -m count_study.eligibility
python -m count_study.scale
python -m count_study.gates
python -m count_study.plot
```

eligibility 仅读取历史审计和匿名键计数。scale 是看到两院分数间隔改变后新增的描述性反例检查，不用于修改候选。各医院对和种子内，分别求两院两类四个层的分数方差的平均值再开方，作为共同尺度。norm_abs 是绝对中点差除以该尺度，norm_gap 是两院类间差均值除以该尺度。两者在对整对患者做相同正仿射变换时不变。gap_matched_abs 另用单个比例匹配各方法的总体平均类间差至 Total 水平，只用于诊断。location_decomposition 按中点差的平方展开全分数、OCT、基础项和交叉项，交叉项为两分量有符号差乘积均值的两倍。

gates 复核策略、预设门槛和汇总表字段，保留未通过项。通过任何单项都不构成独立临床证据。plot 只读取脱敏表，使用 Matplotlib 和 Noto CJK 字体。拟合的原始时长和硬件编号仅供工作量审计。

外层汇总后执行 `python -m count_study.influence` 可生成 center_influence 和 outer_variance，再运行 gates 复核。前者固定原有预测，只计算五院均值对各院的依赖，不做重新训练或删院选择。后者按种子展开院间类平衡中点的总体方差，cross_term 等于两倍协方差。它和同一个模型下的医院对均方差计算单位不同。二者均为事后诊断，不增加成功判据。
