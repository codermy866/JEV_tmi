# 代码和运行审计

从 f247c43ea4ed7f4a023cca3c619344b1d539dee1 创建独立工作树。原生 8 项由 native_mil.MIL 调用 SamplingHead。训练头保持 Linear、LayerNorm、GELU、Dropout 0.25、注意力与标量分支。native_mil.fit 增加梯度范数检查、缓存版本和私有帧级中间量。sampling_extra 实现配平与协方差对照。sampling_research 复用同一拟合入口，按外折与源院分别调用 structured_base.split。训练时 SI 对 KL 的完整展开图求导，评估时关闭正则和求导，标签不进入权重。site_budget 的 Exact 是位点内精确枚举基线。

运行环境为 Python 3.10.12，PyTorch 2.5.1+cu121，双 RTX A6000，驱动 580.196.07。见 requirements_sampling.txt。需在单独工作树挂载授权缓存、stage 200 折数据、201 vendor 模块及原始路径映射，按 reproduce_sampling.sh 文件头执行。复现训练会重新写入本工作树的结果，勿与历史运行共用输出。外部仓库未打包。

初始 MAMMOTH 导入失败，补接原有依赖后重试。部分 tmux 启动时 private/start 路径缺失，继承环境可用，后补齐启动脚本。首版 ETA 只统计主目录且任务总数有误，中途切换全队列监控。脱敏时间线仅保留设备实测列。跨骨干汇总原先按下划线分割导致 vit_b_16A 解析失败，改用模态、院名与种子界定并重新汇总。无预测改写。

全新训练未复用历史分类预测。记录版本包括基准提交、核心代码、特征与阴道镜文件摘要、划分、标签与任务名称。跨骨干另对输入文件取摘要。此记录不能替代全部上游临床资产的内容寻址。私有断点仅可在原环境、同一数据快照和同一配置内复用。
