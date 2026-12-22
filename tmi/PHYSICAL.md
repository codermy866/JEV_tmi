# 连续扫描物理证据实验

在独立 worktree 的 tmi 下运行。历史代码与本轮分开。使用能访问 stage 196–209、模型包和原图的本地环境，设置 JEV_DATA_ROOT、JEV_TIFF_ROOT、JEV_OLD_PREFIX、JEV_NEW_PREFIX，后两个变量将归档路径前缀映射到当前挂载点。若路径不变可均设为 /。可设置 JEV_REFERENCE_COLPO 与原有阴道镜缓存进行逐值比较。运行使用 Python 3.10、PyTorch 2.5.1+cu121、Transformers 5.8.0、safetensors、Pillow、SciPy、NumPy、pandas、scikit-learn 和 joblib。检查两张卡空闲和磁盘余量后执行

```bash
tmux new-session -d -s octphysical 'bash phys_run.sh'
```

脚本会继承启动环境，已有 tmux 服务时请在会话命令中显式加载自己的私有环境。脚本为复现实验重新安排并发顺序。日志位于 private/run_*.log，汇总在 private/aggregate。若中断，检查日志、当前任务与缓存完整性后在同一 worktree 重启。患者像素、区域、全局与局部训练按文件续跑。仅限同一数据、配置和版本。更改环境或数据请新建工作区。不要公开 private 目录、private_colpo.npy、图像或原始日志。

## 读表

- audit_local.py 检查历史索引，phys_read.py 重读 PNG，phys_tiff.py 只检验抽样栈前十页。phys_surface.py 保存逐帧置信度和失败位。phys_crop.py 不使用病理标签，每中心随机 32 人、每人随机一个位点。phys_audit.py 和 phys_support.py 计算结构代理指标，两个配对表以患者为单位在中心内重采样，中心等权。
- phys_tokens.py 加载冻结视觉塔。每帧 49 个合并后特征经固定高斯矩阵降到 128 维。phys_local.py 从网格双线性取 4×4 点。global128 对原有整帧特征用同一随机投影。tokenmean 平均 49 个 token。attention 使用 16 个无位置偏置的点。fixed 加位置偏置，aligned 再引入估计的表面坐标。局部分类器与原版全局网络容量不同，请同时报告 global128 对照。
- identity 近似限制在同网格，neighbor 双向邻接，randomscan 站点内固定随机顺序，randomregion 打乱目标区域，reverse 反序，vision 仅视觉，position 仅位置，depth 视觉与相对纵坐标，fixedmatch 不做深度对齐。各匹配对照共享相同架构。像素代理只看前向，随机区域使用独立随机流。support_effects 的系数平均三个种子，其余区域统计仅取 17。
- phys_global.py 复用 jev_interval.py 的 Scan。interval0 和 calibrated0 去除 FullVar，fv01、fullvar、fv50 强度依次为 0.01、0.1、0.5。weighted 沿用原精确替换惩罚。phys_mechanism.py 中 bce 和 reg 为批均值，梯度取每轮首批共享参数，未施加惩罚的余弦留空。影响按患者标签分层，within 和 between 基于缩放贡献，abs 系列为删除一帧的绝对变化。复制实验只针对以加权平均输出风险的模型，peak 按绝对删除影响选择，uniform 每种重复数取 20 次均值。changed 为发生非零变化的人数均值。
- phys_eval.py 的 prior 为临床和阴道镜的源中心逻辑回归。外层每次留一中心，内层四折按中心留出。先按内层中心和种子等权 AUROC 分别选全局和局部，再从 0、0.25、0.5、0.75、1 选局部概率权重。局部候选不含 global128、反序和两个随机对照。selection 记录每折选择。没有跨外层选统一最优超参。阈值按方法、外折和种子，以内层合并预测达到 90% 敏感度的最高阈值固定。external_sens 和 external_spec 是迁移后的实际值。
- summary 为三种子均值再五中心等权，worst_auc 取中心均值的最小值。ap 为 average precision，sens、spec、翻转率取 0.5，ECE 用十个等宽箱，seed_sd 为患者预测跨种子的标准差均值。timing 是外层训练到测试预测的墙钟时间，含诊断监测，不含编码、匹配预计算和数据加载，不能作为端到端延迟。
- paired 中 delta 为前者减后者。患者按中心与标签分层配对 Bootstrap 2000 次，种子共享抽样，百分位 95% 区间。对打乱区间的预测先平均各置换的 AUROC。未对多重比较校正，区间不含重新训练或新医院的抽样不确定性。prior_contrast 记录各中心相对基础模型的改变。phys_verify.py 独立复算外层 AUROC 并核对全部切分和基础风险。
