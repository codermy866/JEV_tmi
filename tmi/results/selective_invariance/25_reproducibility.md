# 复现说明

基础版本与先验映射见 preregistered_protocol.yaml。Python 3.10、CUDA 12.1、PyTorch 2.5.1、两张 RTX A6000。保留既有工作树，使用新的 tmi 工作目录。私有依赖见前轮 20_reproducibility.md。private/history 和 private/center 沿用历史路径，private/osl 只读指向前一轮缓存。另建 private/ck、private/si、private/logs。复制私有输入的校验清单 private/logs/hash。目录权限仅限当前用户。不要在历史目录执行新注册。无私有输入不能重建患者级结果。

## 执行次序

在 tmi 下以 python -m observation_sufficiency.模块名 执行。先在不同 GPU 运行 gradient_projection 与 conditional_eval，完成后运行 correction_analysis、si_regression、risk_decomposition。清理新目录里的预注册文件副本后仅在全新实验中运行 run_conditional_study 0 register。用两个 tmux 会话分别执行 bash observation_sufficiency/si.sh 0 和 1，同时启动 si_monitor，另两路 bash observation_sufficiency/si_post.sh 0 和 1。训练完成后执行 conditional_stats、si_checks thresholds、si_checks verify、si_scale、si_figures 和 si_release。si_monitor 输出训练清单，08_gradient_conflict.csv 同步另存 gradient_conflict.csv。所有长任务都由 tmux 承载，训练会话独立记录 private/logs/train0 和 train1，private/run.log 记录调度错误。断点为完整拟合，失败的单次训练从起始轮重试。主队列保存每次最终权重和版本，不保存逐批优化器状态。源内已有的 FullVar 和历史基线不重复训练，沿用旧预测而无新增权重。

## 参数与筛选

学习率 0.00012，AdamW，权重衰减 0.02，20 轮，批量 64，种子 17、29、43。每个外折四源院留一，14 个新候选与三个历史锚点先用种子 17 完整训练，按门槛与评分取前八再取前三，同阶段复用已完成的 20 轮。前三与锚点增加两种子。固定分数为 ΔAUROC−0.025×H 相对变化。合格要求 ΔAUROC≥−0.005、ΔNLL≤0.005、Δ稳定假阴性≤0.01、Δ纠错率≥−0.01。M50 在新方法中锁定，M51 包含回退。至少三折新候选合格且评分正才扩展。交叉拟合教师固定种子 17，排除当前学生测试及教师留出院。训练内标准化及临床偏置重新交叉拟合。教师学习方向由标签和响应中心化差的符号决定，学生训练可见源标签，测试不需要。Teacher 输入不含外院协变量拟合信息。

## 方法字典

M00–09 依次为临床阴道镜、单模态 ABMIL、多模态 ABMIL、均匀方差、Weighted、FullVar 0.1、0.5、半中心、敏感度差、Exact。M01 在历史 all 表中仍是单模态，M02 oct 是同一对照。M10 梯度匹配 Exact，11 随机删帧，12 MC 子集，13 正超额，14 停梯度，15 教师损失，16 临床参考，17 CVaR 0.9。M18/19 正负单侧，20 非对称 1:4，21 教师 PDP，22 随机符号，23 双乘子，24 单向梯度投影，25 双向 PCGrad，26 FullVar 加超额，27 FullVar 加约束，28 方向夹权协方差，29 随机权重，30 固定等谱旋转。M31/32 上尾 0.8/0.95，33 方向打乱，34 对角，35 单位，36 精确删除，37 绝对响应，38 等权，39 反向 4:1。41–47 旧未中心化、SI、联合预算、旧锁定、输出 L2、均匀、随机位点 FullVar。48 梯度匹配 MC。50/51 研究和部署。54–57 分别为 1:2、1:8、2:1、8:1。58 单约束，59–61 容差 0、0.001、0.01，其他双约束默认 0.005。62–64 预算 3、8、混合。65–69 超额强度 0.001、0.003、0.01、0.03、0.3。70–73 为注意力、值头、共享、随机更新。74–77 为方差梯度比例 0.025、0.05、0.10、0.20。匹配和记录在第 1、10、20 轮首批更新。其余单因素对照不参与模型筛选。

## 边界和故障

历史软链接首次建立时路径别名错误，修复后重新核验。评估入口首次与训练模块的 run 同名，显式导入别名后复用保存的结果恢复。注册前的训练代码校验值见协议，后补汇总工具不参与优化。GPU 监控从主队列启动约 23 秒后开始，未覆盖历史探针。分组连续指标表中小于 10 条观测的细胞仅在私有区保留，其他结果按完整患者集合计算。细胞保护不影响主表分母。没有上传私有预测或模型。
