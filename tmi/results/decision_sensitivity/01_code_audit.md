# 数据、代码及运行记录

基础分支 experiment/tmi-sampling-final-validation 远端与本地同为 47b569cdc173a80ced58540aa981221ad1b139f1。独立工作树，无原始特征重提取。双 RTX A6000，环境沿用 requirements_sampling.txt。复现需授权的 JEV_DATA_ROOT、JEV_PHYSICAL_CACHE、JEV_OCT_BASE、路径映射、本地 vendor 与 MAMMOTH 依赖，以及 private/history 指向上轮私有快照。private 下链接 projectedA、towerA 等 .npy 和 qwen_bf16_224，另链接 private_colpo.npy。新工作树从 tmi 运行 bash reproduce_decision_sensitivity.sh。静态报告与上次记录仅描述本次实际运行。

native_verify.source 检查 984 个唯一索引、303 阳性、118080 个位点帧槽及两项打包摘要，25 个投影缓存与 75 张裁剪抽查通过。复核 projectedA 和阴道镜摘要。清单一致性不能证明真实扫描间距、方向或设备复扫。没有确认可用的独立复扫配对。历史模型读取对照上轮 manifest 版本和留院索引，有 a、v 的模型在 CPU 双精度重建，允许 5e−5 绝对及 1e−5 相对误差。外部 MIL 仅复用已验证患者分数。未对上游预训练数据成员做独立审计。

每折训练患者估计均值与标准差，裁到 ±6。训练侧临床与阴道镜逻辑回归五折交叉拟合。使用原 structured_base.split 和 jev_interval.Net，训练头 5120→256、注意力 256→64→1、独立实例响应。20 轮，AdamW，64 人，学习率 0.00012，权重衰减 0.02，种子 17、29、43。固定阈值 0.5，ECE 十箱。B 的梯度匹配使用首批全部可训练参数的 L2 范数比，末批记录实际比例。它不能保证整个轨迹中梯度相等。

本轮新增有效拟合 4235。外层 Projected 990，B 源侧 1140，空间确认 90，独立教师 35，其他表征 1620，幅度复核 360。不同作用的拟合不能视作独立患者。D00 初版与 D06 编号冲突被摘要检查拦截，隔离 13 个部分结果后重新编号重跑，未计入。每 60 秒采集整卡状态，早期队列量分阶段修订。监控中的进程栏只对应主训练日志最后一项，其他并行任务以各自私有日志为准。公开表不含 PID、身份及预测。重复运行必须使用相同输入和配置，断点不适用于其他数据快照。
