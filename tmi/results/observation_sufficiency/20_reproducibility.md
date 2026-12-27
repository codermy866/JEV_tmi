# 本地复现顺序

在 tmi 下运行。Python 3.10，PyTorch 2.5.1 CUDA 12.1，双 RTX A6000。配置 JEV_DATA_ROOT、JEV_OCT_BASE、JEV_PHYSICAL_CACHE 和已有 Python 环境，限制 BLAS 和 OpenMP 为单线程。私有输入包括 stage 200 折文件、private_colpo.npy、private 中 projectedA、towerA、mirageB、visionfmB、dinov2B 的 npy、JEV 原始 frame_hidden、history 对应历史采样目录、center 对应中心化 ds。新工作目录应创建 private/osl、private/logs 和本结果目录。使用 sha256sum private/projectedA.npy private_colpo.npy 生成 private/logs/hash。不要在不同配置间共用私有缓存。输出目录需单独备份，重新运行会更新同一轮汇总。

按以下顺序在有授权的环境执行。长任务各自使用 tmux，环境由本地启动配置注入。两路 worker 分别传 0 和 1，post 同理。断点为已完成的单次拟合，未完成的训练从该次第一轮恢复。载入时比对训练输入版本和索引。评估缓存以方法、模态、表征、种子和次数命名，修改协议时必须使用新目录。

```bash
python -m observation_sufficiency.register
python -m observation_sufficiency.tests
python -m observation_sufficiency.evaluate
python -m observation_sufficiency.compare_mc
python -m observation_sufficiency.coco
python -m observation_sufficiency.monitor &
for i in 0 1
do
  bash observation_sufficiency/worker.sh "$i" &
  bash observation_sufficiency/post.sh "$i" &
done
bash observation_sufficiency/oct.sh &
wait
python -m observation_sufficiency.private_views
bash observation_sufficiency/finalize.sh
python -m observation_sufficiency.export
python -m observation_sufficiency.figures
```

主实验统一 20 轮，batch 64，AdamW，学习率 0.00012，权重衰减 0.02。训练时间列为训练循环计时，start/end 包含额外评估，显存为 PyTorch 已分配峰值 MiB。监测从训练开始后约一分钟启动，中间因独立 CAP 缓存没有 version 字段重启一次，修正为分开统计。监测间隔约一分钟，不能还原瞬时负载。CAP 单列 coco_adaptation.csv。日志、患者级响应和预测留在本地。外部数据未进入本轮拟合。

## 方法索引

M00 基础分数，01 OCT ABMIL，02 多模态 ABMIL，03 均匀，04 均匀加方差，05 Weighted，06/07 FullVar 0.1/0.5，08 半中心化，09 随机分组 FullVar，10 相邻敏感度差分，11 全局 Jacobian。M12 随机半采样，13/14 分别为 16 次随机均值/最坏 BCE，15 删最高注意力，16 按有符号导数删帧。17 固定五帧，18 多预算 BCE，19 sigmoid，20 hinge，21 超额损失。22/23/24 对应 17/18/19 加 FullVar，25 每批随机分组，26 全局预算，27 随机半采样加 FullVar。28/29 峰值及前五质量，30 完整间隔 hinge，31 熵，32 平滑，33 SI，34 历史 L2，35 注意力温度，36 当前 L2，37 OCT 辅助 BCE，38 四次随机最坏，39 未中心化，40 内层选择，42 固定随机分组。50–52 仅作内层筛选。M01 在汇总中归入历史 all 表，实际仅使用 OCT。M00 的注意力指标为占位常量，不用于机制解释。

## 运行记录与限制

初次合成测试定位了预算广播维度问题，修正后重跑通过再训练。监测程序初版把 CAP 文件误读为训练清单，已修复并重新扫描。初次幅度诊断读取了不具备本轮训练标准差的历史 M07 路径，改为只对可核验源侧尺度的模型做幅度匹配。M02 和 M07 仍报告原始、去除及置乱结果。所有故障都在本地日志保留。failed_jobs 只记录 worker 训练失败。历史初筛表 historical_review 不含后补 M39，最终以 summary 为准。私有视图使用归一化前的有效 logits，均匀模型为零分数。若只做公开复核，无须读取私有视图。

M40 的五个外折各自从源侧选择，参数见 locks。跨骨干复用这些锁，故 M40 不表示每个骨干重新搜索的最优。跨骨干 M23 是固定联合参照，部分外折与 M40 相同，不能当成独立的第二个获胜者。初始梯度只作监控，没有执行全网格和逐模型等梯度重标定。MC 对照训练是固定次数，时间配对只在求解器评测中完成。受限于数据结构未实现官方 StableMIL 或独立外部验证。
