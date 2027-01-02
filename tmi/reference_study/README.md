# OCT 患者内共同分量检验

[训练前判据](PLAN.md) · [汇总研究报告](../results/reference_v1/README.md)

从 tmi 运行，依赖原授权环境、五院原始帧和视觉缓存、襄阳 TIFF、冻结编码器、前轮 pair_v1 基线预测、三院 transport_v1 映射和校验记录。公开仓库只包含代码和汇总。以下是从专用空目录运行的入口。子任务按文件恢复，若变更数据或训练定义，应换新目录并更新路径。

```bash
umask 077
mkdir -p private/reference_v1
bash reference_study/start.sh 0 model
tmux new-session -d -s ref_pixels 'bash reference_study/start.sh 0 pixels >>private/reference_v1/pixels.log 2>&1'
bash reference_study/launch.sh
tmux new-session -d -s ref_encode40 'bash reference_study/start.sh 1 encode >>private/reference_v1/encode40.log 2>&1'
tmux new-session -d -s jev_ref_finish 'bash reference_study/finish.sh >>private/reference_v1/finish.log 2>&1'
```

两名训练进程执行互斥的训练集组合，先检查 CPU 恒等式和六组真实小批量梯度，按每个训练集、种子、方法原子落盘。训练签名包含方案、训练代码、输入、标签、中心、训练索引与临床预测。进入外院推理前由 report.py 重新核对全部任务及源折。evaluate.py 检查注册记录、患者交集、像素哈希索引、页序与特征映射。finish.sh 先运行源院统计，随后运行迁移和配对干预。中断后在同一输入和代码下重启退出的进程。各阶段日志和患者级文件只留在 private/reference_v1。

## 计算过程

对训练集逐维标准化后的特征向量，令患者共有 N 帧，第 s 位点有 n_s 帧，C 为整人帧均值，M_s 为该位点均值。定义 B_s=M_s−C，W_st=x_st−M_s。以帧数为权重的三个分量在帧索引空间互相正交。对任何加到全部帧的同一向量 u，x_st+u 的 B 和 W 与原来相同。该恒等式在固定训练统计量下成立，无法保证消除乘性变化、局部变化或非线性编码造成的变化。

| 输入 | 投影前的表达式 |
| --- | --- |
| FullVar | C + B + W |
| Center | B + W |
| Shared | C |
| Within | W |
| LeaveSite | W + N/(N−n_s) B |
| Fake | 同一公式，先在患者内部重排，再按原组大小分组，最后恢复顺序 |

所有方法在上述变换之后截断至 ±6，随后复用相同的任务投影、注意力和损失。源队列每个位点等长，LeaveSite 等于将 B 放大到 12/11。此比较只能检验这一个固定幅度下的真实分组价值。不能据此排除所有空间机制。仅一个位点时没有补集，使用 Center。Fake 同一种子、同长度使用同一随机排列。网络本身没有接收医院编号。

## 配对干预与技术记录

襄阳 TIFF 的部分文件在第十页后读取总页数时会触发缺少尺寸的错误。仅逐页读取与 PNG 对应的前十页，不推定设备总页数。按每帧原 PNG 预处理后的像素哈希校验缓存。两种输入执行相同的 RGB 双线性缩放、中心裁剪和 BF16 编码。不在配对验证中重新选页或重排页序。

初次配对重编码在只有 20 张图的尾批出现 PNG 缓存最大差 0.01275253，程序按原误差限退出。保留失败目录和日志。复跑将两种输入统一按历史 40 帧批量执行，不足部分以末帧填充，仅取真实条目的视觉表征。补齐条目不参与患者汇总、训练或指标。正式表来自重新编码且逐帧通过原检查的 encoded40。此修正只涉及配对测试，不改源训练或既有外院输入。

固定襄阳留出模型，令 D 为逐帧标准化后的 TIFF 减 PNG，未配对处为零。分别输入原始 x、x+D、x+mean(D)、x+D−mean(D)。后两项仅为数值干预。共同平移能量占比为 N‖mean(D)‖²/Σ‖D_i‖²，在非零差异时介于 0 和 1。每个种子以配对患者原 OCT logit 的标准差归一化平均绝对变化，按标签分层重采样时重新计算分母。概率变化、翻转和损失变化使用同一临床项和冻结的源阈值。公开表不含病例或单帧定位信息。

统计完成后可单独检查汇总表和重建概览图。检查脚本会同时读取上一轮公开的两张汇总表。

```bash
python -m reference_study.verify
python -m reference_study.figure
```
