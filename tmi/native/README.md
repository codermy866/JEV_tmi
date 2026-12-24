# 复现实验

从 tmi 执行 native/reproduce.sh，保留仓库原有 reproduce.sh。使用 196–209 原始授权环境变量、原始 private_colpo.npy、private/lit/MAMMOTH/src、201 vendor、physical 的 pixels 缓存及私有权重目录。新运行应使用独立工作树。原生推理依赖 190 的 Python 3.11 运行库，选择 NATIVE_PYTHON 指向匹配解释器。其余命令使用原结构化研究环境。官方源代码放入 private/{MIRAGE,VisionFM,dinov2}，MIRAGE 使用 hf/mirage_hf.py。官方 PyTorch 权重文件由 native_backbones.py 中的枚举指定。原生源代码提交和预处理记录见文献矩阵及 backbone_preprocessing.csv。

分别执行 audit、tower、vision。mil 只需要既有冻结重读特征。backbone 后跟特征名列表，report 自动汇总完整面板，需提供 private/gpu.csv 的监控记录。先运行 replay，再运行 pilot，bare 独立运行。原生筛查必须等需用的重放文件已写完。每个阶段可在 tmux 中以 CUDA_VISIBLE_DEVICES 指定空闲显卡。断点复用仅限完全相同的代码、权重和输入。不要将 private、环境、原始日志或预测文件提交至仓库。

固定比较的分类头每个条件 5 院 × 3 种子。新增任务只生成独立输出。native_external.py 的 ACMIL 为 Reimplemented，保留 5 分支、前 10 随机遮盖 6 项和分支多样性。RRTMIL、DGRMIL 为 Adapted。RRTMIL 将原固定 512 的输入投影改成 256。DGRMIL 使用作者模块和 5 个病变原型，按小批更新两类中心，第 11 轮起加入多样性和三元组项。三项另列探索性统计族。不能将这些配置称为原作者最优版本。
