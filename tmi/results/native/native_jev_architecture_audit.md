# JEV 原生接口核查

## 身份及权重

Stage 190 的本地发布包标识为 autotrust/JEV-27B-VL，revision fee8c1d19d60216f8e9bcbb348141c0aa87ee2cc。上游模型卡和 196 的 native.py 指向 Qwen/Qwen3.8-27B，基础 revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0。运行配置为 Qwen3_5ForConditionalGeneration，model_type=qwen3_5。两者分别记录来源声明与实现类，单凭维度不能确定版本。加载 18 分片，文本 64 层，每第四层全注意力，隐藏维 5120。视觉塔深度 27，宽 1152，patch 16，时间 patch 2，空间合并 2×2。独立视觉缓存加载 BF16 视觉模块，含投影共 460730096 参数。原生完整模型使用 NF4 双重量化、BF16 计算。两条路径单独报告。

## 发布的决策适配

实际读取 adapter_vllm 的 802 个张量，共 225689600 个标量。加载器逐项验证键和值。LoRA 秩 32、alpha 64、缩放 2、dropout 0。目标包括语言侧 q/k/v/o_proj、in_proj_qkv、in_proj_z、out_proj、gate/up/down_proj 与 lm_head。无视觉模块键。adapter_parameter_inventory.csv 保留每个张量名称和形状。发布包另有候选校准。模型卡描述决策适配为纯文本训练。未取得基础模型的逐例预训练清单，无法排除全部上游数据重叠，也未找到可独立评估的新增授权队列。

## 输入与重放

20 个图像槽中，前 12 个按 OCT 位点，后 8 个为阴道镜图像，不足用 RGB 128 灰图。原生问题为 CIN2+，沿用 noul 提示，不含额外临床字段。每图 grid=(1,14,14)，原始像素 patch 矩阵 [3920,1536]，塔输出 [3920,1152]，投影后每图 [49,5120]。980 个图像占位符 ID 248056，完整输入长度 1218。attention_mask 全一。保留 image_grid_thw、mm_token_type_ids、input_ids 和 mask，由原模型 compute_3d_position_ids 计算位置，仅以 mm_encoder_outputs 替代像素。

源侧无标签样本的两状态原生重放最大 logit 误差均为 0。trace 中 True 表示关闭适配器。该恒等检查复用同次原生视觉输出，不保证独立 BF16 缓存与 NF4 路径逐元素等价。原生候选位置为最后一个提示词元，false=3721，true=1802。发布分数为 (true logit − false logit − 0.0002394190451)/1.0143134751。对照适配器时另还原未校准差。

## 历史接口边界

196 保存同输入的发布和裸模型双分支决策状态，197 是单帧重读，200 提供源折临床预处理，204 留院 G4 用于历史 B0 一致性，209 保存冻结比较和病理标签来源核查。统一基础风险由 study.inputs 和 structured_base.split 恢复，临床及阴道镜先验与仅图像的原生决策分开报告。历史连续扫描、区间、结构化约束和位点预算研究已探索过这五院，所有新结果仍需独立验证。
