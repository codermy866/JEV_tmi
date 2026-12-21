import pandas as pd

sheets = [
    (
        "核心结果",
        "matched",
        "双条件停止策略与同预算对照",
        "pooled 为全队列，unique 为去重子集。agreement 是与完整模型的分类一致率，within 是绝对概率误差 ≤ 0.05 的比例。",
    ),
    (
        "配对区间",
        "matched_intervals",
        "双条件减参考方法的 95% 配对区间",
        "none 行为双条件策略本身的区间。按中心和 CIN2 标签分层，在患者级重采样 3,000 次。",
    ),
    (
        "模型比较",
        "comparisons",
        "同预算下的模型比较",
        "12、30、120 帧。差值方向为当前方法减 ABMIL。缩小宽度的 TransMIL 和 RRTMIL 是迁移适配版。",
    ),
    (
        "原假设",
        "at30_and_stop",
        "先验设计与机制消融",
        "预算 30 为固定帧数，−1 为动态停止。CK、clinical、colpo 不读取 OCT。",
    ),
    (
        "策略曲线",
        "summary",
        "预算与模型表现",
        "macro_auc 是五中心等权 AUROC。auc、ap、nll、brier 和 ece 为患者合并指标。",
    ),
    (
        "扩展模型",
        "advanced",
        "两种轻量 MIL 适配版",
        "三次随机种子分别评价后取均值。每折阈值由四个源中心的折外概率估计。",
    ),
    (
        "线性估计",
        "finite_summary",
        "有限总体抽样与线性模型",
        "固定策略的 k 表示总帧数。sequential、constant、pointwise、random_stop 的 k 表示源分位百分数。",
    ),
    (
        "注意力消融",
        "attention",
        "固定 ABMIL 的覆盖与停止消融",
        "k1 至 k10 指每轮 12 帧的轮数。covered 衡量完整 logit 落入经验区间的频率。",
    ),
    (
        "阈值敏感性",
        "thresholds",
        "源中心阈值变化",
        "target 是源折外目标敏感度或固定概率 0.5。表内实际敏感度来自留出中心。",
    ),
    (
        "方差机制",
        "attention_theory",
        "有符号注意力贡献的抽样方差",
        "expected_mse_ratio 是位置均衡相对简单随机抽帧的均值方差比。",
    ),
]
with pd.ExcelWriter("JEV_results.xlsx", engine="xlsxwriter") as writer:
    book = writer.book
    title = book.add_format(
        dict(
            font_size=15,
            bold=True,
            font_color="white",
            bg_color="#163752",
            valign="vcenter",
        )
    )
    desc = book.add_format(
        dict(font_color="#18364B", bg_color="#E7F3F4", valign="vcenter", text_wrap=True)
    )
    head = book.add_format(
        dict(font_color="white", bg_color="#087969", bold=True, valign="vcenter")
    )
    num = book.add_format(dict(num_format="0.00000"))
    rate = book.add_format(dict(num_format="0.00%"))
    for tab, file, label, note in sheets:
        data = pd.read_csv(file + ".csv")
        if file == "matched":
            data = data.sort_values(
                "center",
                key=lambda a: a.map({"pooled": 0, "unique": 1}).fillna(2),
                kind="stable",
            )
        data.to_excel(writer, sheet_name=tab, startrow=4, header=False, index=False)
        ws = writer.sheets[tab]
        ws.hide_gridlines(2)
        ws.set_row(0, 32)
        ws.set_row(1, 38)
        ws.set_row(3, 23)
        ws.merge_range(0, 0, 0, 6, label, title)
        ws.merge_range(1, 0, 1, 6, note, desc)
        for i, k in enumerate(data.columns):
            ws.write(3, i, k, head)
            fmt = None
            if data[k].dtype.kind == "f":
                fmt = (
                    rate
                    if k
                    in [
                        "agreement",
                        "within",
                        "within_005",
                        "sensitivity",
                        "specificity",
                        "flagged",
                        "cin3_sens",
                        "covered",
                    ]
                    else num
                )
            ws.set_column(i, i, max(16, len(k) + 5, 26 if i == 0 else 0), fmt)
        ws.autofilter(3, 0, 3 + len(data), len(data.columns) - 1)
        ws.freeze_panes(4, 2)
        ws.set_zoom(85)
