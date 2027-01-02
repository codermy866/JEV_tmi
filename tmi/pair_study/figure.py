"""Draw public aggregates only, with no access to patient files."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

D=Path("results/pair_v1")
navy="#102C42"
teal="#006F69"
rust="#BB502F"
blue="#386EA1"
grey="#64798A"
line="#DAE4E7"


def panel(ax,letter,title,subtitle):
    ax.text(0,1.20,letter+"   "+title,color=navy,weight="bold",fontsize=13,transform=ax.transAxes)
    ax.text(0,1.10,subtitle,color=grey,fontsize=10,transform=ax.transAxes)
    ax.axvline(0,color="#91A0A9",lw=1.1,ls="--")
    ax.tick_params(length=0,pad=6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.grid(axis="x",color=line,lw=.65)
    ax.set_axisbelow(True)


def render():
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","DejaVu Sans"],"font.size":10,
        "text.color":navy,"xtick.color":grey,"ytick.color":navy,"axes.unicode_minus":False,
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "axes.spines.bottom":False,"axes.labelcolor":grey,"figure.facecolor":"white"})
    fig,axs=plt.subplots(1,3,figsize=(16.8,6.6),gridspec_kw=dict(width_ratios=[1.15,1,1.1]))
    fig.subplots_adjust(top=.64,bottom=.21,left=.088,right=.97,wspace=.57)
    fig.text(.028,.925,"宫颈 OCT   /   真实位点对应能否改善患者判别？",fontsize=21,weight="bold")
    fig.text(.028,.861,"5 院留一     984 人      ·      3 院历史迁移     972 人      ·      3 个种子      ·      10,000 次分层配对重采样",color=grey,fontsize=11.5)
    paired=pd.read_csv(D/"paired.csv")
    sel=paired[(paired.protocol=="common")&(paired.metric=="auc")].set_index("ref")
    ax=axs[0]
    panel(ax,"A","五院共同输入","精确双射减对照，AUROC 差值及 95% 区间")
    labels={"FullVar":"原始全局模型","Shuffle":"随机对应","Marginal":"按分数排序","Plain":"单一匹配",
            "Rows":"独立行列归一化","Diag":"只读对角差","Blocks":"连续分块"}
    for i,key in enumerate(labels):
        row=sel.loc[key]
        color=teal if i<4 else blue
        ax.plot([row.low,row.high],[i,i],lw=2,color=color)
        ax.scatter(row["diff"],i,s=48,color=color,zorder=3,edgecolors="white")
    ax.axhline(3.5,color=line,lw=.9)
    ax.set_yticks(np.arange(len(labels)),list(labels.values()))
    ax.set_ylim(len(labels)-.45,-.55)
    ax.set_xlabel("正值有利于精确双射",labelpad=10)
    ax=axs[1]
    panel(ax,"B","固定同一组网络权重","原始配对减干预，AUROC 差值及 95% 区间")
    keys=["Off","Swap","Cut"]
    for u,(name,col) in enumerate([("common",teal),("external",rust)]):
        sub=paired[(paired.protocol==name)&(paired.metric=="auc")].set_index("ref")
        for i,key in enumerate(keys):
            row=sub.loc[key]
            y=i-.11+u*.22
            ax.plot([row.low,row.high],[y,y],color=col,lw=2)
            ax.scatter(row["diff"],y,color=col,s=44,zorder=3,edgecolors="white",
                       label=("五院" if u==0 else "三院") if i==0 else None)
    ax.set_yticks(range(3),["关闭增量","打乱对应","改为分块"])
    ax.set_ylim(2.5,-.65)
    ax.legend(frameon=False,loc="upper center",ncol=2,fontsize=9,handletextpad=.15)
    ax.set_xlabel("正值有利于真实对应",labelpad=10)
    ax=axs[2]
    panel(ax,"C","加入 OCT 的逐院增量","精确双射减仅临床，NLL 差值")
    names={"enshi":"恩施","jingzhou":"荆州","shiyan":"十堰","wuhan":"武汉","xiangyang":"襄阳",
           "huaxi":"华西","liaoning":"辽宁","zhengda":"郑大"}
    sub=pd.read_csv(D/"increment_over_clinical.csv").query(
        "method=='Exact' and protocol!='internal'").set_index("center").loc[list(names)]
    vals=sub.nll.to_numpy()
    ax.barh(np.arange(8),vals,color=[teal]*5+[rust]*3,height=.53)
    ax.axhline(4.5,color=line,lw=.9)
    lim=max(np.abs(vals))
    for i,x in enumerate(vals):
        ax.text(x+np.sign(x)*lim*.03,i,f"{x:+.3f}",fontsize=9,va="center",ha="left" if x>0 else "right")
    ax.set_xlim(min(vals)-.33*lim,max(vals)+.33*lim)
    ax.set_yticks(range(8),list(names.values()))
    ax.set_ylim(7.5,-.5)
    ax.set_xlabel("负值表示加入影像后损失更低",labelpad=10)
    fig.text(.028,.064,"固定 5120 维表征和年龄、HPV、TCT。每院先算各种子指标再等权平均。区间以已拟合网络为条件，多重校正见配对表。历史三院未用于选参。",color=grey,fontsize=10)
    for suffix in ("png","pdf"):
        path=D/("evidence."+suffix)
        fig.savefig(path,dpi=155,metadata={"Title":"OCT site correspondence audit"})
    plt.close(fig)


if __name__=="__main__":
    render()
