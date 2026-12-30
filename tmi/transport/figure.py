"""Render only aggregate tables. No individual predictions in this figure."""
from .validate import csv
from .pages import D
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                         'axes.unicode_minus':False,'axes.edgecolor':'#BBCBD4','xtick.color':'#466173',
                         'ytick.color':'#1D3544','text.color':'#18354C','font.size':10})
    fig,axes=plt.subplots(1,3,figsize=(16,6.2),gridspec_kw={'width_ratios':[1.1,1.1,1]})
    fig.subplots_adjust(left=.077,right=.98,top=.704,bottom=.255,wspace=.45)
    colors=['#107572','#B14B26']
    labels=['五院留一','三院迁移']
    def panel(ax,title,note):
        ax.set_title(title,loc='left',pad=34,fontsize=13,weight='bold')
        ax.text(0,1.047,note,transform=ax.transAxes,color='#4C6579',fontsize=9.2)
        ax.tick_params(axis='y',length=0,pad=8)
        ax.grid(axis='x',lw=.65,color='#E3EBF0')
        ax.set_axisbelow(True)
        ax.axvline(0,color='#708394',lw=.9,ls='--')
    methods=['R4','Total','Drop','Linear','Shuffle','Uniform','clinical']
    for a,metric,title,caption in [
            (axes[0],'nll','A   概率损失差','负值有利于 Bound'),
            (axes[1],'auc','B   院内排序差','正值有利于 Bound')]:
        panel(a,title,caption)
        for j,protocol in enumerate(['internal','external']):
            d=csv(protocol+'_paired').set_index(['metric','ref']).loc[metric]
            for r,m in enumerate(methods):
                u=d.loc[m]
                y=r-.146+.292*j
                a.plot([u.low,u.high],[y,y],color=colors[j],lw=1.65)
                a.scatter(u['diff'],y,s=24,color=colors[j],marker=['o','D'][j],
                          label=labels[j] if r==0 else None,zorder=3)
        a.set_yticks(range(len(methods)),methods)
        a.set_ylim(len(methods)-.6,-.62)
        a.set_xlabel('Bound 减各对照   ·   95% 逐项配对区间',labelpad=10)
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.201),ncol=2,frameon=False)
    c=axes[2]
    panel(c,'C   三院固定阈值迁移','Bound 减 R4，两个模型仅使用各自源侧阈值')
    tab=csv('external_centers').set_index(['method','center'])
    fields=['huaxi','liaoning','zhengda']
    data=(tab.loc['Bound']-tab.loc['R4']).loc[fields]
    for j,col in enumerate(['se','sp']):
        c.barh(np.arange(3)+.31*j-.155,data[col]*100,height=.285,color=colors[j],
               label=['敏感度','特异度'][j])
    c.set_ylim(2.62,-.62)
    c.set_yticks(range(3),['华西','辽宁','郑大'])
    c.set_xlabel('变化（百分点）',labelpad=10)
    c.legend(loc='upper center',bbox_to_anchor=(.5,-.201),ncol=2,frameon=False)
    fig.text(.023,.905,'宫颈 OCT   /   院内共同梯度修正的验证边界',fontsize=19,weight='bold')
    fig.text(.023,.845,'五院完整模态留一验证    ·    三院历史队列迁移    ·    相同冻结视觉编码器    ·    三个种子全部保留',
             fontsize=11,color='#465F75')
    fig.text(.023,.033,'三院实验统一去掉阴道镜并在五院重新训练。两个协议分别与各自的对照配对。R4 为 FullVar 0.1，区间按医院及标签分层重采样 10,000 次。',
             fontsize=9.5,color='#4D6377')
    fig.savefig(D/'evidence.png',dpi=160)
    fig.savefig(D/'evidence.pdf',metadata={'Author':'codermy866','CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    main()
