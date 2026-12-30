"""Three panels, built exclusively from the released summary tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from .gates import D, table


def run():
    if 'Noto Sans CJK JP' in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    else:
        plt.rcParams['font.family'] = ['Droid Sans Fallback', 'DejaVu Sans']
    plt.rcParams.update({'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.spines.left':False,'axes.unicode_minus':False,
                         'axes.edgecolor':'#B9C9D6', 'xtick.color':'#425872',
                         'ytick.color':'#203D52','text.color':'#18354C','font.size':10})
    fig, axes = plt.subplots(1,3,figsize=(15.8,5.5), gridspec_kw={'width_ratios':[1.1,1,1]})
    fig.subplots_adjust(left=.078,right=.983,top=.735,bottom=.26,wspace=.44)
    def panel(ax, title, subtitle):
        ax.set_title(title,loc='left',pad=29,fontsize=13,weight='bold')
        ax.text(0,1.034,subtitle,transform=ax.transAxes,color='#4C6579',fontsize=9.4)
        ax.grid(axis='x',lw=.7,color='#E4EAF0')
        ax.tick_params(axis='y',length=0,pad=8)
        ax.set_axisbelow(True)
    ink = '#115E72'
    red = '#B14B26'
    grey = '#91A4B7'
    a, b, c = axes
    panel(a,'A   概率损失差','Total 减各对照。负值有利于 Total。')
    p = table('paired').query("metric=='nll' and method=='Total'").set_index('ref')
    order = ['R4','Weight','R4Platt','Prior','Risk','ShuffleT','Drop','Anchor']
    a.axvline(0,color='#51677D',lw=1,ls='--')
    for j, m in enumerate(order):
        d = p.loc[m]
        color = ink if d['diff']<0 else red
        a.plot([d.low,d.high],[j,j],lw=2,color=color)
        a.scatter(d['diff'],j,color=color,s=36,zorder=3)
    a.set_yticks(range(len(order)),order)
    a.set_ylim(len(order)-.5,-.5)
    a.set_xlabel('Δ NLL   ·   逐项 95% 区间',labelpad=9)
    panel(b,'B   同一模型留出两院','两院全分数中点差的绝对值，越低越好。')
    held = table('held_pairs').groupby(['method','first','second']).full_abs.mean()
    keys = ['R4','Prior','Risk','Drop','ShuffleT','Anchor','Total']
    for j,m in enumerate(keys):
        vals = held.loc[m].values
        b.scatter(vals,j+np.linspace(-.14,.14,len(vals)),color=grey,alpha=.76,s=19,linewidths=0)
        b.scatter([vals.mean()],[j],marker='D',s=58,color=ink if m=='Total' else '#294358',zorder=3)
    b.set_yticks(range(len(keys)),keys)
    b.set_ylim(len(keys)-.5,-.5)
    b.set_xlim(left=0)
    b.set_xlabel('绝对 logit 差   ·   菱形为十对平均',labelpad=9)
    panel(c,'C   逐院阈值迁移','Total 减 R4，阈值由各自的源医院确定。')
    t = table('centers').set_index(['method','center'])
    rows = ['enshi','jingzhou','shiyan','wuhan','xiangyang']
    delta = 100*(t.loc['Total']-t.loc['R4']).loc[rows]
    c.axvline(0,lw=1,color='#51677D')
    for k,o,color,name in [('se',-.18,ink,'敏感度'),('sp',.18,red,'特异度')]:
        c.barh(np.arange(5)+o,delta[k],height=.30,color=color,label=name)
    c.set_yticks(range(5),['恩施','荆州','十堰','武汉','襄阳'])
    c.set_ylim(4.5,-.5)
    c.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2,frameon=False)
    c.set_xlabel('变化（百分点）',labelpad=8)
    fig.text(.025,.91,'宫颈 OCT 多中心实验   /   医院阳性人数监督的作用',fontsize=19,weight='bold')
    fig.text(.025,.845,'五院留一    ·    984 名患者    ·    三个共同种子    ·    来源医院校准    ·    同一队列的探索性比较',
             color='#47647B',fontsize=11)
    fig.text(.025,.045,'R4 为 FullVar 0.1。图 A 的患者按医院和标签分层配对重采样 10,000 次。图 B 的医院对共享患者及训练数据，不作为独立重复。',
             fontsize=9.5,color='#4D6377')
    fig.savefig(D/'evidence.png',dpi=160)
    fig.savefig(D/'evidence.pdf',metadata={'Author':'codermy866','CreationDate':None})
    plt.close(fig)


if __name__ == '__main__':
    run()
