"""Two matched evaluation modes and the fixed final snapshot in one chart."""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
out=Path('runs/air_cf20m')/sys.argv[1]
def rows(key):
    with open(out/(key+'.csv'),encoding='utf-8-sig') as f:return list(csv.DictReader(f))
stats,tests=rows('evaluations'),rows('endpoints')
seeds=sorted({r['seed'] for r in tests})
end=max(int(r['step']) for r in stats)//10000
assert end in (1000,2000)
ink='#162f49';grey='#506780';line='#d9e2ea'
colors=['#225eb7','#00836d','#c65d26']
tags=['base','short','learn']
labels=['原始 J0','高频短期反事实','学习型反事实']
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':12,'text.color':ink})
fig=plt.figure(figsize=(15.6,9.6),facecolor='white')
def txt(x,y,s,size=12,col=ink,weight='normal',ha='left'):
    fig.text(x,y,s,ha=ha,va='center',fontsize=size,color=col,fontweight=weight)
def rule(x,y,end,c=line):
    fig.add_artist(plt.Line2D([x,end],[y,y],color=c,lw=1,transform=fig.transFigure))
txt(.048,.939,f'5v5 空战   |   MAPPO 训练 {end:,} 万步',23,ink,'bold')
txt(.049,.881,'原版 L3 对手     /     模仿学习初始化     /     种子 '+'、'.join(seeds)+(' 的平均结果' if len(seeds)>1 else '')+'     /     胜率按全部对局计算，包含超时',13,grey)
for j,(x,l,col) in enumerate(zip([.57,.69,.852],labels,colors)):
    fig.add_artist(plt.Line2D([x,x+.023],[.936,.936],marker='o',markersize=4,color=col,lw=2.5,transform=fig.transFigure))
    txt(x+.031,.936,l,12)
rule(.047,.84,.958)
for jj,mode in enumerate(('greedy','sample')):
    left=.066+jj*.467
    title=['确定性动作','随机采样'][jj]
    txt(left-.019,.787,title+'   /   验证胜率（%）',15,ink,'bold')
    ax=fig.add_axes([left,.42,.426,.321])
    for tag,col in zip(tags,colors):
        seq=[r for r in stats if r['tag']==tag and r['mode']==mode and r['split']=='validation']
        grid=sorted({int(r['step']) for r in seq})
        y=np.array([[float(r['win_pct']) for r in seq if r['seed']==s] for s in seeds])
        x=np.array(grid)/10000
        if len(seeds)>1:ax.fill_between(x,y.min(0),y.max(0),color=col,alpha=.09,lw=0)
        ax.plot(x,y.mean(0),lw=2.45,color=col,marker='o',markersize=4.9,clip_on=False)
    ax.set_xlim(0,end)
    ax.set_ylim(min(50,5*int(min(float(r['win_pct']) for r in stats)//5)),95)
    ax.set_yticks(np.arange(50,96,5))
    ax.set_xticks(np.linspace(0,end,11))
    ax.axvline(end/2,color='#96aabd',zorder=0,ls=(0,(3,3)),lw=1.1)
    ax.grid(axis='y',color=line,lw=.85)
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#a9b9c9')
    ax.tick_params(colors=grey,length=0,pad=7,labelsize=11)
    ax.set_xlabel('累计训练步数（万）',color=grey,labelpad=7)
    x0=left-.019
    cols=[x0+.201,x0+.285,x0+.369,x0+.435]
    txt(x0,.294,f'{end:,} 万步测试',13,ink,'bold')
    for x,title in zip(cols,['胜率','超时率','平均回报','AUC']):
        txt(x,.294,title,11.8,grey,'bold','right')
    rule(x0,.269,x0+.441)
    mat=np.array([[np.mean([float(r[k]) for r in tests if r['mode']==mode and r['tag']==tag]) for k in ('win_pct','timeout_pct','mean_reward','auc_pct')] for tag in tags])
    best=np.argmax(mat*[1,-1,1,1],axis=0)
    for i,(l,c) in enumerate(zip(labels,colors)):
        yy=.236-i*.052
        txt(x0,yy,l,12,c,'bold')
        for k,x in enumerate(cols):
            fmt=['{:.1f}%','{:.1f}%','{:.3f}','{:.2f}'][k]
            txt(x,yy,fmt.format(mat[i,k]),12.8,ink if best[k]==i else grey,'bold' if best[k]==i else 'normal','right')
        rule(x0,yy-.026,x0+.441)
txt(.047,.062,'曲线使用每点 200 个固定验证开局，AUC 为按训练步数加权的平均验证胜率（%）。表中胜率、超时率和平均回报使用另外 1,000 个固定测试开局。',11,grey)
txt(.047,.027,('仅展示一个训练种子，' if len(seeds)==1 else '实线为种子均值，阴影为种子范围。')+'加粗标出各列最优值。平均回报 = 胜率 − 负率，平局与超时均记 0。',11,grey)
fig.savefig(out/'summary.png',dpi=135)
fig.savefig(out/'summary.pdf')
