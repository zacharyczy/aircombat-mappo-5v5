"""Generate fixed-opening learning curves and paired comparisons from completed evaluations."""
import csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/bc5'
REPORT=OUT/'report'
REPORT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,data):
    if not data:return
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)

TAGS=['teacher','bc','J0','J1']
MODES=['sample','greedy']
COLORS=['#1B63C5','#008577']
INK='#19344B'
GREY='#53718B'
def summary(split):
    data=[]
    for tag in TAGS:
        for p in sorted((OUT/tag/split).glob('*.json'),key=lambda p:int(p.stem)):
            for m,r in read(p).items():
                data.append(dict(tag=tag,step=int(p.stem),mode=m,**r))
    write(REPORT/(split+'.csv'),data)
    return data

def plot(data,extra=False):
    fields=['conditional','timeout_pct'] if extra else ['win_pct','mean_reward']
    labels={'win_pct':'胜率 · 全部对局（%）','mean_reward':'场均终局奖励','conditional':'胜率 · 排除超时（%）','timeout_pct':'超时率（%）'}
    name='timeouts' if extra else 'curves'
    font=next((f for f in ['Microsoft YaHei','SimHei','Noto Sans CJK SC','Source Han Sans CN'] if any(t.name==f for t in fm.fontManager.ttflist)),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':11,'text.color':INK})
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    fig.subplots_adjust(left=.076,right=.971,bottom=.153,top=.795,wspace=.16,hspace=.43)
    fig.text(.056,.92,'5v5   /   超时与非超时胜率' if extra else '5v5   /   模仿学习后，MAPPO 还能提升多少？',size=22,weight='bold')
    fig.text(.057,.858,'对手为原版 L3    ·    每个点评估同一组 200 个开局    ·    起点为 150 万联合步示范训练出的模仿模型',color=GREY,size=12)
    legend=[Line2D([],[],lw=2.6,color=c,label=t+'   '+s) for c,t,s in zip(COLORS,TAGS[2:],['8,192','32,768'])]
    legend.extend([Line2D([],[],ls='--',color='#875B9C',label='纯模仿'),Line2D([],[],ls=':',color='#AE6A1B',label='教师')])
    fig.legend(handles=legend,loc='upper right',bbox_to_anchor=(.98,.968),frameon=False,ncol=4,columnspacing=1.3,handlelength=1.6)
    xmax=max(d['step'] for d in data)/1e6
    for i,field in enumerate(fields):
        vals=[d[field] for d in data if d[field] is not None]
        pad=max(.04 if field=='mean_reward' else 2,(max(vals)-min(vals))*.15)
        lo=max(-1 if field=='mean_reward' else 0,min(vals)-pad)
        hi=min(1 if field=='mean_reward' else 100,max(vals)+pad)
        for j,mode in enumerate(MODES):
            ax=axes[i,j]
            ax.set_title(('随机采样' if j==0 else '确定性动作')+'    /    '+labels[field],loc='left',pad=10,weight='bold',fontsize=14)
            base=next(d for d in data if d['tag']=='bc' and d['mode']==mode)
            teacher=next(d for d in data if d['tag']=='teacher')
            ax.axhline(base[field],ls='--',color='#875B9C',lw=1.35)
            ax.axhline(teacher[field],ls=':',color='#AE6A1B',lw=1.7)
            for tag,c in zip(TAGS[2:],COLORS):
                seq=[base]+[d for d in data if d['tag']==tag and d['mode']==mode]
                ax.plot([d['step']/1e6 for d in seq],[d[field] for d in seq],color=c,lw=2,marker='o',ms=3.7,alpha=.95)
            ax.set_ylim(lo,hi)
            ax.set_xlim(-.012*xmax,1.02*xmax)
            if xmax==20:ax.set_xticks(range(0,21,2))
            else:ax.xaxis.set_major_locator(MaxNLocator(8))
            ax.yaxis.set_major_locator(MaxNLocator(6))
            ax.grid(axis='y',color='#DBE6EF')
            ax.set_axisbelow(True)
            ax.tick_params(length=0,pad=7,colors=GREY)
            for k in ax.spines:ax.spines[k].set_visible(False)
            if i:ax.set_xlabel('累计强化学习联合环境步（百万步）',color=GREY,labelpad=8)
    fig.text(.055,.043,'非超时胜率仍计入双方同时全灭的平局。超时率以全部对局为分母。' if extra else '胜 +1，负 −1，超时和同时全灭 0。横轴不含示范采集和评估步数。',size=11,color=GREY)
    fig.text(.97,.043,'原始验证值，未平滑    /    训练种子 42',ha='right',size=11,color=GREY)
    fig.savefig(REPORT/(name+'.png'),dpi=144)
    plt.close(fig)

def outcomes(t,step,m):
    r=rows(OUT/t/'test'/f'{step}_{m}.csv')
    return np.array([e['result']=='win' for e in r],int), [(e['scene'],e['initial']) for e in r]

def paired(tests):
    out=[]
    for d in tests:
        t,s,m=d['tag'],d['step'],d['mode']
        if t in ('bc','teacher'):continue
        a,sa=outcomes(t,s,m)
        b,sb=outcomes('bc',0,m)
        assert sa==sb and len(sa)==1000
        delta=a-b
        rng=np.random.default_rng(421)
        dist=np.array([delta[rng.integers(len(a),size=(500,len(a)))].mean(1) for _ in range(20)])
        lo,hi=np.quantile(dist*100,[.025,.975])
        out.append(dict(tag=t,step=s,mode=m,gain_games=int((delta>0).sum()),lost_games=int((delta<0).sum()),
                        win_delta_pp=round(delta.mean()*100,2),low=round(lo,2),high=round(hi,2)))
    write(REPORT/'paired.csv',out)
    return out

if __name__=='__main__':
    data=summary('validation')
    tests=summary('test')
    if set(d['tag'] for d in data)==set(TAGS):
        for extra in [False,True]:plot(data,extra)
    if any(d['tag']=='bc' for d in tests):paired(tests)
    print('validation / test rows:',len(data),len(tests))
