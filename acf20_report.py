"""Use only matched seeds at fixed endpoints. No best-checkpoint selection."""
from acf20_eval import TAGS,VALID,TEST,SPLITS,verify,summary,records
from acf20_train import c,ROOT,point
from il_audit import load,same
from pathlib import Path
from collections import defaultdict
import time,json,sys,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
MODES=('greedy','sample')
LABELS=('原始 J0','高频短期反事实','学习型反事实')
COLORS=('#225eb7','#00836d','#c65d26')
m=int(sys.argv[1])*1000000
seeds=list(map(int,sys.argv[2:]))
path=ROOT/('report_'+str(m//1000000)+'m_'+'_'.join(map(str,seeds)))
path.mkdir(exist_ok=True)
c.torch.set_num_threads(1)
M=1e6
def dump(name,items):
    c.atomic(path/(name+'.csv'),items,c.write_rows)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def main():
    stats=[]; measures=[]; curves=[]; scenes={}; costs=[]
    for seed in seeds:
        for tag in TAGS:
            d=ROOT/f's{seed}'/tag
            cfg=read(d/'config.json')
            assert cfg['source']=={f:c.sha(c.ROOT/f) for f in c.FILES}
            assert cfg['bc']==c.sha(c.BC/'final.pt') and cfg['rollout']==8192 and cfg['seed']==seed
            assert cfg['tag']==tag and cfg['level']==3 and cfg['n']==5 and cfg['reward']=={k:v for k,v in c.POINTS.items() if k}
            assert cfg['gamma']==cfg['lam']==1
            same(load(d/'checkpoints/0.pt'),load(c.BC/'final.pt'))
            if seed==42:same(load(d/'checkpoints/2000000.pt'),load(c.ROOT/f'runs/air_cf2m/{tag}/resume.pt'))
            if m==20000000:
                ck=load(d/'resume.pt')
                assert ck['steps']==m and ck['config']==cfg and read(d/'complete.json')['step']==m
                same(load(d/'final.pt'),ck); same(load(d/f'checkpoints/{m}.pt'),ck)
                hist=ck['history']
            else:
                hist=[{k:float(v) for k,v in r.items()} for r in records(d/'updates.csv') if int(r['step'])<=m]
            assert hist[-1]['step']==m
            wall={int(x['step']):x['wall'] for x in hist}
            wall[0]=0
            counts=defaultdict(lambda:dict.fromkeys(['win','loss','draw','timeout'],0))
            total=steps=0
            for h in hist:
                assert np.isfinite(list(h.values())).all()
                s=int(h['step'])
                assert 0<s-steps<=8192 and h['extra']==((s-steps)//4 if tag=='short' else 0)
                assert h['branches']==h['extra']
                rows=records(d/'episodes'/f'{s}.csv')
                for k in ('win','loss','draw','timeout'):
                    assert h[k]==sum(e['result']==k for e in rows)
                for r in rows:
                    assert steps<int(r['step'])<=s and float(r['reward'])==c.POINTS[r['result']]
                    counts[((int(r['step'])-1)//500000+1)*500000][r['result']]+=1
                    total+=int(r['length'])
                steps=s
            if m==20000000:
                assert total+sum(len(q['actions']) for q in ck['contexts'])==m
            assert total<=m and m-total<=1200
            for t,v in sorted(counts.items()):
                n=sum(v.values())
                curves.append(dict(seed=seed,tag=tag,step=t,n=n,**v,win_pct=100*v['win']/n,timeout_pct=100*v['timeout']/n,
                                   reward=(v['win']-v['loss'])/n))
            costs.append(dict(seed=seed,tag=tag,steps=m,updates=len(hist),episodes=sum(sum(v.values()) for v in counts.values()),
                        extra=int(sum(h['extra'] for h in hist)),seconds=wall[m],seconds_after2m=wall[m]-wall[2000000],
                        sps_after2m=(m-2*M)/(wall[m]-wall[2000000])))
            for mode in MODES:
                vals=[]
                for split,points in [('validation',VALID),('test',TEST)]:
                    start,n=SPLITS[split]
                    for k in points:
                        if k>m:continue
                        t=point(k)
                        f=d/split/f'{t}_{mode}.csv'
                        rows=records(f)
                        assert len(rows)==n
                        verify(rows,tag,t,split,mode,c.sha(d/'checkpoints'/f'{t}.pt'),start)
                        score=summary(rows)
                        assert read(f.with_suffix('.json'))==score
                        initial=[r['initial'] for r in rows]
                        assert scenes.setdefault(split,initial)==initial
                        stats.append(dict(seed=seed,tag=tag,mode=mode,split=split,step=t,wall=wall[t],**score))
                        if split=='validation':vals.append((t,score['win_pct']))
                        if split=='test' and t==m:
                            x,y=zip(*vals)
                            auc=sum((x[i]-x[i-1])*(y[i]+y[i-1])/2 for i in range(1,len(x)))/m
                            measures.append(dict(seed=seed,tag=tag,mode=mode,auc_pct=auc,**score))
            print(seed,tag,'verified',flush=True)
    dump('training',curves);dump('evaluations',stats);dump('cost',costs);dump('endpoints',measures)
    agg=[]
    for mode in MODES:
        for tag in TAGS:
            a=[r for r in measures if r['mode']==mode and r['tag']==tag]
            b=[r for r in measures if r['mode']==mode and r['tag']=='base']
            delta=[r['win_pct']-s['win_pct'] for r,s in zip(a,b)]
            agg.append(dict(mode=mode,tag=tag,seeds=len(a),**{k:np.mean([v[k] for v in a]) for k in
                ('win_pct','loss_pct','timeout_pct','conditional','mean_reward','auc_pct')},
                sd_win=np.std([r['win_pct'] for r in a],ddof=1) if len(a)>1 else '',delta_win=np.mean(delta),
                improved=sum(v>0 for v in delta),delta_auc=np.mean([r['auc_pct']-s['auc_pct'] for r,s in zip(a,b)])))
    dump('means',agg)
    draw(stats,curves)
    for r in agg:print(r['mode'],r['tag'],*[round(r[k],2) for k in ['win_pct','timeout_pct','auc_pct','delta_win','delta_auc']])

def draw(stats,curves):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,'text.color':'#17354D'})
    def panel(ax,rows,k,title):
        for tag,color,label in zip(TAGS,COLORS,LABELS):
            x=sorted({r['step'] for r in rows})
            y=np.array([[r[k] for r in rows if r['seed']==s and r['tag']==tag] for s in seeds])
            assert y.shape==(len(seeds),len(x))
            x=np.array(x)/10000
            if len(seeds)>1:
                ax.fill_between(x,np.min(y,axis=0),np.max(y,axis=0),color=color,alpha=.08,lw=0)
            ax.plot(x,y.mean(0),color=color,lw=2.3,marker='o' if len(x)<20 else None,ms=4.5,label=label)
        ax.set_title(title,loc='left',fontsize=14,fontweight='bold',pad=12)
        ax.grid(axis='y',color='#d9e1eb',lw=.8)
        ax.set_axisbelow(True)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#a9b9c9')
        ax.tick_params(colors='#587085',length=0,pad=6)
        ax.set_xlim(0,m/1e4)
        ax.set_xticks(np.linspace(0,m/1e4,11))
        if k=='timeout_pct':ax.set_ylim(bottom=0)
        ax.set_xlabel('累计训练步数（万）',color='#587085')
    fig,axes=plt.subplots(2,2,figsize=(14.4,8.8))
    fig.subplots_adjust(left=.06,right=.97,bottom=.13,top=.8,wspace=.14,hspace=.5)
    for j,mode in enumerate(MODES):
        rows=[r for r in stats if r['mode']==mode and r['split']=='validation']
        name=('确定性动作','随机采样')[j]
        panel(axes[0,j],rows,'win_pct',name+'   /   胜率（%）')
        panel(axes[1,j],rows,'timeout_pct',name+'   /   超时率（%）')
    fig.text(.055,.928,'5v5 空战   |   模仿学习后继续训练 MAPPO',fontsize=21,fontweight='bold')
    fig.text(.056,.866,'原版 L3    /    种子 '+', '.join(map(str,seeds))+'    /    每个检查点固定 200 个验证开局    /    胜率分母包含超时',color='#587085',fontsize=12)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.973),ncol=3,frameon=False)
    fig.text(.055,.028,('实线为各训练种子的均值，浅色带为最小值到最大值。' if len(seeds)>1 else '仅一个训练种子。')+'终点评分另用固定 1,000 个测试开局，和图上的验证胜率可能不同。',color='#587085')
    fig.savefig(path/'learning.png',dpi=155)
    plt.close(fig)
if __name__=='__main__':main()
