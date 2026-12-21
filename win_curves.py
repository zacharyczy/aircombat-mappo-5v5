"""Two paired 5v5 curves: all games vs games ending before timeout (draws retained)."""
import argparse
from pathlib import Path
from collections import Counter
from statistics import mean
import math
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, ticker
from matplotlib.lines import Line2D
from evaluate import ROOT, SEEDS, VALID, TEST, records, sha, snapshot_step, path_for
from extend import END, OUT, INTERVAL, tick
from train import write_rows
from audit import require, check_outcome
from plot import t, INK, SUB, COLORS, MARKERS


def summarize(rows,seed,step,split):
    c=Counter(r["result"] for r in rows)
    n=len(rows)
    m=n-c["timeout"]
    return dict(split=split,train_seed=seed,step=step,win=c["win"],loss=c["loss"],
                draw=c["draw"],timeout=c["timeout"],all_games=n,non_timeout=m,
                all_win_pct=100*c["win"]/n,non_timeout_win_pct=100*c["win"]/m if m else "",
                timeout_pct=100*c["timeout"]/n,mean_return=mean(float(r["team_return"]) for r in rows),
                blue_left=mean(int(r["blue_alive"]) for r in rows),red_left=mean(int(r["red_alive"]) for r in rows))


def data(root,limit,partial):
    out=[]
    for split,(start,n) in (("validation",VALID),("test",TEST)):
        scenarios=None
        for target in (range(0,limit+1,INTERVAL) if split=="validation" else [100000,500000,END]):
            if target>limit:
                continue
            step=snapshot_step(target) if target<=500000 else tick(target)
            group=[]
            sub=[]
            for seed in SEEDS:
                base=(ROOT/"results" if target<=500000 else root)/f"seed_{seed}"
                f=base/split/f"{step}.csv"
                if partial and not f.is_file():
                    break
                rows=records(f)
                ck=base/"final.pt" if target==END else path_for(base,step)
                key=sha(ck) if step else f"init-{seed}"
                require(len(rows)==n,f)
                for i,r in enumerate(rows):
                    require((int(r["train_seed"]),int(r["seed"]),int(r["target"]),int(r["step"]),r["checkpoint"])
                            ==(seed,start+i,target,step,key),f)
                    check_outcome(r)
                identity=[r["initial_hash"] for r in rows]
                if scenarios is None:
                    scenarios=identity
                require(len(set(identity))==n and scenarios==identity,f)
                sub.append(summarize(rows,seed,step,split))
                group.extend(rows)
            if len(sub)!=len(SEEDS):
                break
            out.extend(sub)
            out.append(summarize(group,"pooled",step,split))
    return out


def chart(metrics,dest,conditional):
    rows=[r for r in metrics if r["split"]=="validation"]
    key="non_timeout_win_pct" if conditional else "all_win_pct"
    den="non_timeout" if conditional else "all_games"
    points=[r for r in rows if r["train_seed"]=="pooled"]
    x=[r["step"]/10000 for r in points]
    long=x[-1]>55
    fig=plt.figure(figsize=(14,7.6),facecolor="white")
    ax=fig.add_axes([.075,.38,.89,.40])
    bot=fig.add_axes([.075,.185,.89,.112],sharex=ax)
    name=t("剔除超时后的胜率","Win rate excluding timeouts") if conditional else t("全部对局胜率","Win rate over all games")
    fig.text(.045,.91,t("原始 MAPPO    /    5v5    ·    ","Plain MAPPO    /    5v5    ·    ")+name,fontsize=20,weight="bold",color=INK)
    formula=t("胜局 ÷（总局数 − 超时局数），平局保留","Wins / (games − timeouts), including draws") if conditional else t("胜局 ÷ 总局数，超时与平局均计入分母","Wins / games including timeouts and draws")
    fig.text(.046,.844,t("固定 L3    /    每约 5 万联合步评估    /    每个模型使用相同 100 个验证开局    /    ","Fixed L3   /   Every 50k joint steps   /   100 shared starts   /   ")+formula,fontsize=11.5,color=SUB)
    handles=[]
    vals=[]
    for s,c,marker in zip(SEEDS,COLORS,MARKERS):
        data_s=[r for r in rows if r["train_seed"]==s]
        y=[r[key] if r[key]!="" else math.nan for r in data_s]
        vals.extend(v for v in y if math.isfinite(v))
        line,=ax.plot(x,y,color=c,marker=marker,ms=4.6 if long else 6,lw=1.65,mec="white",mew=.5,label=f"Seed {s}")
        handles.append(line)
        if conditional:
            small=[i for i,r in enumerate(data_s) if 0<r[den]<10]
            ax.scatter([x[i] for i in small],[y[i] for i in small],facecolors="white",edgecolors=c,s=44,zorder=7,lw=1.6)
    pool=[p[key] if p[key]!="" else math.nan for p in points]
    line,=ax.plot(x,pool,color="#1b2e40",ls="--",lw=2.4,zorder=6,label=t("四种子合并","Pooled"))
    handles.append(line)
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.98,.958),frameon=False,
               ncol=5,columnspacing=1.1,fontsize=10.5,handletextpad=.6)
    top=min(100,max(10,math.ceil((max(vals+[0])+1)/5)*5))
    ax.set_ylim(-.02*top,1.025*top)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]))
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(100,decimals=0))
    ax.tick_params(labelbottom=False)
    for panel in [ax,bot]:
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0,pad=7,labelsize=10.5,colors=SUB)
        panel.grid(axis="y",color="#d9e3eb",lw=.8)
        panel.set_axisbelow(True)
    counts=[r[den] for r in points]
    bot.bar(x,counts,color="#7097b2",width=3.15)
    bot.set_yticks([0,200,400])
    bot.set_ylim(0,490)
    bot.set_xlim(-2.6,x[-1]+2.6)
    bot.set_xticks(list(range(0,int(x[-1]+.1)+1,10 if long else 5)))
    bot.set_xlabel(t("累计联合环境步数（万步）","Joint environment steps (×10,000)"),color=SUB,labelpad=7)
    bot.set_title(t("四个种子合并后的分母（局）","Pooled denominator (games)"),loc="left",pad=6,color=INK,fontsize=11,weight="bold")
    for pos,n in zip(x,counts):
        if conditional or pos==x[-1]:
            bot.text(pos,n+14,str(n),ha="center",fontsize=8.2 if long else 10,color=SUB)
    note=t("虚线按四个种子的总胜局数除以合并分母。","Dashed line: total wins divided by the pooled denominator. ")
    note+=t("空心圆表示该种子不足 10 局，分母为零时留空。小样本波动大，请对照下方局数。","Hollow circles: fewer than 10 games. Gaps: zero games.") if conditional else t("每个评估点共 400 局，复用同一批开局。","Each point uses 400 episodes with shared starts.")
    fig.text(.046,.037,note,fontsize=10.4,color=SUB)
    fig.savefig(dest,dpi=150)
    plt.close(fig)


def report(root,limit,partial,dest):
    rows=data(root,limit,partial)
    dest.mkdir(exist_ok=True,parents=True)
    write_rows(dest/"rates.csv",rows)
    for option,name in ((False,"all_games"),(True,"non_timeout")):
        chart(rows,dest/(name+".png"),option)
    for r in rows:
        if r["train_seed"]=="pooled" and r["split"]=="test":
            print(r)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--limit",type=int,default=END)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--out",type=Path,default=OUT/"report")
    a=p.parse_args()
    report(a.root,a.limit,a.partial,a.out)
