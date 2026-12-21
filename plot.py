"""Render interpretable seed-by-seed curves. No interpolation of missing checkpoints."""
import argparse
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager, ticker
from matplotlib.lines import Line2D

from audit import audit, check_evaluations
from evaluate import ROOT, SEEDS

INK="#172d47"
SUB="#526983"
COLORS=("#255cbd","#cc5418","#008373","#894eb6")
MARKERS=("o","s","^","D")


def language():
    fonts={x.name for x in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei","PingFang SC","Noto Sans CJK SC","SimHei","Source Han Sans SC"):
        if name in fonts:
            plt.rcParams["font.family"]=name
            return True
    return False


ZH=language()
def t(zh,en):
    return zh if ZH else en


def chart(rows, dest, mode="validation"):
    is_train=mode=="train"
    is_outcomes=mode=="outcomes"
    panel=[r for r in rows if r["split"]==("train" if is_train else "validation")]
    xvals=sorted({int(r["step"]) for r in panel})
    if not xvals:
        raise ValueError("No common evaluation checkpoint yet")
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":11,"text.color":INK,
        "ytick.color":SUB,"xtick.color":SUB,"axes.labelcolor":SUB})
    fig,axs=plt.subplots(1,2,figsize=(14.4,6.15))
    fig.subplots_adjust(left=.066,right=.974,bottom=.218,top=.736,wspace=.19)
    title=t("5v5 空战   |   原始 MAPPO 学习曲线","5v5  /  Plain MAPPO learning curves")
    if is_train:
        title=t("5v5 空战   |   训练中的实际表现","5v5  /  Sampled training performance")
    if is_outcomes:
        title=t("5v5 空战   |   失败与超时","5v5  /  Losses and timeouts")
    fig.text(.042,.895,title,fontsize=21,weight="bold")
    desc=t("固定 L3 对手     /     每 5 万步评估一次     /     各模型使用相同的 100 个开局，执行确定性动作",
           "Fixed L3 opponent    /    Every 50k steps    /    100 identical initial scenarios per policy, deterministic actions")
    if is_train:
        desc=t("固定 L3 对手     /     按回合结束时的步数分组     /     每 5 万步统计一次，使用训练时采样的动作",
               "Fixed L3 opponent    /    Episodes binned by end step    /    50k windows, sampled actions")
    fig.text(.044,.823,desc,fontsize=12,color=SUB)
    handles=[Line2D([],[],marker=mk,ms=5,lw=2.2,color=color,label=f"Seed {s}")
             for s,color,mk in zip(SEEDS,COLORS,MARKERS)]
    handles.append(Line2D([],[],ls="--",lw=1.8,color="#182e42",label=t("均值","Mean")))
    fig.legend(handles=handles,ncol=len(handles),loc="upper right",bbox_to_anchor=(.982,.963),
               frameon=False,columnspacing=1.15,handletextpad=.5,fontsize=10.5)
    labels=[("win_pct",t("胜率（%）","Win rate (%)")),("mean_return",t("平均团队回报","Mean team return"))]
    if is_outcomes:
        labels=[("loss_pct",t("负率（%）","Loss rate (%)")),("timeout_pct",t("超时率（%）","Timeout rate (%)"))]
    for ax,(key,label) in zip(axs,labels):
        ax.set_title(label,loc="left",fontsize=14,weight="bold",pad=11)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="y",lw=.85,color="#dce4ef")
        ax.set_axisbelow(True)
        table={(int(r["seed"]),int(r["step"])):float(r[key]) for r in panel}
        xs=[x/10000 for x in xvals]
        for s,c,m in zip(SEEDS,COLORS,MARKERS):
            ys=[table[s,x] for x in xvals]
            ax.plot(xs,ys,marker=m,ms=5.2,linewidth=2,color=c,mec="white",mew=.55)
        ax.plot(xs,[mean(table[s,x] for s in SEEDS) for x in xvals],
                ls="--",lw=1.7,color="#182e42",zorder=6)
        ax.set_xlim(-.55,50.7)
        ax.set_xticks(range(0,51,5))
        ax.set_xlabel(t("累计联合环境步数（万步）","Joint environment steps (×10,000)"),labelpad=10)
        if key.endswith("_pct"):
            ax.set_ylim(-.25 if not is_outcomes else -1,100 if is_outcomes else min(100,max(5,int(max(table.values())//5+1)*5)))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6,integer=True,steps=[1,2,2.5,5,10]))
        else:
            ax.margins(y=.12)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    note=t("按实际权重保存步数绘制。胜率以全部对局为分母，平局与超时均不计胜。虚线为四个训练种子的等权均值。",
           "Actual checkpoint steps. All scenarios count, including draws and timeouts. Dashed lines show the mean across seeds.")
    if is_train:
        note=t("每个点只统计该区间内结束的完整回合。虚线为四个训练种子的等权均值。训练含探索，数值与固定策略评估可能不同。",
               "Completed training episodes only. Dashed lines show the mean across seeds. Training includes exploration.")
    if is_outcomes:
        note=t("己方清零且对方仍存活记负。双方仍有存活单位且达到 300 步记超时。双方同时清零单独计为平局。",
               "Loss: own team eliminated, opponent survives. Timeout: both teams remain after 300 steps. Mutual elimination is a draw.")
    fig.text(.044,.048,note,color=SUB,fontsize=10.5)
    fig.savefig(dest,dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT/"results")
    p.add_argument("--partial",action="store_true",help="plot the shared validation prefix during training")
    p.add_argument("--out",type=Path,default=None)
    a=p.parse_args()
    dest=a.out or (ROOT/"runs"/"preview" if a.partial else a.root)
    dest.mkdir(parents=True,exist_ok=True)
    if a.partial:
        metrics=check_evaluations(a.root,partial=True)
    else:
        metrics,windows=audit(a.root)
        chart(windows,dest/"training.png","train")
    chart(metrics,dest/"learning.png")
    chart(metrics,dest/"outcomes.png","outcomes")
    print("Figures in",dest)
