"""Build the two-rate report after checking the 2M rollouts and diagnostic replays."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from decimal import Decimal, ROUND_HALF_UP
from extend import OUT,END,ROOT,SEEDS
from evaluate import records
from audit import require
from audit_long import validate
from win_curves import report
from train import write_rows


def fmt(v):
    if v=="":
        return "—"
    return str(Decimal(str(v)).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP))


def events(root):
    summary=[]
    for step in (100000,500000,END):
        grp=[]
        for seed in SEEDS:
            src=(root if step==END else ROOT/"results")/f"seed_{seed}"/"test"/f"{step}.csv"
            replay=records(root/"diagnostic"/f"{seed}_{step}.csv")
            actual=records(src)
            require(len(replay)==len(actual)==200,src)
            for r,a in zip(replay,actual):
                require(all(r[k]==a[k] for k in ("train_seed","seed","step","steps","result","blue_alive","red_alive")),r)
                require(abs(float(r["team_return"])-float(a["team_return"]))<1e-7,r)
                require(abs(float(r["team_return"])-float(r["positive"])-float(r["negative"]))<1e-7,r)
            grp.extend(replay)
        for outcome in ("all","win","loss","draw","timeout"):
            rr=[r for r in grp if outcome=="all" or r["result"]==outcome]
            if not rr:
                continue
            summary.append(dict(step=step,result=outcome,n=len(rr),
                    **{k:mean(float(r[k]) for r in rr) for k in ("team_return","positive","negative",
                       "blue_boundary","blue_friendly","blue_opposing","red_opposing","blue_alive","red_alive","silent_tail")},
                    zero_pct=100*sum(int(r["zero"]) for r in rr)/sum(int(r["steps"]) for r in rr),
                    last100_zero=sum(int(r["silent_tail"])>=100 for r in rr),
                    negative_return=sum(float(r["team_return"])<0 for r in rr)))
    write_rows(root/"report"/"event_stats.csv",summary)
    return summary


def build(root):
    metrics=validate(root)
    out=root/"report"
    report(root,END,False,out)
    summary=events(root)
    lines=["# 5v5 原始 MAPPO 从 50 万步续训到 200 万步","",
        "沿用 42、43、44、45 四个训练种子、同一个 5v5 场景、固定 L3 对手和原始奖励。每个种子从 50 万步完整存档接着训练 150 万步。所有步数均为整个队伍的联合决策次数。",
        "","## 同开局独立测试","",
        "各阶段、各模型都用开局 8000000 至 8000199，每个阶段共 800 局，使用贪心动作。10 万和 50 万步已在上一轮查看过，200 万步是预先固定的最终预算。复用同一批开局方便配对比较，不能当作全新盲测。",
        "","| 累计步数 | 胜 | 负 | 平 | 超时 | 全部对局胜率 | 剔除超时后胜率 | 超时率 | 平均回报 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    tests=[r for r in metrics if r["split"]=="test"]
    for r in tests:
        if r["train_seed"]=="pooled":
            lines.append(f'| {r["step"]//10000} 万 | {r["win"]} | {r["loss"]} | {r["draw"]} | {r["timeout"]} | {r["win"]}/{r["all_games"]} = {fmt(r["all_win_pct"])}% | {r["win"]}/{r["non_timeout"]} = {fmt(r["non_timeout_win_pct"])}% | {fmt(r["timeout_pct"])}% | {fmt(r["mean_return"])} |')
    lines+=["","| 种子 | 50 万步全部 | 200 万步全部 | 50 万步剔除超时 | 200 万步剔除超时 | 200 万步超时率 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for s in SEEDS:
        a,b=[r for r in tests if r["train_seed"]==s and r["step"]>100000]
        def rate(row):
            return f'{row["win"]}/{row["non_timeout"]} = {fmt(row["non_timeout_win_pct"])}%' if row["non_timeout"] else "无有效对局"
        lines.append(f'| {s} | {fmt(a["all_win_pct"])}% | {fmt(b["all_win_pct"])}% | {rate(a)} | {rate(b)} | {fmt(b["timeout_pct"])}% |')
    lines+=["","## 每 5 万步的验证曲线","",
            "固定 100 个验证开局（7000000 至 7000099），共 41 个评估点，每个点四个模型。训练开局均小于 1000000。横轴采用每个 5 万步刻度之后第一批更新的实际存档步数。测试集和验证集不同。",
            "","![全部对局胜率](report/all_games.png)","","![剔除超时后胜率](report/non_timeout.png)","",
            "第二张图只移除超时，保留平局。虚线使用合并后的分子、分母，非超时局少的种子对这条线影响较小。某种子全部超时时不定义其条件胜率，图上留空。排除超时改变了比较样本，条件胜率需要和总胜率、超时率一起看。",
            "","## 奖励解释","",
            "[Combat.step](../combat.py) 根据双方存活数标注胜负，最多 300 步。低层事件得分在队内求和，判胜和超时均没有额外的终局分。己方出界扣 5 分，被对方击落扣 2 分，同队误伤事件扣 2 分。正分来自上游的击落事件。详见 [上游 _combat_rewards](https://github.com/IDSIA/hhmarl_2D/blob/d5a23f24bbb3797bb62780f6ac905f78aadbd3b5/envs/env_base.py#L237-L312)。",
            "","使用冻结权重重放上述所有测试局，逐局核对回报、步数、存活数与结局。正分、负分按事件拆分，零分占比按团队单步净奖励计算。正负分均为每局均值。","",
            "| 步数 | 正分 | 负分 | 净奖励为零的步数占比 | 总回报为负的胜局 | 末 100 步均无净奖励的超时局 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for step in (100000,500000,END):
        table={r["result"]:r for r in summary if r["step"]==step}
        a=table["all"]
        w=table.get("win",dict(negative_return=0,n=0))
        to=table.get("timeout",dict(last100_zero=0,n=0))
        lines.append(f'| {step//10000} 万 | {fmt(a["positive"])} | {fmt(a["negative"])} | {fmt(a["zero_pct"])}% | {w["negative_return"]}/{w["n"]} | {to["last100_zero"]}/{to["n"]} |')
    lines+=["","这项实验只改变训练时长。事件回报与整局胜率的差异、稀疏反馈、五个智能体共用团队优势、有限的局部观测等都可能影响结果。未做奖励或观测消融，无法单独确定某一因素的因果效应。","",
            "[分母、胜率及回报明细](report/rates.csv) · [奖励拆分](report/event_stats.csv) · [逐局复核](diagnostic) · [复现入口](../README.md)",""]
    (root/"README.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT)
    build(p.parse_args().root)
