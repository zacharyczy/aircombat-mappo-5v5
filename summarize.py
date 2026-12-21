"""Create a GitHub-readable summary after checking the complete result bundle."""
import argparse
from pathlib import Path
from statistics import mean, stdev
from decimal import Decimal, ROUND_HALF_UP

from evaluate import ROOT, SEEDS, TARGETS, snapshot_step, records
from audit import audit
from plot import chart


def f(x):
    return str(Decimal(str(x)).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP))


def detail(root, rows):
    lines=["# 5v5 原始 MAPPO 实验记录", "",
        "每个训练种子先运行 10 万联合环境步，再从完整存档增加 40 万步。固定 5v5、L3 规则对手、每局最多 300 步。表中的胜率均以全部对局为分母。己方有存活单位且对方清零记胜，反之记负，同时清零记平，达到上限且双方仍有存活单位记超时。","",
        "## 独立测试","",
        "训练期间从 0 至 999999 随机抽取开局。下表使用 8000000 至 8000199 的 200 个测试开局，各权重共享同一组开局，按各动作分支取最大概率动作。测试只比较预先确定的 10 万和 50 万步权重。","",
        "| 种子 | 步数 | 胜 | 负 | 平 | 超时 | 胜率 | 平均回报 | 平均局长 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    tests=[r for r in rows if r["split"]=="test"]
    for r in sorted(tests,key=lambda a:(a["seed"],a["step"])):
        lines.append(f'| {r["seed"]} | {r["step"]:,} | {r["win"]} | {r["loss"]} | {r["draw"]} | {r["timeout"]} | {r["win_pct"]:.1f}% | {f(r["mean_return"])} | {f(r["mean_steps"])} |')
    lines+=["","四个训练种子等权汇总。± 表示跨种子的样本标准差，百分数的标准差单位为百分点。","",
        "| 权重 | 平均胜率 | 平均负率 | 超时率 | 平均回报 |", "| --- | ---: | ---: | ---: | ---: |"]
    for step in (100000,500000):
        pair=[r for r in tests if r["step"]==step]
        values=[]
        for key in ("win_pct","loss_pct","timeout_pct","mean_return"):
            data=[r[key] for r in pair]
            values.append(f"{f(mean(data))}{'%' if key.endswith('_pct') else ''} ± {f(stdev(data))}")
        lines.append(f"| {step//10000} 万步 | "+" | ".join(values)+" |")
    lines+=["","## 逐开局比较","",
        "每行是同一训练种子的 200 对开局。局长变化本身无法区分更快获胜与更快失败。","",
        "| 种子 | 两次均胜 | 仅 10 万步胜 | 仅 50 万步胜 | 两次均未胜 | 胜率变化（百分点） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for seed in SEEDS:
        folder=root/f"seed_{seed}"/"test"
        a,b=([int(r["result"]=="win") for r in records(folder/f"{s}.csv")] for s in (100000,500000))
        both=sum(x*y for x,y in zip(a,b))
        lines.append(f"| {seed} | {both} | {sum(a)-both} | {sum(b)-both} | {len(a)-sum(a)-sum(b)+both} | {(sum(b)-sum(a))*100/len(a):+.1f} |")
    lines+=["","## 验证集学习曲线","",
        "每个权重在固定的 7000000 至 7000099 共 100 个开局上评估。相同开局的初始状态摘要已逐项校验。每 5 万步取达到这个预算后的第一批更新，横轴以实际步数为准。零步是随机初始化后直接贪心执行的策略。","",
        "![四种子的验证曲线](learning.png)","",
        "| 实际步数 | 42 胜率 | 43 胜率 | 44 胜率 | 45 胜率 | 均值 | 平均回报 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for target in TARGETS:
        group=sorted([r for r in rows if r["split"]=="validation" and r["target"]==target],key=lambda r:r["seed"])
        wins=[r["win_pct"] for r in group]
        score=mean(r["mean_return"] for r in group)
        lines.append(f"| {snapshot_step(target):,} | "+" | ".join(f"{w:.0f}%" for w in wins)+f" | {f(mean(wins))}% | {f(score)} |")
    lines+=["","![各训练种子的负率和超时率](outcomes.png)","",
        "## 训练时采样的动作","",
        "每 5 万步统计在该区间内结束的完整回合。训练时带有探索，策略持续更新。这里的胜率与冻结权重的独立评估分开解读。","",
        "![训练时采样的表现](training.png)","",
        "## 原始数据与权重","",
        "[评估汇总 CSV](metrics.csv) · [训练分段 CSV](training_windows.csv) · [训练与评估命令](../README.md)","",
        "| 训练种子 | 完整存档 | 推理权重 | 训练 | 评估 |",
        "| --- | --- | --- | --- | --- |"]
    for s in SEEDS:
        p=f"seed_{s}"
        lines.append(f"| {s} | [10 万]({p}/resume_100000.pt) · [50 万]({p}/resume.pt) | [阶段]({p}/checkpoints) · [最终]({p}/final.pt) | [回合]({p}/episodes.csv) · [更新]({p}/updates.csv) | [验证]({p}/validation) · [测试]({p}/test) |")
    lines+=["","每个目录中的 summary.json 是训练驱动对续训起点和终点所做的 20 局快速检查，开局从 1000000 开始。学习曲线和最终数字使用上面列出的独立评估文件。所有种子复用同一组开局，不能将 4 × 200 局解释为 800 个独立随机初始场景。",""]
    (root/"README.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT/"results")
    root=parser.parse_args().root
    rows,windows=audit(root)
    chart(rows,root/"learning.png")
    chart(rows,root/"outcomes.png","outcomes")
    chart(windows,root/"training.png","train")
    detail(root,rows)
