# 5v5 反事实基线对照

[种子 42 的 2,000 万步结果](seed42/summary.png) · [测试表](seed42/endpoints.csv) · [验证和测试数据](seed42/evaluations.csv) · [训练耗时与分支数](seed42/cost.csv)

![种子 42 学习曲线与测试结果](seed42/summary.png)

## 从同一份模仿学习权重开始

在全新 Git 克隆的仓库根目录运行。推荐 Python 3.13 和独立虚拟环境。初始化 BC 只需一次，沿用已有的 runs/bc5/bc 时跳过最后一条。

```shell
python -m pip install -r requirements.txt
python setup_env.py
python il_workspace.py bc
```

单独跑一组，默认种子 42，默认累计 2,000 万联合环境步。终止后重跑同一命令会读最新的 resume.pt。可先用单独的目录试跑，避免改变正式训练的批次边界。

```shell
python acf20_train.py short
```

将 short 换为 base 或 learn 即可跑另外两组。在 PowerShell 里用 `$env:AC_SEED="43"` 切换种子，Linux 用 `export AC_SEED=43`。短测试可运行 `python acf20_train.py short --limit 256`，上限是累计步数，须为 16 的倍数。正式训练按 50 万、200 万、1,000 万、2,000 万步分段。若本地存在 runs/air_cf2m 对应组的 200 万步断点，种子 42 首次启动会复制后续训。全新克隆会从 BC 开始。

## 批量训练与评测

单独训练和队列选一种即可，同一种子同一组只能有一个训练进程。以下示例在 PowerShell 中建立 4 个种子的队列，同时运行 2 个训练任务。每个任务有 4 条并行采样轨迹，建议先从 1 到 2 个任务起步。本次实测并发数为 3 到 4。目录内的 deadline.txt 可选，内容为停止训练的 Unix 秒时间戳，默认没有时间限制。

```powershell
New-Item -ItemType Directory -Force runs/air_cf20m
'4' | Set-Content -Encoding ascii runs/air_cf20m/seeds.txt
'2' | Set-Content -Encoding ascii runs/air_cf20m/slots.txt
python acf20_queue.py
```

在两个额外终端分别运行下面两条命令。也可以等队列完成后依次运行。评测读取冻结权重，队列产生 TRAINING_DONE 且所有可用模型评测完毕后退出。手动运行单组时，可在评测完成后按 Ctrl+C 结束等待。重跑评测会复用已完成的分块。

```shell
python acf20_eval.py greedy
python acf20_eval.py sample
```

完成对应种子的三组训练和评测后生成汇总。其他种子可在 42 后追加，例如 42 43 44 45，绘图参数的目录名要对应更改。

```shell
python acf20_report.py 20 42
python acf20_card.py report_20m_42
python acf20_audit.py 42
```

## 修改基线

- [air_cf.py](../air_cf.py) 的 collect 负责采样，branch 计算单步替代结果，q_update 学习动作价值的残差，update 将修正项用于 Actor 优势。保留同一份团队回报训练 Critic。
- base 为 J0，short 每 4 个真实步抽取一个存活智能体重新采样一次动作，其余动作固定。模拟一步，终局用实际回报，否则用下一状态价值估计，累计额外 500 万模拟步。learn 观察其他智能体动作，屏蔽自身动作，对自身各动作头按策略概率取期望，无额外模拟。
- [acf20_train.py](../acf20_train.py) 配置种子、分段和断点。[acf20_fast.py](../acf20_fast.py) 减少几何计算和轨迹复制，[acf20_branch.py](../acf20_branch.py) 仅用于一步分支。改为多步需先禁用该分支优化。设置 AC_FAST=0 可以关闭两项加速，AC_FAST_BRANCH=0 仅关闭单步优化。
- 每组用相同的 BC、原版 L3 和 300 步时限。胜负为 +1 和 −1，超时、平局为 0。每轮 8,192 步，5 次更新，γ 和 λ 为 1。种子 42 沿用已有 200 万步断点，其他种子改变训练开局和动作随机流，同种子三组共享开局序列。模拟分支的抽样日程固定。
- 每点用 200 个固定验证开局。AUC 是按真实训练步数对验证胜率做梯形积分再除以总步数。另用 1,000 个相同测试开局在固定步数比较，胜率包含超时。终点模型与此前按验证集挑选的 J0 分开统计。当前分享的种子 42 仅代表一次训练。

## 直接加载已完成的种子 42 模型

[base.pt](seed42/base.pt) · [short.pt](seed42/short.pt) · [learn.pt](seed42/learn.pt) 是固定 2,000 万步的推理权重。完整的优化器和未结束对局保存在训练机本地。下面演示一次确定性推理。

```python
import torch
from air_cf import Sampler, Terminal, restore
from evaluate import greedy

net = Sampler(29, 101)
ck = torch.load("results_cf20/seed42/short.pt", map_location="cpu", weights_only=True)
restore(net, ck)
net.actor.eval()
env = Terminal()
obs, state = env.reset(13000000)
with torch.inference_mode():
    while not env.result:
        obs, state, reward, done = env.step(greedy(net, obs))
print(env.result, env.steps)
```
