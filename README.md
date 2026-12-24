# 二维空战 5v5 · MAPPO 与模仿学习

## 反事实基线对照

[最新训练代码与复现步骤](results_cf20/README.md) · [种子 42 的 2,000 万步对比图](results_cf20/seed42/summary.png) · [模型和统计表](results_cf20/seed42/)

三组从同一份模仿策略出发，比较原始 J0、高频短期反事实和学习型反事实。运行入口为 `acf20_train.py`，算法实现见 `air_cf.py`。

## 行为克隆 + MAPPO

在原版 L3 的 1,000 个独立开局中，J0 验证选出的模型取得 **87.2% 确定性胜率、83.0% 采样胜率**。J0、J1 各训练 2,000 万联合环境步，均从同一份 150 万步示范训练出的策略出发。两个配置共用一个训练种子。

[实验说明与复现命令](results_bc5/README.md) · [反事实基线接入](results_bc5/README.md#counterfactual) · [模型文件](results_bc5/models/) · [学习曲线](results_bc5/curves.png) · [独立测试数据](results_bc5/test.csv)

![5v5 共享 Actor 与集中式 Critic](results_bc5/actor.png)

## 原始 MAPPO 基线

蓝方 5 个智能体共享 Actor，红方使用固定 L3 规则。实验用 [IDSIA/HHMARL 2D](https://github.com/IDSIA/hhmarl_2D/tree/d5a23f24bbb3797bb62780f6ac905f78aadbd3b5) 的低层仿真和自有 5v5 适配器，训练中保留原始团队得分。下文保留早期原始奖励基线的记录，奖励和训练预算与上面的模仿实验不同。

[完整实验记录](results/README.md) · [每个种子的评估数据](results/metrics.csv) · [分段训练数据](results/training_windows.csv) · [胜负和超时](results/outcomes.png) · [训练采样曲线](results/training.png)

## 200 万步续训

[两种胜率口径与奖励复核](results_2m/README.md) · [模型、续训和复现](LONG_RUN.md) · [逐点数据](results_2m/report/rates.csv)

四个种子均从 50 万步原始 MAPPO 存档续训至 200 万步。沿用同一组独立测试开局，每个种子 200 局。剔除超时后按四个种子的总胜局数除以总非超时局数计算，保留平局。

| 累计步数 | 胜 / 负 / 平 / 超时 | 全部对局胜率 | 剔除超时后的胜率 | 平均团队回报 |
| --- | --- | ---: | ---: | ---: |
| 10 万 | 32 / 463 / 0 / 305 | 32/800 = 4.00% | 32/495 = 6.46% | −7.04 |
| 50 万 | 21 / 136 / 0 / 643 | 21/800 = 2.63% | 21/157 = 13.38% | −6.00 |
| 200 万 | 19 / 19 / 0 / 762 | 19/800 = 2.38% | 19/38 = 50.00% | −3.47 |

**解释**　训练延长后总胜局数没有增加。200 万步时 95.25% 的对局超时，只剩 38 局进入条件胜率的分母。该指标对少数结果很敏感。下图来自另一批固定验证开局，每个点四个种子各评估 100 局。

![全部对局](results_2m/report/all_games.png)

![剔除超时](results_2m/report/non_timeout.png)

## 50 万步结果

训练种子 42、43、44、45 各完成 50 万个联合环境步。每个模型使用相同的 200 个独立测试开局，比较预先指定的 10 万步和 50 万步权重。每个阶段四个种子合计 800 局。胜、负、平、超时都计入分母。

| 步数 | 胜 / 负 / 平 / 超时 | 平均胜率 | 平均负率 | 超时率 | 平均团队回报 |
| --- | --- | ---: | ---: | ---: | ---: |
| 10 万 | 32 / 463 / 0 / 305 | 4.00% | 57.88% | 38.13% | −7.04 |
| 50 万 | 21 / 136 / 0 / 643 | 2.63% | 17.00% | 80.38% | −6.00 |

**结论**　同一批开局中，只有种子 43 的胜率上升。50 万步模型的平均回报提高、失败减少，超时比例明显上升。当前数据没有显示继续训练带来稳定的胜率提升。结果只覆盖固定 L3 对手。

![5v5 原始 MAPPO 学习曲线](results/learning.png)

曲线使用另一批固定的 100 个验证开局，初始化时及每约 5 万步测一次，虚线为四个种子的均值。验证与测试开局互不重叠，因此图中 50 万步的验证胜率 3.75% 和上表独立测试胜率 2.63% 会有差异。各组共 4,400 局验证和 1,600 局独立测试。详见[按实际步数汇总的结果](results/README.md)。

## 从 fork 启动

GitHub 上选择 Fork，再克隆自己的副本。使用 Git 克隆，环境依赖固定的 Git 子模块。下面以原仓库地址为例。Windows 实测使用 CPython 3.13.12 及 CPU 版 PyTorch，推荐用独立虚拟环境。

```bash
git clone https://github.com/zacharyczy/aircombat-mappo-5v5.git
cd aircombat-mappo-5v5
python -m venv .venv
```

PowerShell 中运行 `.\.venv\Scripts\Activate.ps1`。在 macOS 或 Linux 中运行 `source .venv/bin/activate`。激活后执行以下命令。

```bash
python setup_env.py
python -m pip install -r requirements.txt
python -m unittest -v test_combat test_mappo
```

[setup_env.py](setup_env.py) 会自动初始化 [upstream](https://github.com/IDSIA/hhmarl_2D/tree/d5a23f24bbb3797bb62780f6ac905f78aadbd3b5)，检查提交并应用 [headless.patch](headless.patch)。可重复执行，已存在的未知修改会保留并提示。Git 显示子模块有 3 个文件改动是预期现象。补丁让底层模拟器不依赖 Ray 和地图绘图组件，单独控制对手的随机数，并处理多机情况下的同队单位检查。

### 运行第一个实验

先做短训练，核对环境和依赖。每次指定一个新的输出目录，已有实验不会被覆盖。

```bash
python experiment.py --seed 42 --steps 2048 --out runs/smoke42
```

### 从训练好的模型继续

`--steps` 表示目标总步数。下面两个命令任选一个。第一个示例从公开的 50 万步存档继续 1 万步，第二个从 10 万步存档复现后 40 万步。改变训练种子时同时改存档路径。每约 1 万步保存一次轻量权重，完整续训文件在任务达到目标步数后写入。

```bash
python experiment.py --seed 42 --resume results/seed_42/resume.pt --steps 510000 --interval 10000 --out runs/next42
```

```bash
python experiment.py --seed 42 --resume results/seed_42/resume_100000.pt --steps 500000 --interval 10000 --out runs/continued42
```

### 只看模型效果

无需重新训练。下面的命令用相同 100 个验证开局比较两个模型，输出按局记录。训练进程与外部评估进程互相独立。

```bash
python evaluate.py --seed 42 --targets 100000 500000 --splits validation --out runs/check42
```

## 复现实验

原始实验分两段运行。第一段在 100000 步处以较短的最后一批结束。复现这次结果时保留这个更新边界。以下以种子 42 为例，其他三个种子分别替换为 43、44、45。使用同一代码和依赖版本，跨系统可能存在浮点差异。

```bash
python experiment.py --seed 42 --steps 100000 --interval 10000 --out runs/first42
python experiment.py --seed 42 --resume runs/first42/resume.pt --steps 500000 --interval 10000 --out runs/second42
python collect.py --seed 42 --first runs/first42 --second runs/second42 --out runs/repro/seed_42
python evaluate.py --seed 42 --folder runs/repro/seed_42 --out runs/repro/seed_42
```

新实验可在第二段结束前开启评估。在另一个已激活的终端执行以下命令，等待每个检查点最多 3600 秒。脚本只读取已写入完成的权重。

```bash
python evaluate.py --seed 42 --previous runs/first42 --folder runs/second42 --out runs/repro/seed_42 --wait 3600
```

## 画图与校验

```bash
python plot.py --root results --out runs/figures
python verify.py --seed 42
```

第一条命令读取完整实验的 CSV、配置和模型，核对每次更新、每局结果、开局配对及续训状态后画图。绘图脚本在找不到合适的中文字体时会使用英文。第二条命令用标准 MAPPO.act 接口重新执行种子 42 每组评估的第一局，去掉 `--seed 42` 即可校验四个种子。

若按上面的步骤重跑了全部四个种子，可使用 `python summarize.py --root runs/repro` 生成自己的汇总表、学习曲线和 Markdown 报告。训练期间用 `python plot.py --root runs/repro --partial` 预览，只有四个种子均已完成的评估点才会出现。不要混用不同实验的输出目录。

## 如何接着开发

- [combat.py](combat.py) 处理 5v5 出生、观测、奖励和结束条件。每个进程只运行一个模拟器。固定 L3 指固定决策规则，脚本仍有随机性，每个场景使用对应的独立随机流。
- [mappo.py](mappo.py) 实现共享策略、集中式团队 Critic、团队 GAE 与逐智能体 PPO 裁剪。Actor 使用 29 维局部观测，Critic 使用 101 维团队状态。动作分支为 13、9、2、2，死亡样本和 AC2 无效分支不参与策略损失。
- [experiment.py](experiment.py) 负责每 512 个联合环境步更新一次，单批全量优化 5 轮，两层 64 单元 tanh，Adam 学习率 0.0003，折扣 0.99，GAE 系数 0.95，裁剪 0.2，熵系数 0.01，梯度范数上限 0.5。一个联合环境步是整个队伍同时决策一次。
- 轻量检查点只含网络及配置。续训存档还保留两个优化器、采样器状态、历史记录和当前回合动作。恢复时会重放当前回合并检查状态。只有信任来源的模型才应加载。
- 续训校验绑定原始源码、种子、队伍规模、回合上限和对手等级。修改算法或环境后，建议在独立分支使用相同种子和预算从头训练，结果写到新目录。原始基线放在 results 中，不要用新方法覆盖它。

## 来源

环境和自带资源在上游仓库维护，子模块锁定提交 `d5a23f2`。本项目的 MAPPO 核心沿用[中期粒子项目的训练实现](https://github.com/zacharyczy/mpe2-simple-tag-tutorial/tree/be7482db854492ba503af07412f3967cc515f3df)，适配多分支离散动作和存活掩码。上游 MAPPO 许可见 [third_party/MAPPO_LICENSE](third_party/MAPPO_LICENSE)。
