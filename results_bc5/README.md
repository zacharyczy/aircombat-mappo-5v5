# 5v5 行为克隆 + MAPPO

**做反事实基线对照用 [bc.pt](models/bc.pt)，演示对局用 [J0 第 12,058,624 步](models/J0_12058624.pt)。** 前者只训练过 Actor，保留随机初始化的 Critic。后者已经用终局回报微调。两者起点不同。

[模型与指标](#results) · [从 BC 开始新实验](#counterfactual) · [训练和评估协议](#protocol) · [恢复归档](#archive)

![Actor 与 Critic](actor.png)

[矢量图 SVG](actor.svg) · [绘图脚本](../il_actor_graph.py) · [网络定义](../mappo.py) · [局部观测](../combat.py)

五架飞机共享同一个 7,770 参数的 Actor。每架存活飞机只看自己的 29 维观测。最后一个线性层一次输出 26 个 logits，按 13、9、2、2 拆成四组分布，分别采样或取最大项。AC2 屏蔽导弹分支。局部观测下标从 0 开始，`[0:12]` 为本机及相对态势，`[12:21]` 为最近敌机，`[21:26]` 为最近队友，最后三维为剩余时间、机型标志、存活标志。集中式 Critic 仅在训练时提供团队状态价值。

## 快速运行

在自己的 GitHub fork 中克隆仓库，进入项目根目录。以下命令以 PowerShell 和已激活的 Python 3.13 环境为例。需要 Git、网络和 [requirements.txt](../requirements.txt) 中的依赖。脚本固定 [HHMARL 2D 上游提交](https://github.com/IDSIA/hhmarl_2D/tree/d5a23f24bbb3797bb62780f6ac905f78aadbd3b5) 并应用项目的无界面仿真补丁。

```powershell
python -m pip install -r requirements.txt
python setup_env.py
python il_play.py --published --tag J0 --mode greedy --n 10
python il_play.py --published --tag bc --mode sample --n 10
```

`--published` 读取 Git 中的模型并校验 SHA-256，无需恢复训练目录。默认从开局 23,000,000 开始。复核报告中的完整 J0 测试时，指定 `--start 13000000 --n 1000`，分别使用 `--mode greedy` 和 `--mode sample`。验证选出的权重为默认值，加 `--step 20000000` 测末步。

<a id="counterfactual"></a>
## 从同一初始策略开展反事实基线实验

每个实验用独立的工作目录。Git 分支切换会保留被忽略的 `runs/` 目录。下面的 BC 初始化、后面的归档恢复、从头采集示范是三条独立路径，准备脚本遇到已有的 `runs/bc5` 会停止，避免覆盖本地结果。

```powershell
python il_workspace.py bc
python il_test.py
$end = [DateTimeOffset]::UtcNow.AddHours(12).ToUnixTimeSeconds()
python il_finetune.py --tag J0 --limit 8192 --deadline $end
python il_play.py --tag J0 --step 8192 --n 5
```

这次短跑会完成一次完整 PPO 更新。原机首批结束 39 局，24 胜、9 负、1 平、5 超时，24,527 条存活个体记录。跨系统或依赖版本可能出现浮点差异。短跑适合在未改动的副本里检查环境。修改训练逻辑后请在干净目录重新从 BC 起跑，避免读入旧优化器状态。只做正式训练可跳过短跑，初始化 BC 后直接执行下方命令。

| 改动位置 | 当前实现与对照建议 |
|---|---|
| [il_finetune.py](../il_finetune.py) 的 `collect` | 缓冲区已保留逐步的 5 架飞机观测、四分量动作、全局状态和旧策略对数概率。保留整队维度，阵亡飞机行用存活掩码排除。 |
| 同文件的 `update` | 当前将每步团队优势广播给所有存活飞机。要使用个体反事实优势，在展平存活样本前完成逐机计算，再按同一掩码对齐。 |
| [mappo.py](../mappo.py) 的 Critic | 当前输出标量 V(s)。若采用 COMA 式反事实基线，需要能评估不同个体动作的集中式 Q，并在固定其他队友动作时对本机策略取期望。仅广播 V(s) 无法得到这个量。 |
| 训练与恢复 | 保留 BC Actor、对手、终局奖励、训练预算、采样批量和验证开局。新建的价值网络、优化器和配置也要随断点保存。若更换 Critic，单独加载 BC 的 `actor`，按新结构初始化 Critic。 |

参考组的完整训练命令如下。若要对比 J1，将两个命令的 J0 都改为 J1。每组默认上限 2,000 万联合环境步。截止时间取当前时刻后 12 小时，超时会保存实际末步。已完成的短跑若需要继续，请在全新实验副本直接运行完整命令，以免混入短跑的额外检查点和评估记录。

```powershell
$end = [DateTimeOffset]::UtcNow.AddHours(12).ToUnixTimeSeconds()
python il_finetune.py --tag J0 --deadline $end
python il_evaluate.py --tag J0
```

每次更新后原子保存 `runs/bc5/J0/resume.pt`，包含网络、优化器、随机数状态与未结束的轨迹。创建 `runs/bc5/PAUSE` 可要求暂停，移走该标记后用相同训练命令及新截止时间恢复。训练与评估都完成后，请保留原始对照的 [test.csv](test.csv)，单独汇报新方法结果。已有测试开局的结果已公开，进一步调参时只看验证集，并预留新的开局做最终比较。

<a id="results"></a>
## 原版 L3 独立测试

每种模式使用同一批 1,000 个独立开局。胜率以所有对局为分母。J0 与 J1 各自先按 200 个固定验证开局的两种胜率均值选出共同检查点，再测选中模型和末步模型。两者共用训练种子 42，不能用来估计不同训练种子之间的波动。

| 模型 | 确定性胜率 | 采样胜率 | 确定性超时率 | 采样超时率 |
|---|---:|---:|---:|---:|
| Fight 教师脚本 | 73.2%（脚本） | — | 11.7% | — |
| [纯模仿](models/bc.pt) | 72.2% | 66.3% | 16.0% | 15.5% |
| [J0 · 12,058,624](models/J0_12058624.pt) | **87.2%** | **83.0%** | 5.8% | 8.9% |
| [J0 · 20,000,000](models/J0_20000000.pt) | 84.1% | 79.8% | 8.6% | 10.3% |
| [J1 · 14,155,776](models/J1_14155776.pt) | 83.7% | 78.7% | 9.5% | 12.5% |
| [J1 · 20,000,000](models/J1_20000000.pt) | 80.3% | 78.4% | 10.4% | 11.3% |

![固定开局胜率与场均奖励](curves.png)

![非超时胜率与超时率](timeouts.png)

[行为克隆指标](bc_metrics.csv) · [逐点评估](validation.csv) · [测试汇总](test.csv) · [与纯模仿的配对差值](paired.csv) · [审计结果](audit.json)

J0 入选模型确定性动作 872 胜、69 负、1 平、58 超时。采样 830 胜、81 负、0 平、89 超时。排除超时后仍计入平局。相对纯模仿，全部对局胜率分别高 15.0、16.7 个百分点。配对自助重采样区间仅描述开局的不确定性。胜率提升本身不能证明学会了协同分工。

<a id="protocol"></a>
## 训练与评估协议

- **示范**　仅蓝方教师去掉 L3 的随机 Escape，使用 Fight 分支。转向按符号映射至 5、6、7，速度量化到最近档位，学生仍有 13 个转向输出。对手始终保留原版 L3。采集 150 万联合步，得到 4,608,209 条存活个体标签。另留 5,000 步，按交叉熵选择第 24 轮。
- **微调**　J0 每批 8,192 步，J1 每批 32,768 步，均为四条轨迹合计，末批截到预算。γ 和 λ 均为 1，每批优化 5 轮，学习率 0.0003，裁剪 0.2，熵系数 0.01。地图大小 0.3，最多 300 步。每个联合步包含全队同时决策。
- **奖励**　[Terminal.step](../il_finetune.py) 丢弃父类的过程分数，只结算胜 +1、负 −1、超时与同时全灭 0。[reward_env.py](../reward_env.py) 用于复用仿真与事件统计。
- **评估**　验证开局 7,000,000 至 7,000,199，测试开局 13,000,000 至 13,000,999。每组 42 个强化学习检查点，前期加密，之后每 524,288 步测一次并补测末步。同分取较早者。图中第 0 步为纯模仿，横轴不含示范与评估步数。

若要重新生成教师示范，在尚未导入任何结果的副本中执行以下命令，然后运行上面的完整训练。示范数组按块可再生，未上传。顺序采集的分块和随机种子与原来的六进程采集相同。

```powershell
python il_demo.py --worker 0 --workers 1
python il_clone.py
python il_evaluate.py --tag teacher
python il_evaluate.py --tag bc
```

<a id="archive"></a>
## 恢复归档与复核

在另一个干净副本运行 `python setup_env.py` 后执行以下命令。[records.zip](records.zip) 保存逐局记录、所有中间检查点、末步恢复状态与示范统计。脚本按 [manifest.json](manifest.json) 校验文件，将归档与 [models](models/) 中的权重合并到 `runs/bc5/`。恢复归档只用于复核与分析。

```powershell
python il_workspace.py archive
python il_audit.py
python il_report.py
```

审计核对 45,200 局评估记录，并用未加速环境重放其中 33 局。图表重绘至 `runs/bc5/report/`，中文标签需要微软雅黑等中文字体。上游源码在不同系统的换行可能不同，审计兼容 LF 和 CRLF。完整断点恢复仍检查训练时源文件的原始字节。
