# 二维空战 5v5 · 原始 MAPPO

蓝方 5 个智能体共享 Actor，红方使用固定 L3 规则。实验用 [IDSIA/HHMARL 2D](https://github.com/IDSIA/hhmarl_2D/tree/d5a23f24bbb3797bb62780f6ac905f78aadbd3b5) 的低层仿真和自有 5v5 适配器，训练中保留原始团队得分。仓库只包含原始 MAPPO 基线。

**当前版本**　训练种子 42、43、44、45 的 10 万步完整存档已提供。50 万步续训和独立评估正在进行。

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

从 10 万步继续到累计 50 万步，每约 1 万步保存一次轻量权重。改变训练种子时同时改存档路径。

```bash
python experiment.py --seed 42 --resume results/seed_42/resume_100000.pt --steps 500000 --interval 10000 --out runs/continued42
```

只评估 10 万步策略，输出按局记录。训练进程与外部评估进程互相独立。

```bash
python evaluate.py --seed 42 --targets 100000 --splits validation --out runs/check42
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

## 如何接着开发

- [combat.py](combat.py) 处理 5v5 出生、观测、奖励和结束条件。每个进程只运行一个模拟器。固定 L3 指固定决策规则，脚本仍有随机性，每个场景使用对应的独立随机流。
- [mappo.py](mappo.py) 实现共享策略、集中式团队 Critic、团队 GAE 与逐智能体 PPO 裁剪。Actor 使用 29 维局部观测，Critic 使用 101 维团队状态。动作分支为 13、9、2、2，死亡样本和 AC2 无效分支不参与策略损失。
- [experiment.py](experiment.py) 负责每 512 个联合环境步更新一次，单批全量优化 5 轮，两层 64 单元 tanh，Adam 学习率 0.0003，折扣 0.99，GAE 系数 0.95，裁剪 0.2，熵系数 0.01，梯度范数上限 0.5。一个联合环境步是整个队伍同时决策一次。
- 轻量检查点只含网络及配置。续训存档还保留两个优化器、采样器状态、历史记录和当前回合动作。恢复时会重放当前回合并检查状态。只有信任来源的模型才应加载。
- 续训校验绑定原始源码、种子、队伍规模、回合上限和对手等级。修改算法或环境后，建议在独立分支使用相同种子和预算从头训练，结果写到新目录。原始基线放在 results 中，不要用新方法覆盖它。

## 来源

环境和自带资源在上游仓库维护，子模块锁定提交 `d5a23f2`。本项目的 MAPPO 核心沿用[中期粒子项目的训练实现](https://github.com/zacharyczy/mpe2-simple-tag-tutorial/tree/be7482db854492ba503af07412f3967cc515f3df)，适配多分支离散动作和存活掩码。上游 MAPPO 许可见 [third_party/MAPPO_LICENSE](third_party/MAPPO_LICENSE)。

