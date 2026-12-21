# 复现 200 万步原始 MAPPO 实验

先完成 [README 环境准备](README.md)。[两种胜率曲线及结果](results_2m/README.md)使用同一批冻结策略。分母为全部对局时，超时计入未胜。另一种分母只去掉超时，仍然包含平局。四个训练种子的曲线分别计算，合并曲线按总胜局数除以合并后的分母计算。每个点都同时保存分子与分母。

## 查看已有结果

```bash
python audit_long.py --root results_2m
python win_curves.py --root results_2m --out runs/figures2m
```

[逐点记录](results_2m/report/rates.csv) 包含验证和测试两类开局，标签为 validation 和 test。0 至 50 万步读取 results，后续读取 results_2m。每个种子有约 5 万步间隔的轻量模型以及最终完整存档。训练曲线与独立测试开局分开。诊断使用已评估过的测试回合重放，未重复计入评估局数。

| 种子 | 200 万步完整存档 | 轻量权重 | 训练回合 | 验证集 | 独立测试 |
| --- | --- | --- | --- | --- | --- |
| 42 | [resume.pt](results_2m/seed_42/resume.pt) | [final.pt](results_2m/seed_42/final.pt) | [episodes.csv](results_2m/seed_42/episodes.csv) | [各检查点](results_2m/seed_42/validation) | [200 局](results_2m/seed_42/test/2000000.csv) |
| 43 | [resume.pt](results_2m/seed_43/resume.pt) | [final.pt](results_2m/seed_43/final.pt) | [episodes.csv](results_2m/seed_43/episodes.csv) | [各检查点](results_2m/seed_43/validation) | [200 局](results_2m/seed_43/test/2000000.csv) |
| 44 | [resume.pt](results_2m/seed_44/resume.pt) | [final.pt](results_2m/seed_44/final.pt) | [episodes.csv](results_2m/seed_44/episodes.csv) | [各检查点](results_2m/seed_44/validation) | [200 局](results_2m/seed_44/test/2000000.csv) |
| 45 | [resume.pt](results_2m/seed_45/resume.pt) | [final.pt](results_2m/seed_45/final.pt) | [episodes.csv](results_2m/seed_45/episodes.csv) | [各检查点](results_2m/seed_45/validation) | [200 局](results_2m/seed_45/test/2000000.csv) |

## 从 50 万步重跑

```bash
python extend.py --seed 42
python eval_long.py --seed 42
python diagnose_baseline.py --seed 42 --steps 100000 500000 2000000
```

对 43、44、45 依次重复上述步骤。也可在训练时单独启动第二条命令，评估在独立进程中等待检查点。监测开局种子保持不变。每个训练进程只使用一个 CPU 线程。四个种子完成后执行以下命令生成检查结果、CSV、图和简报。

```bash
python long_report.py
```

训练中的预览命令为 `python win_curves.py --partial --out runs/preview2m`。多种子尚未全部评估的点会暂时留空。实验输出默认写入 runs/plain2m，不会覆盖 results 或 results_2m。

### 暂停和继续

`extend.py` 复用 [MAPPO](mappo.py) 和 [环境适配器](combat.py)，沿用每次 512 个联合步的更新，最后一批按剩余步数截断。每约 1 万步替换一次完整存档，每约 5 万步额外保存一份轻量权重。完整存档含 Actor、Critic、两个优化器、随机状态、当前回合开局及已执行动作，恢复时会重建并核对状态。

如需暂停，在运行中的实验根目录 runs/plain2m 创建一个名为 PAUSE 的空文件。训练在本批更新后保存并退出，评估在检查点之间停止。继续时把自己创建的标记改名，再次运行上面的训练和评估命令。脚本读取最新的 resume.pt，跳过已经核验的评估文件。突然中断时可从最近一次已写完的存档继续。

### 从 200 万步往后跑

如需在不修改算法的情况下继续，下面的示例从种子 42 的 200 万步存档再训练 1 万步，输出使用新目录。修改算法或环境时请保留基线，建立单独实验。

```bash
python experiment.py --seed 42 --resume results_2m/seed_42/resume.pt --steps 2010000 --out runs/next2m42
```
