# CommonsenseQA 半径测量与参数搜索

新一轮搜索只训练 SIM-CoT+SIRCL / CODI+SIRCL，固定 15 epoch。现有基线直接复用，原数学任务、Slurm 数组 13158897、已启动的 CODI lambda=0.1 / 12 epoch 任务继续运行。

## 实测半径

从过滤后的 7366 条训练数据中，以 seed 11 固定抽取 512 条。八个模型使用完全相同的 encoder token IDs（包含 BOT），排除初始问题状态，测递归状态 h1..hT 在投影前到每题均值中心的欧氏距离。模型 eval、BF16，几何统计 FP32；位置与训练损失一致。

| 方法 | T | 原版平均半径 | 上一轮 SIRCL 平均半径 | 原版中位数 | SIRCL 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SIM-CoT | 16 | 14.807 | 2.473 | 9.605 | 2.247 |
| SIM-CoT | 32 | 9.801 | 3.402 | 6.869 | 3.034 |
| CODI | 16 | 13.913 | 2.026 | 8.655 | 1.854 |
| CODI | 32 | 9.318 | 2.822 | 6.773 | 2.457 |

上一轮 SIRCL 为 lambda=0.05、T16/T32 的 R=6/10。SIM-CoT checkpoint 为 10 epoch，CODI 为 12 epoch；各自原版与 SIRCL 的预算相同。

在校准样本上，原版 T16 在 R=6 下的活跃比例为 100%，T32 在 R=10 下约 16–19%；上一轮 SIRCL 的测得状态全部已在阈值内。轨迹收缩明显，但这本身不能证明精度提升，因此同时探索更低 lambda 和较宽松 R。

SIRCL 损失为 `lambda * mean(max(distance - R, 0))`。数据与图在实验树的 `calibration/radius_summary.csv`、`radius_cdf.png`、`radius_cdf.pdf` 及 `probes/<model>/state_metrics.csv`，采样清单和源缓存 hash 也已保留。

## 参数范围

第一阶段为 48 组：两个方法 × 两个长度 × lambda={0.025, 0.05, 0.1, 0.2} × 三个 R。

| 方法 | T | 候选 R |
| --- | ---: | --- |
| SIM-CoT+SIRCL | 16 | 6、9.5、22 |
| SIM-CoT+SIRCL | 32 | 7、10、14 |
| CODI+SIRCL | 16 | 6、8.5、21 |
| CODI+SIRCL | 32 | 7、10、13 |

R 来自原值、基线中位数、基线 P90，后两者取整到 0.5。先执行 SIM-CoT lambda=0.1 / 原 R 的两个参照配置。

每组固定 seed 11、15 epoch、global batch 128 = 2 GPU × batch 32 × accumulation 2，目标 870 optimizer steps。SIM-CoT decoder=True，CODI decoder=False；其余学习率、LoRA、projector、数据过滤沿用原协议。

每个方法/长度完成粗筛后，在最佳验证精度点附近分别搜索 lambda×0.5、lambda×1.5、R×0.8、R×1.2，去掉已有组合，最多追加 16 组。参数搜索最多 64 组。全部评测固定 epoch 15 最终 checkpoint，以同一 1221 条 CommonsenseQA validation 选参，保留完整 trial 表。

历史基线为 10/12 epoch，新搜索为 15 epoch；汇报时保留预算差异，不将差异全部归因于 SIRCL。根据用户后续 goal 授权，某方法/长度完成搜索后，继续用其最佳参数补独立 seed（先 1、22，再 33、44…）。不恢复原 HPC3 多 seed 流程。

## 调度与巡检

两个四卡容器分别放 T16、T32，每两张卡作为独立 worker。空闲 0,1 卡先运行；2,3 卡等待已运行 CODI 任务释放后自动接上。八卡容器也有四个等待 worker，原数学任务结束后复用相应卡对。现有任务均不停止。

SIM-CoT 首次两卡尝试出现 decoder 未用参数的 DDP 错误，失败记录保存在 `failed_attempts/`；已为 SIM-CoT 启用 `ddp_find_unused_parameters=True` 并重新排队，CODI 保持 False。这只修改分布式未用参数检测。

按用户要求，每 30 分钟巡检，巡检之间实际执行 `sleep 1800`。检查旧任务、队列、worker、已保存权重与结果；补细搜或最优参数多 seed。训练 worker 按已批准队列自动接续，减少卡空闲。

实验树：`CODI_rebuttal_runs/rebuttal_20260325/commonsense_radius_search_15ep_20261018_v1/`。

- `probe_manifest.json`、`calibration/train_encoder_inputs_512.json`：测量权重及精确输入。
- `search_plan.json`：逐项参数、搜索阶段和 seed。
- `workers/`、`trial_states/`：卡对/任务的 PID、状态和心跳。
- `trials/<trial>/`：实际协议、启动快照、训练配置、权重、最终评测。
- `monitor/STATUS.md`、`search_results.csv`、`best_models.json`：进度、完整结果与最佳参数。
- `monitor/external_status.json`、`completed_external_results.json`、`slurm_queue.txt`、`alerts.json`：原任务及产物巡检。

## 2026-10-18 08:43：补充最大半径与宽边界试验

前面的平均半径是所有 latent 距离的平均。另按每条轨迹先取最大距离、再跨样本汇总，结果如下（同一批 512 条训练输入）：

| 方法 | T | 基线最大半径均值 | 旧 SIRCL 最大半径均值 | 新边界 R |
| --- | ---: | ---: | ---: | ---: |
| SIM-CoT | 16 | 85.893 | 4.480 | 86 |
| SIM-CoT | 32 | 71.845 | 7.681 | 71.5 |
| CODI | 16 | 82.908 | 3.854 | 83 |
| CODI | 32 | 64.557 | 8.352 | 64 |

基线的最远点在 512/512 条轨迹中均为第一个递归 latent。新 R 来自各自每轨迹最大距离的中位数（取整到 0.5）；在已训练基线的校准输入中，约 45–53% 的轨迹仍有状态超出该 R。这是原先 pooled-state P90 范围外的不同约束区间，先测试结果，不预设它一定更好。

因此保留原 48 组完整矩阵，额外添加四个单点 pilot：固定 lambda=0.1、15 epoch，只改变上述 R。粗筛总数为 52，最多再加 16 组细搜，即参数搜索上限从 64 扩至 68；GPU 配额不变。四个 pilot 已放入尚未启动队列前端，不改变已运行任务。

宽边界 pilot 的 lambda 暂时锁定；若它成为细搜中心，先只探索其附近 R，避免约束可能不活跃时盲目重复改变 lambda。训练中是否观察到轨迹约束生效将单独检查，不把近似无约束的结果当作已经证明 SIRCL 增益。

完整统计在实验树 `calibration/trajectory_max_radius_summary.csv/.json`，追加设计在 `search_plan.json` 的 `wide_radius_extension` 中，原计划快照保存在 `monitor/queue_history/`。
