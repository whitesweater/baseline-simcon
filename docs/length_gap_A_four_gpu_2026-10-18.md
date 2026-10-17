# A 组四卡接续运行

用户要求现有八组两卡任务继续运行；CommonsenseQA 完成后复用空出的整个四卡容器，加速较长的 GSM8K 实验，允许与现有训练重复。HPC2 Slurm 队列也获授权；此次选择用户已经提供的容器直接自动接续，避免依赖队列等待时间。

## 显存与利用率实测

2026-10-18 00:29（Asia/Shanghai）在三个容器中连续采样 3 次、间隔 3 秒。16 张 A800-SXM4-80GB 均有训练进程。下表是当前占用及三次瞬时 GPU 利用率范围，不代表长期平均利用率或历史峰值。

| 训练域 / 长度 | 每卡显存占用 | 利用率范围 |
| --- | --- | --- |
| GSM8K T16 | 61.6–67.5 GiB / 80 GiB | 32–100% |
| GSM8K T32 | 59.3–70.9 GiB / 80 GiB | 31–91% |
| CommonsenseQA T16 | 53.5–54.6 GiB / 80 GiB | 31–100% |
| CommonsenseQA T32 | 56.4–57.6 GiB / 80 GiB | 31–100% |

原始逐卡读数：两卡实验树 `monitor/gpu_occupancy_20261018.json`。

## 固定接续计划

| 容器 | 等待原有任务 | 第一个四卡任务 | 后续候选 |
| --- | --- | --- | --- |
| a800_4_4 | A05、A07 的训练及最终评测结束 | A02：GSM8K CODI T32 | A01：GSM8K CODI T16 |
| a800_4_1 | A06、A08 的训练及最终评测结束 | A04：GSM8K CODI+SIRCL T32 | A03：GSM8K CODI+SIRCL T16 |

最长的 T32 优先。只有对应两个原任务均到达终态、四张卡占用均不超过 512 MiB 且没有 GPU 计算进程，才启动下一组。原任务仍在评测时不会提前复用 GPU。原任务失败也保留全部产物，不修改原任务。

后续候选若原两卡版本已经成功完成，则直接跳过；该规则仅看成功状态，不根据测试集精度选择。四卡版本失败后记录退出码并停止对应接续，不自动改参重训。

最多在两个四卡容器各同时运行一组新任务。原 8 卡 GSM8K 容器保持运行，总占用仍为 16 卡。

## 训练口径与隔离

- 4 GPU × per-GPU batch 32 × accumulation 1 = global batch 128。
- seed 11、12 epoch、lr 0.0008、LoRA r128/alpha32、decoder=False、T16/T32、SIRCL R6/R10、lambda 0.05 等保持原批准配置。
- 独立实验树：`CODI_rebuttal_runs/rebuttal_20260325/length_gap_A_12ep_seed11_4gpu_20261018_v1/`。
- 复用相同模型与分词数据缓存，GSM8K 过滤后 383820 条，目标 35988 optimizer steps。
- 最终 epoch checkpoint 与四份数学数据集评测保留原有审计要求。

`train_codi_length_gaps_four_gpu.py` 校验原两卡启动文件 SHA256，从该固定版本生成四卡执行快照，仅改 GPU 数、梯度累积与独立路径。不会编辑正在运行的原启动文件或模型/训练核心代码。生成快照存入新实验树 `code/`，训练命令和实际参数存入 `runs/<ID>/`。

`defer_codi_four_gpu.py` 分别在两个四卡容器作为后台进程运行，每 30 秒记录心跳；等待结束后自动启动，随后监督四卡任务退出状态。

监控入口：新实验树 `monitor/deferred_a800_4_4.md` 和 `monitor/deferred_a800_4_1.md`，对应 JSON 含 PID、hostname、等待列表、当前任务及退出码；后台日志为 `monitor/dispatcher_<container>.log`，训练日志为 `container_logs/<ID>.log`。

验证：逐项对比四卡与两卡的全部训练参数，确认仅资源与独立输出路径变化；覆盖原任务未结束、显存仍占用、有残留计算进程及 GPU 数量不足时禁止接续的条件。正式四卡训练在前序任务完成后执行。

## 已运行的接续进程

2026-10-18 00:34（Asia/Shanghai）两个后台接续进程已启动并核验存活：a800_4_4 PID=3109，a800_4_1 PID=3104，父进程均为容器 init。当前状态为 `waiting_for_commonsense`，尚未占用 GPU；心跳每 30 秒更新。启动代码提交为 `2c05568`。原八组继续推进训练，原两卡启动文件 SHA256 校验保持一致。当前没有另外新增 Slurm 作业。
