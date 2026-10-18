# A 组多长度实验：HPC2 执行记录

用户批准 A01–A08 八组新训练，每组两卡、共 16 卡，均为 LLaMA-3.2-1B-Instruct、seed 11、12 epoch。优先直接使用三个指定 HPC2 容器；HPC2 资源队列同样可用。B 组已有 SIM-CoT 结果不重训，多 seed 扩展仍停止。不会向 HPC3 提交本轮任务。

## 容器分配

按预计耗时分组：大训练集的四组 GSM8K 放在同一 8 卡容器；CommonsenseQA 按相同 token 长度放在两个 4 卡容器。每组独占两个容器内 GPU 编号，DDP 端口全局唯一。

| 容器 | ID | 训练数据 | 方法 | T | CUDA_VISIBLE_DEVICES | 端口 |
| --- | --- | --- | --- | ---: | --- | ---: |
| a800_8 | A01 | GSM8K-Aug | CODI | 16 | 0,1 | 25110 |
| a800_8 | A03 | GSM8K-Aug | CODI+SIRCL | 16 | 2,3 | 25130 |
| a800_8 | A02 | GSM8K-Aug | CODI | 32 | 4,5 | 25120 |
| a800_8 | A04 | GSM8K-Aug | CODI+SIRCL | 32 | 6,7 | 25140 |
| a800_4_4 | A05 | CommonsenseQA-CoT | CODI | 16 | 0,1 | 25150 |
| a800_4_4 | A07 | CommonsenseQA-CoT | CODI+SIRCL | 16 | 2,3 | 25170 |
| a800_4_1 | A06 | CommonsenseQA-CoT | CODI | 32 | 0,1 | 25160 |
| a800_4_1 | A08 | CommonsenseQA-CoT | CODI+SIRCL | 32 | 2,3 | 25180 |

三个容器已验证：共享代码 hash 相同、A800-SXM4-80GB 共 16 张且启动前空闲；共享 .venv 为 torch 2.9.1+cu128、transformers 4.57.5、peft 0.18.1。容器内真实 CUDA 张量运算通过，离线 CommonsenseQA 数据读出 train=8196、validation=1221。

## 实际进程

2026-10-18 00:16（Asia/Shanghai）已启动全部八组正式训练，源码提交 `bd969eb`。各组均已写出实际配置，启动时核对为 2 GPU、batch 32、accumulation 2、12 epoch、seed 11、decoder 关闭。

| 容器 | 实验与后台主进程 PID |
| --- | --- |
| a800_8 | A01=1771；A03=1772；A02=1773；A04=1774 |
| a800_4_4 | A05=1662；A07=1663 |
| a800_4_1 | A06=1663；A08=1664 |

PID 属于各自容器命名空间。汇总监控进程运行于 a800_8，初始 PID=2119；现按用户要求每 30 分钟写入状态，当前 PID 见 `monitor/container_monitor_handle.json`。启动后已逐一确认八组均完成实际优化器步骤，16 卡处于计算状态，未见启动异常。训练结束后入口自动校验最终 checkpoint 并评测。

实际复用缓存过滤后样本数：GSM8K-Aug=383820；CommonsenseQA-CoT=7366。每 epoch 优化器步数分别为 2999 和 58，完整 12 epoch 分别为 35988 和 696 步。

## 启动与记录

代码与数据均使用现有共享目录，无迁移。训练调用现有 `train_llama1b_nodecoder.sh --experiment A01` 等入口。global batch 保持 128 = 2 GPU × batch 32 × accumulation 2；训练目标与已批准参数见 [审批单](length_gap_approval_2026-10-17.md)。固定评测第 12 epoch 的最终 checkpoint，GSM8K 每模型四份数据集评测，CommonsenseQA 每模型一份，共 20 份最终评测。

`container_codi_length_gaps.py` 只负责此次固定分配、脱离 SSH 会话运行、记录 PID/源码 hash/状态心跳，以及汇总监控。现有 Slurm 自动晋级入口不适用于容器进程，本轮未启动它。各任务失败后记录退出码，不自动改参重训。

在相应容器内，从仓库根目录执行一次（会检查 GPU 空闲、端口与重复运行）：

```bash
source CODI/config.env
source .venv/bin/activate
python CODI/train_on_gsm8k_dataset/container_codi_length_gaps.py launch --container a800_8
# 两个四卡容器分别使用 --container a800_4_4 和 --container a800_4_1
```

当前实验树：`CODI_rebuttal_runs/rebuttal_20260325/length_gap_A_12ep_seed11_2gpu_20261018_v1/`。

- `container_handles/<container>.json`：精确 PID、GPU UUID、源码 hash、主机与各任务日志。
- `container_logs/A01.log` 等：后台主日志。
- `container_status/A01.json` 等：运行状态、退出码、30 秒心跳。
- `runs/A01/resolved_config.json` 等：实际训练配置、命令、环境与 checkpoint 审计。
- `outputs/`：最多保留最近两个 epoch checkpoint；`evaluation/A01/final_epoch/` 等：最终评测。
- `cache/cache_reuse_manifest.json`：本次复用的既有 tokenized 数据、样本数与链接；数学缓存仅规范化相同模型的路径别名，不改变数据或过滤参数。
- `monitor/STATUS.md`：每 30 分钟更新的八任务状态与进度；`container_monitor.log` 为持久监控日志。训练入口的状态心跳及完成后评测不受巡检间隔影响。

本地验证：A 组全部配置与旧六 token 配置的参数检查、互斥 GPU 与端口映射检查、Slurm spool 根目录和重复提交审批锁回归检查；使用模拟训练/评测后端完成两个训练域的完整启动及产物审计，缓存写入成功/中断回归验证。正式运行的容器与进度以实验树中的实时记录为准。

后续已按用户明确要求提交 [四卡 HPC2 队列任务](length_gap_A_four_gpu_2026-10-18.md)，作业数组 `13158897`；当前八组容器任务继续运行。此前等待中的四卡容器接续进程已停止。
