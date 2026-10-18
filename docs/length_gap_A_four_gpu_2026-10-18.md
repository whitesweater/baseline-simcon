# A 组四卡 HPC2 队列任务

2026-10-18 00:43（Asia/Shanghai）已向 **HPC2 Slurm** 提交四个独立的四卡 GSM8K 训练副本，作业数组 **13158897**。原容器中的八组两卡训练继续运行。此前新增的容器接续进程 a800_4_4 PID 3109、a800_4_1 PID 3104 已停止，状态记录为 `cancelled_replaced_by_slurm`，没有启动四卡容器训练。

## 队列任务

| 数组任务 | 实验 | 方法 | T | GPU |
| --- | --- | --- | ---: | ---: |
| 13158897_0 | A02 | CODI | 32 | 4 |
| 13158897_1 | A04 | CODI+SIRCL | 32 | 4 |
| 13158897_2 | A01 | CODI | 16 | 4 |
| 13158897_3 | A03 | CODI+SIRCL | 16 | 4 |

集群为 `hkuhpc-ai`（HPC2），partition/account/QoS 为 `i64m1tga800u` / `root` / `i64m1tga800u`。每任务申请单节点 A800 × 4、32 CPU、200G 内存、72 小时；数组最多四任务并发，即队列新增申请最多 16 GPU。

提交后 `scontrol` 已核对四个任务的 ReqTRES 与资源形状。首次核验时 A02 已在 `gpu1-38` 运行，实际分配 4 GPU、32 CPU、200G 内存；其余三组因 `Resources` 排队。A02 已通过计算节点内 CUDA 与四卡可见性检查，并写出实际四卡配置。状态会持续变化，以实时监控为准。

## 训练口径与隔离

- LLaMA-3.2-1B-Instruct、seed 11、12 epoch、decoder=False、GSM8K-Aug。
- 4 GPU × per-GPU batch 32 × accumulation 1 = global batch 128。
- lr 0.0008、LoRA r128/alpha32、T16/T32、SIRCL R6/R10、lambda 0.05 等保持原批准配置。
- 独立实验树：`CODI_rebuttal_runs/rebuttal_20260325/length_gap_A_12ep_seed11_4gpu_20261018_v1/`。
- 复用相同模型与分词缓存，GSM8K 过滤后 383820 条，目标 35988 optimizer steps。
- 固定最终 epoch checkpoint，自动评测 GSM8K/SVAMP/GSM-Hard/ASDiv，不按测试集结果挑 checkpoint。

`train_codi_length_gaps_four_gpu.py` 校验原两卡启动文件 SHA256，生成独立四卡执行快照，仅改变 GPU 数、梯度累积与独立路径。原两卡启动文件及模型/训练核心代码保持原样。快照和 provenance 保存到新实验树 `code/`，实际配置及命令保存到 `runs/<ID>/`。

## 运行与监控入口

- `monitor/slurm_submission.json`：准确 sbatch 命令、数组 ID、提交时间与源码提交。
- `monitor/queue_before_submission.txt`：提交前队列快照。
- `monitor/SLURM_STATUS.md`：按用户要求每 30 分钟更新队列与 accounting 状态。
- `monitor/slurm_monitor.log`：持久监控日志；监控进程运行于 HPC2 mgmt-3，初始 PID 为 2457971，当前 PID 见 `monitor/slurm_monitor_handle.json`。
- `logs/slurm/codi-A-4gpu_13158897_<task>.out/.err`：数组各任务日志。
- `runs/<ID>/resolved_config.json` 与 `runs/<ID>/logs/launcher.log`：实际配置和训练/评测进度。
- `evaluation/<ID>/final_epoch/`：固定最终 checkpoint 的评测产物。

```bash
squeue -r -j 13158897 -o '%i|%P|%j|%T|%C|%b|%M|%R'
scontrol show job 13158897_0
```

验证：四个任务的 dry-run、Shell 语法、四卡与两卡训练参数逐项对比；实际 Slurm spool 工作目录正确，首任务已通过四卡 CUDA 检查并开始模型加载。完整训练和评测为后台长任务。

## 此前显存与利用率采样

2026-10-18 00:29 在三个原容器连续采样三次、间隔三秒：GSM8K T16 每卡 61.6–67.5 GiB，T32 59.3–70.9 GiB；CommonsenseQA T16 53.5–54.6 GiB，T32 56.4–57.6 GiB。每卡总显存 80 GiB，16 张卡均有训练进程，短时利用率 31–100%。原始读数在两卡实验树 `monitor/gpu_occupancy_20261018.json`。这些读数不代表长期平均或历史峰值。
