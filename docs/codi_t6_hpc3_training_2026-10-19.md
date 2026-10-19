# HPC3：6-token CODI 配对重训

**后续更新：本页为初始 GC=True 轮次的协议与作业记录。当前关闭梯度检查点、增大 microbatch 的配对训练及新作业号见 [GPU 优化记录](codi_t6_gpu_optimization_2026-10-19.md)，不可继续把本页旧 ETA/作业号当作实时状态。旧产物完整保留。**

2026-10-19 按用户确认的范围提交 6 组，所有任务使用 4 GPU、32 CPU、200G 内存，seed 11；不扩展多 seed 或参数搜索。

| ID | 作业号 | 模型 | 训练集 | 方法 | Epoch |
| --- | --- | --- | --- | --- | ---: |
| C01 | 737455 | Qwen3-0.6B-Base | CommonsenseQA | CODI | 15 |
| C02 | 736974 | Qwen3-0.6B-Base | CommonsenseQA | CODI+SIRCL | 15 |
| C03 | 737456 | Llama-3.2-3B-Instruct | CommonsenseQA | CODI | 15 |
| C04 | 736976 | Llama-3.2-3B-Instruct | CommonsenseQA | CODI+SIRCL | 15 |
| M01 | 737457 | Llama-3.2-3B-Instruct | GSM8K-Aug（icot） | CODI | 8 |
| M02 | 736978 | Llama-3.2-3B-Instruct | GSM8K-Aug（icot） | CODI+SIRCL | 8 |

上表为当前作业号。最初的纯 CODI 作业 736973、736975、736977 在四步 smoke 的首步后因 DDP 未使用参数检测关闭而失败，均未进入正式训练。已只为纯 CODI 开启 `ddp_find_unused_parameters=True`，保留失败目录到 `failed_attempts/`，并补投上表三个新作业；正在运行的 SIRCL 作业未中断。

实时状态见运行目录 `monitor/STATUS.md` 和 `monitor/progress.json`。

## 本轮协议

- 固定训练和推理均为 6 个 latent token，`use_decoder=False`。
- 每个模型、数据集内部，CODI 与 CODI+SIRCL 保持相同训练日程。
- SIRCL：Euclidean，lambda 0.1，半径 2。Baseline 关闭 trajectory consistency。
- 全局 batch 128：Qwen 为 `4×32×1`；LLaMA 为 `4×8×4`。本轮是新的配对训练，不声称与所有旧运行的 batch 配置完全相同。
- 学习率 `3e-4`，cosine，warmup 0.03，梯度裁剪 2.0，bf16。
- LoRA r=128、alpha=32；投影维度 Qwen 1024、LLaMA 3072；distillation factor 20。
- 启用 gradient checkpointing，训练期间关闭并行 watcher 评测。
- 纯 CODI 开启 DDP unused-parameter 检测；SIRCL 保持关闭。模型结构、优化器、训练预算和损失系数未因本次运行时修复而改变。
- 每个正式四卡 allocation 内先运行 4 个 optimizer step 的 smoke，验证 DDP、数据路径、显存和有限 loss，再从预训练模型开始完整训练。Smoke 与正式训练输出分离。
- 保留各 epoch checkpoint。训练后使用该作业分配到的四张卡分担 checkpoint 评测。
- 最佳主指标 checkpoint 与最终 checkpoint 分开报告；数学任务同一行的其他指标跟随同一个 checkpoint，不拼接不同 checkpoint 的最优值。

## 队列与预检

- 分区 `acd_u`，account `yhao481`，QoS `formal-user`。该 QoS 每用户 GPU 上限 16，因此这 6 个四卡任务最多并发 4 个。
- CommonsenseQA 作业 time limit 为 8 小时，数学作业为 72 小时。这是资源时限，不是实测耗时。
- `debug_qos` 最多允许 1 GPU，故没有改成单卡 smoke；检查在各正式作业的四卡 allocation 内完成。
- 已验证 HPC3 Python 3.12.12、torch 2.9.1+cu128、transformers 4.57.5、peft 0.18.1、datasets 4.5.0。
- 两种模型、tokenizer 和所有目标数据集已通过离线预检。Qwen3-0.6B-Base 已从 HPC2 同步，作业不依赖公网下载。
- CommonsenseQA 原始训练集 8196 条、验证集 1221 条；数学原始训练集 385620 条。模型分词后过滤条数以各训练日志为准。
- 数学评测：GSM8K 1319、SVAMP 200、GSM-Hard 1319、ASDiv 2305。
- 六组训练参数已通过真实 HfArgumentParser 解析和 dry run。修复后的两组 CommonsenseQA CODI 已通过四卡 smoke 并进入正式训练；数学 CODI 的补投作业状态以监控文件为准。

## 目录与监控

HPC3 项目根：`/data/user/yhao481/proj/baseline`。

运行目录（相对项目根）：

`CODI_rebuttal_runs/rebuttal_20260325/codi_qwen06b_llama3b_t6_hpc3_20261019_v1/`

- `plan.json`、`submission.json`：任务和真实作业号。
- `code/CODI/`、`code/source_manifest.json`：隔离的训练/评测源码和 SHA256。现有运行使用的全局核心代码未修改。
- `preflight/READY.json`、`preflight/task_*_dry_run.json`：离线和命令预检。
- `runs/<ID>/resolved_config.json`、`smoke.log`、`train.log`、`status.json`：参数与训练状态。
- `runs/<ID>/evaluation/`、`all_checkpoint_results.csv`、`summary.json`：全部 checkpoint、最佳与最终结果。
- `slurm/<job>.out/.err`：调度日志。
- `monitor/STATUS.md`、`progress.json`、`watch.log`、`handle.json`：每 1800 秒的真实后台监控，仅查询和记录，不提交或重启任务。

本地同名运行目录保存了提交记录、预检和监控快照；HPC3 上的文件是实时来源。

本轮也检索了 HPC3 当前 baseline 项目中的历史 CODI 产物，未找到 Qwen3-0.6B / LLaMA-3B 的额外原始 6-token 评测。HPC2 上找到的历史数值和 LLaMA-3B 汇总冲突仍保存在 `docs/codi_qwen06b_llama3b_history_2026-10-19.md`，未覆盖为本轮结果。
