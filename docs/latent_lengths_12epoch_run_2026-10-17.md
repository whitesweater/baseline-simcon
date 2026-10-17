# LLaMA-1B 长度对照：统一 12 epoch

**当前状态：按用户最新要求停止，先审批缺口补齐方案。** 原自动提交进程已停止；
自动晋级产生的正式数组 `730050` 全部 12 个任务在 PENDING、运行时间为零时撤回，没有正式训练在运行。
已完成的 smoke `729397` 产物保留，但两步 smoke 不计为完整训练结果。
新的审批清单见 [length_gap_approval_2026-10-17.md](length_gap_approval_2026-10-17.md)。下文为此前计划及运行记录。

用户已确定 baseline 和 SIRCL 均使用 12 epoch，并补做多 seed。当前矩阵为两种长度、两种方法、三个 seed，共 12 组。

| 数组 task | 长度 | 方法 | seed | epoch | global batch | SIRCL R / λ |
| ---: | ---: | --- | ---: | ---: | ---: | --- |
| 0–2 | 16 | SIM-CoT | 1 / 11 / 22 | 12 | 128 | 关闭 |
| 3–5 | 16 | SIM-CoT+SIRCL | 1 / 11 / 22 | 12 | 128 | 6 / 0.05 |
| 6–8 | 32 | SIM-CoT | 1 / 11 / 22 | 12 | 128 | 关闭 |
| 9–11 | 32 | SIM-CoT+SIRCL | 1 / 11 / 22 | 12 | 128 | 10 / 0.05 |

公共配置：LLaMA-3.2-1B-Instruct、GSM8K-Aug、四 GPU、per-GPU batch 32、gradient accumulation 1、
学习率 `8e-4`、cosine、warmup ratio 0.03、LoRA r=128 / alpha=32、decoder enabled。
评测采用 greedy，推理 latent 数等于训练长度，数据集为 GSM8K / SVAMP / GSM-Hard / ASDiv。

入口是 [`slurm_train_llama1b_latent_lengths.sh`](../CODI/train_on_gsm8k_dataset/slurm_train_llama1b_latent_lengths.sh)。
正式数组默认 `0-11%2`，同时最多运行两个四-GPU任务，即最多 8 GPU；每个任务 32 CPU、200G 内存、48 小时。
保留最后两个 epoch checkpoint，最后 checkpoint 作为主要结果，其他 checkpoint 仅作诊断。
重复启动遇到已有 run 会退出，只有显式 `CODI_RESUME_FROM_CHECKPOINT` 才允许续跑。

独立正式 run tag：`llama1b_gsm8k_latent_lengths_12ep_multiseed_20261017_v1`。
初始单 seed 准备目录只保留溯源信息及 smoke，不作为正式实验目录。

## 离线资产核验

已在 HPC3 实际离线加载：

- GSM8K-Aug train：385620 条；实际训练过滤及 tokenized cache 中样本数由 Trainer 记录。
- GSM8K test：1319 条。
- SVAMP：本地 `eval_42.json`，200 条。
- GSM-Hard：1319 条。
- ASDiv：2305 条。
- 匹配现有模型路径的训练 tokenized cache `icot_cb4b6fc5197a26bc.pt` 命中。

沿用现有模型的规范路径，避免仅因新实验树别名变化而重复 tokenization。新 run 输出、日志及 checkpoint 独立存储。
旧的 `dataset_icot_*.pt` 不是当前加载流程的要求；先前缺少该 legacy 路径不构成阻塞。

## 提交状态

GPU smoke 已提交为 `729397`，在 `acd_u` 上排队。`debug` 唯一节点为 drained，因而使用 `acd_u` 进行限时 30 分钟的短检查。
当前 task 4、10 分别为 T=16/32 的 SIRCL、seed 11。
它们使用真实四-GPU / batch 32 形状，各运行两个 optimizer step，并完成同长度 GSM8K 评测。
smoke root 为 `llama1b_gsm8k_latent_lengths_12ep_multiseed_20261017_v1_smoke`，与正式多 seed 输出分离。

初次 smoke `729365` 在 `PENDING (Priority)`、运行时间为零时撤回，未进入训练。
原因是上线复核发现 Slurm spool 脚本不能通过 `BASH_SOURCE` 的位置定位仓库；现已改为
`CODI_PROJECT_ROOT` / `SLURM_SUBMIT_DIR`，提交时显式传入仓库路径，并增加 spool 路径回归测试。

后续正式提交由 [`promote_latent_lengths.py`](../CODI/train_on_gsm8k_dataset/promote_latent_lengths.py) 执行：
必须两个 smoke 作业均成功、各自 checkpoint 确认完成两步、GSM8K 结果为 1319 条且 predictions / raw outputs / metrics 非空，
并且源码哈希未发生变化，才提交 12 任务数组。任一 smoke 失败或检查失败都停止自动提交。
独占提交标记防止 watcher 重启时重复提交。

后台监控已启动，PID 为 `2198090`，已在断开提交会话后重新连接核验进程存活及状态文件持续更新。
核对时（2026-10-17 17:13 CST）两个 smoke task 均为 `PENDING (Priority)`；正式数组尚未提交。

状态和作业句柄位于 HPC3 正式 run 根目录的 `monitor/STATUS.md`、`monitor/jobs.json`、`monitor/monitor.log`。
监控有 336 小时运行上限；到期会留下 `STOPPED.txt`，不取消训练任务。正式 job id 以 `jobs.json` 为准。

本地验证：11 个启动器 / spool 路径测试和 3 个 smoke / 防重复提交测试通过；12 个正式 dry-run 组合均为 12 epoch、global batch 128，覆盖 seed 1/11/22。
远端核心 `CODI/src/model.py` 与本地一致；保留远端 `CODI/train.py`，仅同步经过核对的启动器及环境辅助文件。
