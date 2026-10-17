# CommonsenseQA SIRCL 结果与 lambda=0.1 复验

本轮仅新训练 **CODI+SIRCL T16/T32** 两组（A07/A08），将 trajectory_loss_factor 从 0.05 改为 0.1。CODI 基线 A05/A06 直接复用现有结果，不安排训练。旧结果完整保留。

## 已核验的结果

均为 LLaMA-3.2-1B-Instruct、seed 11、CommonsenseQA-CoT 训练与 validation=1221 评测。

| 方法 | T16 | T32 | Epoch | SIRCL lambda |
| --- | ---: | ---: | ---: | --- |
| SIM-CoT | 69.94% | 71.74% | 10 | 未启用 |
| SIM-CoT+SIRCL | 71.66% | 70.19% | 10 | 0.05 |
| CODI | 66.83% | 71.01% | 12 | 未启用 |
| CODI+SIRCL | 66.18% | 68.88% | 12 | 0.05 |

SIM-CoT+SIRCL 两组结果均已存在，按“缺失才补跑”的要求不重跑。原始结果分别位于 `commonsense_llama1b_simcot_sircl_latent_budget_v1/results/latent16/summary/all_results.csv` 和 `latent32/summary/all_results.csv`。权重均已核验存在，原训练参数为 lambda=0.05、R=6/10，checkpoint epoch=10、step=580、decoder 开启。

SIM-CoT 基线结果位于 `commonsense_llama1b_simcot_latent_budget_v1/results_posthoc_debug/latent{16,32}/summary/all_results.csv`。上述相对路径均在 `CODI_rebuttal_runs/rebuttal_20260325/` 下。SIM-CoT 与 CODI 的历史 epoch 不同，比较时保留这个预算差异，不据此自动重训。

## CODI+SIRCL 的 lambda=0.1 两组新训练

除 SIRCL 权重和独立记录路径之外，保持上一轮完全相同的协议：seed 11、12 epoch、每组两卡、per-GPU batch 32、accumulation 2、global batch 128、lr 0.0008、LoRA r128/alpha32、distill factor 20、max_token_num 200、decoder=False。T16/T32 的 R 分别保持 6/10。复用同一分词缓存，过滤后训练样本 7366 条，目标 696 optimizer steps；最终固定 epoch 12 checkpoint，自动评测 1221 条验证集。

容器 a800_4_4 运行 A07 T16，a800_4_1 运行 A08 T32；均使用物理卡 2,3，与对应上一轮 SIRCL 的卡位一致。两个容器启动前均确认空闲。数学长任务及 Slurm 数组 13158897 保持原样。

`commonsense_codi_sircl_lambda01.py` 固定只接受 A07/A08，拒绝基线 A05/A06。它从 hash 校验通过的原启动入口生成独立执行快照，只替换 lambda 和输出路径，不编辑在用的原启动文件。逐项 dry-run 对比已确认其他全部训练参数一致。

新实验树：`CODI_rebuttal_runs/rebuttal_20260325/commonsense_codi_sircl_lambda0p1_12ep_seed11_20261018_v1/`。

- `baseline_references.json`：复用的两组 CODI 基线与原结果路径。
- `container_handles/<container>.json`：精确 PID、GPU UUID、源码 hash。
- `container_status/A07.json`、`A08.json`：状态及每 30 秒心跳。
- `container_logs/A07.log`、`A08.log`：完整训练日志。
- `monitor/STATUS.md`：两组新训练的实时进度；`monitor/monitor.log` 为持久日志。
- `runs/<ID>/resolved_config.json`：实际训练参数；`code/`：执行快照与 lambda 变更 provenance。
- `evaluation/<ID>/final_epoch/summary/all_results.csv`：最终评测。

## 已启动的进程

2026-10-18 01:56（Asia/Shanghai）已启动两组 lambda=0.1 训练：A07 位于 a800_4_4、主 PID 7783；A08 位于 a800_4_1、主 PID 7780；独立监控位于 a800_4_4、PID 7820。实际配置已核对为 lambda=0.1、SIRCL=True、R=6/10、12 epoch、seed 11、两卡且 global batch 128。两组均已推进实际优化器步骤；基线 A05/A06 没有新运行目录。

SIM-CoT 系列已有长 token 结果的完整索引见 [CommonsenseQA SIM-CoT 长 token 专表](commonsenseqa_simcot_long_token_results.md)。

## lambda=0.1 两组已完成（2026-10-18 03:29 核验）

两组都已保存 epoch 12 / step 696 权重，完整评测 1221 题，逐次 metrics 与汇总 CSV 一致。

| T | CODI 基线 | SIRCL lambda=0.05 | SIRCL lambda=0.1 | lambda=0.1 正确题数 |
| --- | ---: | ---: | ---: | ---: |
| 16 | 66.83% | 66.18% | 70.68% | 863/1221 |
| 32 | 71.01% | 68.88% | 69.94% | 854/1221 |

T16 相对原 SIRCL/基线分别提高 4.50 / 3.85 个百分点。T32 相对原 SIRCL提高 1.06 个百分点，仍低于基线 1.06 个百分点。上述均为相同 12 epoch、seed 11 的观测。

首个 15-epoch 搜索点 CODI T16、lambda=0.1、R=6 得到 831/1221（68.06%），当前低于 12-epoch 版本；两份权重均保留。其它 lambda/R 搜索继续进行，不据单个点提前判定最优。

统一实时结果表位于半径搜索实验树 `monitor/all_completed_results.csv` 与 `monitor/COMPLETED_RESULTS.md`，保留 dataset、epoch、seed、lambda/R 和原始来源。
