# 6 / 16 / 32 latent-token 结果位置索引

初次本地盘点日期：2026-10-17。当时只核对当前可读文件，没有重新训练、评测或查询远端集群。
仓库的 `/hpc2hdd/home/yhao481/jhupload/proj/baseline` 路径与当前工作目录是同一目录。
下文路径均相对仓库根；`simcon` 是脚本和结果里的 SIM-CoT 名称。

后续已补查 HPC3：远端确实有 seed 1 的 6-token 结果；本地缺失不代表实验未完成。
远端记录及长链续做准备见 [multitoken_continuation_2026-10-17.md](multitoken_continuation_2026-10-17.md)。

完整逐项清单见 [latent_token_result_inventory.csv](latent_token_result_inventory.csv)：
58 行，包含 seed、训练/推理 token 数、数据集、准确率、来源文件、结果目录及 checkpoint 目录是否存在。
其中 28 行直接来自 CSV，30 行来自保留的实验报告；后者不能视为本地原始评测文件仍然齐全。

## 先找这些位置

| 内容 | 当前入口 |
| --- | --- |
| 原始 6-token 四方法 GSM8K 结果 | [latent_sweep_gsm8k/latent_6/summary/all_results.csv](../latent_sweep_gsm8k/latent_6/summary/all_results.csv) |
| CODI / CODI+SIRCL seed 11，统一 T=6 评测报告 | [UNIFIED_EVALUATION.md](../CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/provenance/original_seed11/UNIFIED_EVALUATION.md) |
| CODI / CODI+SIRCL seed 22，retry1 最终 checkpoint 报告 | [seed22_retry1_final_results.md](../CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/statistics/seed22_retry1_final_results.md) |
| SIM-CoT+SIRCL seed 22，12 epoch 复现实验及 10 epoch 对照报告 | [simcot_sircl_seed22_repro_ep12_results.md](../CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/simcot_sircl_seed22_repro_ep12_results.md) |
| 16/32-token 无 SIRCL 重测，数学四数据集及独立 CommonsenseQA 模型 | [SUMMARY.md](../CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/no_sircl_reinfer_latent16_32_5datasets_20260507_172245/SUMMARY.md) |
| 16/32-token 有 SIRCL，匹配预算的数学四数据集汇总 | [matched_budget_accuracy_time_summary.csv](../CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/baidu_llama1b_simcot_sircl_svamp_gsmhard_asdiv_inf16_32_20260505_203643/matched_budget_accuracy_time_summary.csv) |

## 6 token：不同 seed 的情况

| 方法 | seed | GSM8K (%) | 证据与限制 |
| --- | --- | ---: | --- |
| CODI | 11 | 52.9189 | 原始 CSV；统一 T=6 报告与之相符 |
| CODI+SIRCL | 11 | 55.7240 | 原始 CSV；统一 T=6 报告与之相符 |
| SIM-CoT | 历史参考组 | 53.2221 | 原始 CSV 没有 seed 字段；不能只凭这张 CSV 确认 seed |
| SIM-CoT+SIRCL | 历史参考组 | 56.1031 | 同上 |
| CODI | 22 | 53.7528 | retry1 最终 epoch-10 checkpoint，报告留存 |
| CODI+SIRCL | 22 | 54.3594 | retry1 最终 epoch-12 checkpoint，报告留存 |
| CODI+Quadratic Center | 22 | 2.9568 | epoch-12；训练坍塌的诊断对照 |
| SIM-CoT+SIRCL | 22 | 3.6391 | 12 epoch 正式复现失败；不能作为成功的多 seed 复现 |
| SIM-CoT+SIRCL | 22 | 49.89 | 10 epoch 辅助实验；训练日程与 12 epoch 不同 |

seed 11 的无 decoder 来源审计在
[`llama1b_nodecoder_multiseed_v1/provenance/original_seed11/`](../CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/provenance/original_seed11/)。
报告的统一评测设置是 `use_decoder=False, num_latent=6, inf_latent_iterations=6`。
seed 22 retry1 也采用 T=6，报告包含 GSM8K、SVAMP、GSM-Hard、ASDiv 四项。

这些报告记录的原始评测目标目录为：

```text
CODI_rebuttal_runs/rebuttal_20260325/llama1b_nodecoder_multiseed_v1/
  evaluation/{codi,codi_sircl}/seed_11/final_epoch/
  evaluation_attempts/{codi,codi_sircl,codi_quadratic}/seed_22/retry1/final_epoch/
```

**以上 evaluation、evaluation_attempts 目录和 seed 22 对应 outputs 在当前工作区不存在。**
报告记载的是已完成的 HPC3 评测；当前可以读报告，不能声称已经在本地逐个核验原始 predictions/checkpoint。

SIM-CoT 多 seed 启动器位于
[`slurm_train_llama1b_multiseed.sh`](../CODI/train_on_gsm8k_dataset/slurm_train_llama1b_multiseed.sh)，
覆盖 seed 22、1；后续监控脚本还区分 baseline 和 SIRCL 的训练配方。
当前保留的 [HPC2 状态记录](../CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/monitor/llama1b_multiseed/STATUS.md)
记载正式数组任务 `10064974` 已取消。
**本次没有在当前工作区找到 seed 1 的可读评测结果；不能把启动脚本视为已完成结果，也不能据此计算三 seed 均值。**
后续远端核对已确认 HPC3 存在 seed 1 结果，详见上方续做报告；计算跨 seed 统计前仍须对齐各 run 的训练配方。

## 16 / 32 token：数学结果

以下均为 seed 11，训练预算与推理预算匹配；数学模型使用 decoder。
这些是保留 checkpoint 的重测结果，并非新训练的多 seed 对照。

| Token | 方法 | GSM8K (%) | SVAMP (%) | GSM-Hard (%) | ASDiv (%) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | 无 SIRCL | 52.77 | 60.50 | 11.83 | 65.55 |
| 16 | 有 SIRCL | 57.77 | 64.50 | 13.12 | 65.94 |
| 32 | 无 SIRCL | 47.54 | 58.50 | 10.84 | 63.73 |
| 32 | 有 SIRCL | 57.24 | 64.00 | 13.50 | 65.47 |

公共前缀：`CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/`。

| 用途 | 前缀下的目录 / 文件 |
| --- | --- |
| 无 SIRCL 主入口 | `no_sircl_reinfer_latent16_32_5datasets_20260507_172245/combined_results.csv` |
| 无 SIRCL 同 checkpoint 的另一轮重测 | `baidu_rebuttal_16long_32long_best_gsm8k_svamp_gsmhard_asdiv_matchlatent_20260507_165425/combined_results.csv` |
| 有 SIRCL 的 GSM8K 原始重测 | `baidu_llama1b_simcot_sircl_gsm8k_matched_budget_20260505_220808/combined_results.csv` |
| 有 SIRCL 的 SVAMP / GSM-Hard / ASDiv 重测 | `baidu_llama1b_simcot_sircl_svamp_gsmhard_asdiv_bs32_matched_20260505_230002/combined_results.csv` |
| 有 SIRCL 的四数据集合表 | `baidu_llama1b_simcot_sircl_svamp_gsmhard_asdiv_inf16_32_20260505_203643/matched_budget_accuracy_time_summary.csv` |

每个任务目录下还有 `summary/all_results.csv`、`summary/comparison_matrix.csv` 和
`models/<model>/<dataset>/run_0/metrics.json`；本清单直接列出对应任务目录。
带 `inf16_32` 的实验还包含交叉预算任务，使用上表指定的 matched-budget 合表可避免混入 16→32 或 32→16 的结果。

权重路径已核对目录存在，位于仓库外：

```text
/hpc2hdd/home/yhao481/baidu/downloads/
  rebuttal_16long_32long_best_checkpoints_20260507/checkpoints/
    decoder-trajectory-euclidean-{16,32}long_best_avg_gsm8k_checkpoint-29990/checkpoint-29990
  checkpoints/CODI/outputs/
    decoder-trajectory-euclidean-16long_ori/Llama-3.2-1B-Instruct/ep_12/lr_0.0008/seed_11/checkpoint-32989
    decoder-trajectory-euclidean-32long_ori/Llama-3.2-1B-Instruct/ep_12/lr_0.0008/seed_11/checkpoint-29990
```

这里只核对目录存在，没有加载大模型或重新验证权重完整性。

## CommonsenseQA 的 16 / 32 token 实验

SIM-CoT 与 SIM-CoT+SIRCL 的完整四组对照、正确题数和逐项源文件见 [CommonsenseQA 长 token 专表](commonsenseqa_simcot_long_token_results.md)，机器可读数据见 [CSV](commonsenseqa_simcot_long_token_results.csv)。

这些模型单独在 CommonsenseQA 上训练，不能与 GSM8K 模型直接跨数据集测试混为一组。
公共前缀：`CODI_rebuttal_runs/rebuttal_20260325/`。

| 实验目录 | 结果子目录 | T=16 (%) | T=32 (%) | 说明 |
| --- | --- | ---: | ---: | --- |
| `commonsense_llama1b_simcot_latent_budget_v1/` | `results_posthoc_debug/latent{16,32}/summary/all_results.csv` | 69.94 | 71.74 | 无 SIRCL，posthoc 评测 |
| `commonsense_llama1b_simcot_sircl_latent_budget_v1/` | `results/latent{16,32}/summary/all_results.csv` | 71.66 | 70.19 | 有 SIRCL |
| `latent_commonsense_euclidean_16_32_bs128_20260506T021305CST/` | `results/commonsense_llama1b_decoder_euclidean_latent{16,32}_bs128_20260506T021305CST/summary/all_results.csv` | 71.83 | 69.70 | 启动脚本实际设置 `use_trajectory_consistency=False`，目录名含 euclidean 不代表启用了 SIRCL |

另有上文无 SIRCL 重测目录中的 CommonsenseQA 行，使用第三组独立训练 checkpoint，
重测时 `use_decoder=False`。T=16 的 accuracy 字段为 71.91%，但 `correct=877,total=1221`
应为 71.83%；源报告已标注这个不一致。本索引保留源 accuracy 并标记异常，不用于推导增益。

## 旧汇总的区别

- [`CODI/plots/results1111/training_latent_token_sweep_summary.csv`](../CODI/plots/results1111/training_latent_token_sweep_summary.csv)
  是旧训练 scaling 口径：无 SIRCL T=16/32 为 44.50/43.06，有 SIRCL 为 58.00/57.01。
  这些数值不同于本页列出的匹配预算重测，不能拼成同一轮结果。
- [`CODI/plots/results1111/llama1b_latent_sweep_multidataset_summary.csv`](../CODI/plots/results1111/llama1b_latent_sweep_multidataset_summary.csv)
  是绘图脚本导出的表，CommonsenseQA T=32 的 SIRCL 单元格为空，而实际独立训练结果已有 70.19%。
  数值应回查具体实验 CSV。
- [`latent_sweep_gsm8k/`](../latent_sweep_gsm8k/) 包含 `latent_1` 到 `latent_18`，是历史推理 token sweep；
  出现 `latent_16` 不等于另做了一次 16-token 训练，也不等于新增一个 seed。
- [`latent_token_analys_on_gsm8k/summary/all_results.csv`](../latent_token_analys_on_gsm8k/summary/all_results.csv)
  是另一个分析包，部分准确率与原始 `latent_6` 表略有不同；不要覆盖原表或按名称直接去重。
- 旧文档引用的 `CODI/results/16long`、`CODI/results/32long`、
  `CODI_rebuttal_runs/rebuttal_20260325/results/checkpoint_sweeps/decoder-trajectory-euclidean-{16,32}long`
  在当前工作区不存在；请使用本页核对过的重测入口。

Git 文件整理情况见 [git_workspace_inventory_2026-10-17.md](git_workspace_inventory_2026-10-17.md)。
