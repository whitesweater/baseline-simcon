# Qwen3-0.6B / LLaMA-3B 的 CODI 历史核查

核查日期：2026-10-19。范围为当前 HPC2 仓库、保留的实验产物和 Git 历史；未连接 HPC3。

## 结论

| 模型 | 数学任务 CODI / CODI+SIRCL | CommonsenseQA CODI / CODI+SIRCL |
| --- | --- | --- |
| Qwen3-0.6B-Base | 已做过；原始评测 CSV 和部分训练权重仍在 | 当前仓库未找到对应训练权重或评测；已有 CommonsenseQA 记录主要是 SIM-CoT 系列 |
| Llama-3.2-3B-Instruct | 历史汇总记录两种方法均已完成；当前仓库未找到当时对应的原始 sweep 和权重 | 当前仓库未找到对应训练权重或评测；已有 CommonsenseQA 记录主要是 SIM-CoT 系列 |

已找到的旧 CODI 方案使用 6 个 latent token。未找到这两个模型对应的 CODI 16/32-token 训练结果。
“未找到”仅描述本次仓库核查范围，不能证明其他存储位置从未运行。

## Qwen3-0.6B：现存原始产物

数学训练入口 `CODI/qwentrain/qwen3_06b.sh`：`data_name=icot`、`num_latent=6`；`use_decoder=False` 对应 CODI。

以下数值分别按每条历史运行的最高 GSM8K 准确率选择 checkpoint，不是同一训练预算的配对比较。

| 历史运行 | Epoch | 已评 checkpoint 数 | 最高 GSM8K | Checkpoint |
| --- | ---: | ---: | ---: | --- |
| CODI | 10 | 10 | 20.24%（267/1319） | checkpoint-7992 |
| CODI，8 卡版本 | 20 | 20 | 48.22%（636/1319） | checkpoint-2000 |
| CODI+SIRCL，默认半径 2 | 10 | 10 | 53.07%（700/1319） | checkpoint-8991 |
| CODI+SIRCL，半径 4 | 10 | 10 | 58.76%（775/1319） | checkpoint-9990 |

评测目录根：`CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/`。

- CODI 10 epoch：`checkpoint_sweeps_debug_shards/qwen3_06b_codi/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`
- CODI 20 epoch：`checkpoint_sweeps_8gpu_ep20/qwen3_06b_codi_ep20_gpu01234567/Qwen3-0.6B-Base/ep_20/lr_0.0003/seed_11/summary/all_results.csv`
- CODI+SIRCL 默认半径：`checkpoint_sweeps_debug_shards/qwen3_06b_codi_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`
- CODI+SIRCL 半径 4：`checkpoint_sweeps_radius_debug/qwen3_06b_r4_codi_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`

这些 CSV 每个 checkpoint 含 GSM8K、MATH500、AIME、SVAMP、GSM-Hard、ASDiv 六项评测。另有半径 6/8 的 20-epoch SIRCL 运行。

权重目录根：`CODI_rebuttal_runs/rebuttal_20260325/outputs/codi/` 和 `outputs/codi_sircl/`。
已核实 CODI 10-epoch `checkpoint-9990` 和 20-epoch `checkpoint-10000` 的 trainer state 分别达到 epoch 10/20，均保留非空 `pytorch_model.bin`（1,523,944,627 字节）。
各运行的历史最佳 checkpoint 不一定仍保留权重。

## LLaMA-3B：历史记录与当前留存的区别

`CODI/plots/rebuttal_20260328/CURRENT_MULTIMODEL_RESULTS_20260329.md` 记录：

- CODI：8/8 epoch，checkpoint-31992；历史表列 GSM8K 60.50%。
- CODI+SIRCL：8/8 epoch，checkpoint-47984；历史表列 GSM8K 41.47%。

上述数值是保留文档中的历史记录；本次未在对应主目录重新找到原始 sweep 或 checkpoint，不能当作刚刚重测的结果。
入口 `CODI/train_on_gsm8k_dataset/train_llama3b_codi.sh` 明确设置 `num_latent=6`、`use_decoder=False`、默认 8 epoch。

CommonsenseQA 的现有记录参见 `docs/llama3b_commonsense_training_artifacts_2026-05-23.md`，其中主要为 6-token SIM-CoT、SIM-CoT+SIRCL 和 SFT-CoT。

## 停止新增多 seed

根据本轮用户指令，已关闭 CommonsenseQA 控制器的 seed 自动补队和新 seed 执行开关，取消 7 个尚未启动的任务；当时正在运行的 4 个任务继续收尾。
控制器保留监控功能，不再生成后续 seed。审计记录位于运行目录 `monitor/multiseed_stopped_20261019.json`。
