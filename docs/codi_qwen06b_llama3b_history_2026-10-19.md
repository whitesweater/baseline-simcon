# Qwen3-0.6B / LLaMA-3B 的 CODI 历史核查

核查日期：2026-10-19。范围为当前 HPC2 仓库、保留的实验产物和 Git 历史；未连接 HPC3。

## 结论

| 模型 | 数学任务 CODI / CODI+SIRCL | CommonsenseQA CODI / CODI+SIRCL |
| --- | --- | --- |
| Qwen3-0.6B-Base | 已做过；原始评测 CSV 和部分训练权重仍在 | 当前仓库未找到对应训练权重或评测；已有 CommonsenseQA 记录主要是 SIM-CoT 系列 |
| Llama-3.2-3B-Instruct | 历史汇总记录两种方法均已完成；当前仓库未找到当时对应的原始 sweep 和权重 | 当前仓库未找到对应训练权重或评测；已有 CommonsenseQA 记录主要是 SIM-CoT 系列 |

本次仅汇报 6 个 latent token 的旧 CODI 方案。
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
| CODI+SIRCL，半径 6 | 20 | 20 | 37.15%（490/1319） | checkpoint-6993 |
| CODI+SIRCL，半径 8 | 20 | 20 | 23.43%（309/1319） | checkpoint-1998 |

本轮对以上六个 checkpoint 的 GSM8K 预测重新计数，均与 CSV 准确率、正确题数一致。它们是各运行的最佳 GSM8K checkpoint，不是统一的最终 epoch，也不能据此将不同训练预算的差异全部归因于 SIRCL。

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

进一步核查发现 CODI+SIRCL 的历史汇总不一致：

- `CURRENT_MULTIMODEL_RESULTS_20260329.md` 以及 `EXPERIMENT_MASTER_SUMMARY.md` 的 snapshot 表写 GSM8K **41.47%**。
- `EXPERIMENT_MASTER_SUMMARY.md` 的 Main Table 和 `experiment_summary.json` 的 `ready_to_cite.llama3b_codi_sircl.gsm8k` 写 **52.39%**；JSON 指向 `checkpoint-47984`，评测时间戳为 `20260329_202351`。

原始评测缺失，无法从现存文件解决这项冲突。因此撤回将 41.47% 单独作为确定结果的表述；两个值都仅作为待核实的历史记录。CODI 的 60.50% 同样只有历史汇总支持，尚未重核原始预测。

CommonsenseQA 的现有记录参见 `docs/llama3b_commonsense_training_artifacts_2026-05-23.md`，其中主要为 6-token SIM-CoT、SIM-CoT+SIRCL 和 SFT-CoT。

## 六数据集原始结果与预测审计

下表保留历史 CSV 的准确率。每一行所有数据集来自同一个最佳 GSM8K checkpoint；所有运行均为 seed 11、6-token。ASDiv 列加 `*` 的记录与现存预测重新计数不一致，暂不能视为已核实分数。

| 方法 | Epoch | 半径 | GSM8K | MATH500 | AIME | SVAMP | GSM-Hard | ASDiv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CODI | 10 | -- | 20.24% | 1.60% | 0.00% | 40.00% | 6.44% | 37.70%* |
| CODI | 20 | -- | 48.22% | 0.80% | 0.00% | 41.50% | 13.34% | 44.73%* |
| CODI+SIRCL | 10 | 2 | 53.07% | 4.80% | 0.00% | 52.00% | 15.39% | 58.05%* |
| CODI+SIRCL | 10 | 4 | 58.76% | 5.00% | 0.00% | 43.50% | 19.41% | 53.71%* |
| CODI+SIRCL | 20 | 6 | 37.15% | 1.00% | 0.00% | 29.50% | 8.26% | 35.31%* |
| CODI+SIRCL | 20 | 8 | 23.43% | 0.60% | 0.00% | 16.00% | 6.29% | 15.62%* |

对六行共 36 份原始预测进行了重新计数：GSM8K、MATH500、AIME、SVAMP 和 GSM-Hard 的准确率均吻合。半径 6 的 GSM-Hard CSV 正确数为 108，实际预测计数为 109，准确率 8.2638% 不受影响；这符合旧版整数截断问题。

六行 ASDiv 的历史正确数 / 现存预测复算正确数依次为：869/868、1031/1038、1338/1342、1238/1237、814/813、360/359，总数均为 2305。本次保留原始文件，未静默覆盖历史指标。

逐条来源、历史数值、预测复算值和核验标记已保存至：

`CODI_rebuttal_runs/rebuttal_20260325/commonsense_radius_search_15ep_20261018_v1/monitor/codi_6token_results_20261019/verified_results.csv`

## 停止新增多 seed

根据本轮用户指令，已关闭 CommonsenseQA 控制器的 seed 自动补队和新 seed 执行开关，取消 7 个尚未启动的任务；当时正在运行的 4 个任务继续收尾。
控制器保留监控功能，不再生成后续 seed。审计记录位于运行目录 `monitor/multiseed_stopped_20261019.json`。
