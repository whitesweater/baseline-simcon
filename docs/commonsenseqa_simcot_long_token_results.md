# CommonsenseQA：SIM-CoT 长 token 结果

已核验四组独立 CommonsenseQA-CoT 训练结果，均有评测文件和权重，可直接复用。Backbone 为 LLaMA-3.2-1B-Instruct，seed=11，训练 10 epoch，最终 step=580，decoder 开启；对应训练与推理长度均为 16/32，验证集为同一组 1221 题。

| 方法 | T=16 准确率 | T=16 正确题数 | T=32 准确率 | T=32 正确题数 |
| --- | ---: | ---: | ---: | ---: |
| SIM-CoT | 69.94% | 854/1221 | 71.74% | 876/1221 |
| SIM-CoT+SIRCL | 71.66% | 875/1221 | 70.19% | 857/1221 |

同一个 seed 下，SIRCL 相对 SIM-CoT：T16 为 **+1.72 个百分点**，T32 为 **-1.56 个百分点**。这只是该 seed 的观测，不代表多 seed 结论。

SIM-CoT+SIRCL 的权重为 **lambda=0.05**，T16 使用 R=6，T32 使用 R=10；SIM-CoT 基线未启用 SIRCL。两组已有 SIRCL 结果均不因本次查找而重训。

## 原始文件

| 方法 | T | 原始结果 |
| --- | ---: | --- |
| SIM-CoT | 16 | [all_results.csv](../CODI_rebuttal_runs/rebuttal_20260325/commonsense_llama1b_simcot_latent_budget_v1/results_posthoc_debug/latent16/summary/all_results.csv) |
| SIM-CoT | 32 | [all_results.csv](../CODI_rebuttal_runs/rebuttal_20260325/commonsense_llama1b_simcot_latent_budget_v1/results_posthoc_debug/latent32/summary/all_results.csv) |
| SIM-CoT+SIRCL | 16 | [all_results.csv](../CODI_rebuttal_runs/rebuttal_20260325/commonsense_llama1b_simcot_sircl_latent_budget_v1/results/latent16/summary/all_results.csv) |
| SIM-CoT+SIRCL | 32 | [all_results.csv](../CODI_rebuttal_runs/rebuttal_20260325/commonsense_llama1b_simcot_sircl_latent_budget_v1/results/latent32/summary/all_results.csv) |

对应逐次 `metrics.json`、训练 checkpoint、权重存在状态及完整数值保存在 [CSV 索引](commonsenseqa_simcot_long_token_results.csv)。

核验已确认：四份汇总 CSV 的 accuracy 均等于 correct/1221，逐次 metrics.json 的题数和精度与汇总一致，最终 trainer_state 为 epoch 10 / step 580，权重存在。T16 的 SIRCL checkpoint 通过归档链接访问，原链接保持不变。

## 与当前 CODI 实验的关系

当前 CODI / CODI+SIRCL 的新结果是 12 epoch；上述 SIM-CoT 结果是 10 epoch，比较时须保留训练预算标签。CODI 基线复用现有结果；本轮新启动的只有 CODI+SIRCL T16/T32、lambda=0.1 两组，详见 [lambda=0.1 复验记录](commonsense_sircl_lambda01_2026-10-18.md)。
