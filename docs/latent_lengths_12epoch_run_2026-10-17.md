# LLaMA-1B 长度对照：统一 12 epoch

用户已确定 baseline 和 SIRCL 均使用 12 epoch。当前按既有长链方向准备四个任务，暂不扩展 seed。

| 数组 task | 长度 | 方法 | seed | epoch | global batch | SIRCL R / λ |
| ---: | ---: | --- | ---: | ---: | ---: | --- |
| 0 | 16 | SIM-CoT | 11 | 12 | 128 | 关闭 |
| 1 | 16 | SIM-CoT+SIRCL | 11 | 12 | 128 | 6 / 0.05 |
| 2 | 32 | SIM-CoT | 11 | 12 | 128 | 关闭 |
| 3 | 32 | SIM-CoT+SIRCL | 11 | 12 | 128 | 10 / 0.05 |

公共配置：LLaMA-3.2-1B-Instruct、GSM8K-Aug、四 GPU、per-GPU batch 32、gradient accumulation 1、
学习率 `8e-4`、cosine、warmup ratio 0.03、LoRA r=128 / alpha=32、decoder enabled。
评测采用 greedy，推理 latent 数等于训练长度，数据集为 GSM8K / SVAMP / GSM-Hard / ASDiv。

入口是 [`slurm_train_llama1b_latent_lengths.sh`](../CODI/train_on_gsm8k_dataset/slurm_train_llama1b_latent_lengths.sh)。
正式数组默认 `0-3%1`，同时最多运行一个四-GPU任务；每个任务 32 CPU、200G 内存、48 小时。
保留最后两个 epoch checkpoint，最后 checkpoint 作为主要结果，其他 checkpoint 仅作诊断。
重复启动遇到已有 run 会退出，只有显式 `CODI_RESUME_FROM_CHECKPOINT` 才允许续跑。

独立正式 run tag：`llama1b_gsm8k_latent_lengths_12ep_seed11_20261017_v1`。
smoke 使用同名 tag 加 `_smoke`，不会写入正式 outputs。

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

准备中。先提交 task 1、3 的 GPU smoke：使用真实四-GPU / batch 32 形状，各运行两个 optimizer step，
并完成同长度 GSM8K 评测。只有两个 smoke 成功且训练、评测产物核验通过后，才提交正式四任务数组。

本地验证：10 个启动器测试通过；四个正式 dry-run 命令均为 12 epoch、seed 11、global batch 128。
远端核心 `CODI/src/model.py` 与本地一致；保留远端 `CODI/train.py`，仅同步经过核对的启动器及环境辅助文件。
