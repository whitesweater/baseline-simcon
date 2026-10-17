# 多 latent-token 长度实验续做准备

盘点日期：2026-10-17。HPC3 通过 SSH 实时读取，项目根为
`/data/user/yhao481/proj/baseline`。本页保留提交前的盘点记录。
用户随后确定 baseline / SIRCL 均训练 12 epoch，执行状态见 [12-epoch 运行记录](latent_lengths_12epoch_run_2026-10-17.md)。

## 已确认的实验分布

HPC3 的 `CODI_rebuttal_runs/rebuttal_20260325/` 下有两个实验树：

- `llama1b_nodecoder_multiseed_v1/`：CODI / CODI+SIRCL、Quadratic Center，以及 seed 22 retry1。
- `multimodel_gsm8k_math500_aime_v1/`：带 decoder 的 SIM-CoT / SIRCL，多 seed、不同训练配方和 8B 的尝试。

盘点得到 25 个训练 run 目录、16 组评测汇总。对其中 16 个有保存 checkpoint、非 smoke 的 LLaMA-1B run
直接读取 `training_args.bin`，`num_latent` 全为 **6**。在这两个实验树中未发现已训练的 T=16/32 checkpoint。
该结论只覆盖以上路径，未扫描用户在 HPC3 的其他项目。

先前“本地未找到 seed 1”的缺口已经在 HPC3 找到，以下是各自最后 checkpoint 的 GSM8K 准确率：

| 远端实验 | seed | GSM8K (%) | 训练配方 |
| --- | ---: | ---: | --- |
| CODI | 1 | 54.3594 | 无 decoder，10 epoch |
| CODI+SIRCL | 1 | 53.9803 | 无 decoder，12 epoch |
| SIM-CoT `repro_baseline_gb512_10ep` | 1 | 50.6444 | global batch 512，10 epoch |
| SIM-CoT+SIRCL `repro_gb128` | 1 | 49.8105 | global batch 128，14 epoch |

这些训练配方不同，不应直接合并成“完全匹配的三 seed 对照”。seed 22 的早期无 decoder run
存在低准确率，成功的 `retry1` 必须单列，不能与原失败 run 混用。
当前用户队列里没有这两个实验树的活动训练；队列中其他项目的任务未做任何修改。

## 16/32-token 历史配方

HPC2 当前保留的四个数学 checkpoint 已直接读取训练参数和 `trainer_state.json`，结果如下。
都使用 LLaMA-3.2-1B-Instruct、seed 11、学习率 `8e-4`、per-GPU batch 32、梯度累积 1，历史训练为四 GPU。

| T | 方法 | 计划 epoch | 当前选用 checkpoint 的 epoch / step | SIRCL R / 权重 |
| ---: | --- | ---: | --- | --- |
| 16 | SIM-CoT | 10 | 10 / 29990 | 关闭 |
| 32 | SIM-CoT | 10 | 10 / 29990 | 关闭 |
| 16 | SIM-CoT+SIRCL | 12 | 11 / 32989 | 6 / 0.05 |
| 32 | SIM-CoT+SIRCL | 12 | 10 / 29990 | 10 / 0.05 |

后两项是目前保留并用于旧重测的 checkpoint，不是 epoch-12 最终 checkpoint。
只凭这些选中的文件不能判断原始整次训练是否跑完；当前所查的 checkpoint 父目录只保留了对应选中 checkpoint。

准确率及权重位置见 [原结果索引](latent_token_results.md)。数学模型的训练 token 数和重测推理 token 数对齐，
但 baseline 与 SIRCL 的训练日程没有对齐。SIRCL 的长链参数也不同于 T=6 的 `R=2, λ=0.1`。

## 已准备的启动入口

复用并扩展 [`train_llama1b.sh`](../CODI/train_on_gsm8k_dataset/train_llama1b.sh)，没有新增平行训练系统：

- `--num-latent N` 或 `CODI_NUM_LATENT` 指定长度；训练、评测的 `num_latent` 及评测的 `inf_latent_iterations` 对齐。
- T 不为 6 时自动在实验名中加入 `_latentN`，避免覆盖原有 6-token 目录。
- T=16/32 默认沿用上表历史 epoch、梯度累积及 SIRCL 配方；T=6 的默认值保持原状。
- 可用 `--epochs`、`--grad-acc` 和已有 `CODI_SIRCL_*` 环境变量覆盖配方。
- `--dry-run` 输出真实训练命令和评测命令示例，不激活环境、不下载资产、不创建输出目录。
  `checkpoint-DRY_RUN` 仅为评测命令中的占位符；正式执行仍遍历真实保存的 checkpoint。

例如，下面只检查一对 **统一 12 epoch** 的 T=16 命令；它是新的对照配方，不是旧 run 的断点续训：

```bash
CODI_SEED=11 CODI_POST_TRAIN_DATASETS="gsm8k svamp gsm-hard asdiv" \
  bash CODI/train_on_gsm8k_dataset/train_llama1b.sh \
  --num-latent 16 --variant simcon --epochs 12 --grad-acc 1 --dry-run

CODI_SEED=11 CODI_POST_TRAIN_DATASETS="gsm8k svamp gsm-hard asdiv" \
  bash CODI/train_on_gsm8k_dataset/train_llama1b.sh \
  --num-latent 16 --sircl --epochs 12 --grad-acc 1 --dry-run
```

T=32 使用 `--num-latent 32`，默认 SIRCL R 会变为 10。
正式新一轮需要使用新的 `CODI_MULTIMODEL_TAG`，并通过已有 `prepare_assets.sh` 把模型和离线数据准备到新实验树。

## 盘点时的后续检查项

1. 明确本轮覆盖范围：优先 T=16/32、SIM-CoT 与 SIM-CoT+SIRCL，还是再加入多 seed；本次未自行扩展 seed。
2. 明确是沿用旧 10/12-epoch 配方，还是统一 epoch、global batch、cosine/warmup 日程做长度对照。
   若目标是严格的长度效应比较，T=6 对照也应使用同样配方，旧结果仅作参考。
3. 同步经过核对的启动器到 HPC3。远端和本地 `CODI/src/model.py` 哈希一致；`CODI/train.py` 有差异，
   已保存 diff，不能用整个目录的无差别覆盖代替核对。
4. HPC3 `.venv` 可用：Python 3.12.12、torch 2.9.1+cu128、transformers 4.57.5、peft 0.18.1、datasets 4.5.0。
   LLaMA-1B 本地权重存在；已有训练 tokenized cache 在旧 stage 的 `cache/tokenized/`。
   通用准备脚本预期的 `cache/dataset_cache/dataset_icot_0a5b3650760a22ea.pt` 路径不存在，不能据此声称整个离线数据流已就绪，
   也不能把几处猜测的 `CODI/local_datasets/` 缺失目录等同于实际评测缓存不存在。
5. 在 GPU smoke 中核验离线数据、实际训练 step、T=16/32 显存和评测长度；通过后再做正式 Slurm 提交。
   当前可见 `debug` 限时 30 分钟，`acd_u` / `acd_ue` 为 7 天；资源形状需按本轮方案选择。
6. 正式报告区分最后 checkpoint 与诊断性 checkpoint sweep，不能从测试集挑 checkpoint 后充当固定终期结果。

## 验证及原始审计记录

- 10 个独立启动计划测试通过，涵盖 6/16/32、baseline/SIRCL、非法长度和 dry run 无运行副作用。
- 修改的 shell 文件通过 `bash -n`；新增 Python 测试通过 Ruff / Black 检查。
- 已实际 dry-run 一组 T=16、10 epoch、global batch 128 的 SIRCL 命令，训练及评测长度均为 16。
- 未运行 GPU smoke、训练或新评测；未同步或覆盖远端源码。

原始 JSON、源码 diff 及后续 dry-run 记录保存在本地忽略目录：

```text
CODI_rebuttal_runs/rebuttal_20260325/continuation_audit_20261017/
  hpc3_inventory.json
  hpc3_results_and_readiness.json
  hpc3_training_recipes.json
  historical_long_checkpoint_args.json
  hpc3_train.py
  train_source_diff.patch
```
