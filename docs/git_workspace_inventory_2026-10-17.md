# Git 工作区整理清单（2026-10-17）

本文保留第一次盘点时的文件快照；下面的 76 项计数不是清理提交后的工作区状态。
随后用户明确要求清空 Git 待提交状态：现有源码和文档按用途提交，缓存与生成结果继续忽略，运行状态文件只保留在本地。

## 后续清理决策

- 保留已有源码及实验脚本，分组提交，不丢弃未提交工作。
- 移除 `CODI/train_on_gsm8k_dataset/slurm*` 的整类忽略规则，纳入此前被隐藏的 17 个源码启动器，避免新提交的脚本缺少依赖。
- `CODI/qwentrain/daemon/STATUS.md` 是持续变化的运行状态文件，停止 Git 跟踪；已有内容保留在原处，现有 `CODI/qwentrain/daemon/` 规则继续忽略它。
- 根目录 `LICENSE` 的删除在本次整理前已存在，将单独记录为提交，不将其解释为新的许可证声明；`Coconut/LICENSE` 等子项目许可证保留。
- 现有 12 个 Coconut 单元测试通过；待提交 Python / shell 文件完成静态语法检查。没有执行 GPU 训练或多 seed 实验。

## 第一次盘点快照

第一次检查从 `git status --short --untracked-files=all` 出发，仅修改 `.gitignore` 并新增结果/工作区索引；当时没有执行提交、暂存、删除或移动。

## 整理结果

- 整理前：80 项，13 个已修改文件、1 个删除、66 个未跟踪文件。
- 整理后：76 项，13 个已修改文件、1 个删除、62 个未跟踪文件（包含本次新增的 3 个索引文件）。
- 7 个原未跟踪生成/本地文件已被精确规则忽略，文件仍在原处；其余源码和文档按下面的用途分组，作为后续审阅/提交清单。
- 修复 `.gitignore` 中一条误拼接的 `Coconut/wandb/latest-run` 重复规则；保留其余已有规则和 `latent_sweep_gsm8k/` 忽略项。

| 忽略规则 | 原未跟踪文件 | 原因 |
| --- | --- | --- |
| `/.codex/config.toml` | 1 | 机器上的 agent 配置 |
| `/data/hf_eval_cache/` | 2 | 下载/生成的 ASDiv、GSM-Hard 评测缓存 |
| `/tmp/` | 1 | `tmp/pdfs/document.txt` 等临时提取文件 |
| `/CODI/plots/results1111/` | 3 | `plot_latent_sweep.py` 生成的 CSV/图，数值出处见结果索引 |

## 需单独审阅的状态

- 首次盘点时 `LICENSE` 已删除，后续按上文决策单独记录。
- 首次盘点时 `CODI/qwentrain/daemon/STATUS.md` 仍受 Git 跟踪，后续按上文决策只保留本地文件。
- 首次盘点时 `.gitignore` 隐藏了 `CODI/train_on_gsm8k_dataset/slurm*` 启动器，后续已经移除此规则。
- 不把训练失败、已取消启动器或保留报告，等同于原始 checkpoint / predictions 已在本机存在。详见 [结果位置索引](latent_token_results.md)。

## 按用途分组的待提交文件

`M` 为已跟踪文件修改，`D` 为删除，`??` 为未跟踪。以下是清单，不代表已审阅通过或已经提交。

### 1. 本次忽略规则整理（1 项）

| 状态 | 文件 |
| --- | --- |
| `M` | `.gitignore` |

### 2. 单独检查的既有变更（2 项）

| 状态 | 文件 |
| --- | --- |
| `M` | `CODI/qwentrain/daemon/STATUS.md` |
| `D` | `LICENSE` |

### 3. CODI 训练核心、6-token 多 seed 和无 decoder 实验（25 项）

| 状态 | 文件 |
| --- | --- |
| `M` | `CODI/src/model.py` |
| `??` | `CODI/src/quadratic_center_loss.py` |
| `M` | `CODI/train.py` |
| `??` | `CODI/train_on_gsm8k_dataset/analyze_llama1b_nodecoder_multiseed.py` |
| `??` | `CODI/train_on_gsm8k_dataset/eval_llama1b_nodecoder_formal_sweep.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/eval_llama1b_nodecoder_missing_svamp.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/eval_llama1b_nodecoder_retry1_final.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/eval_llama1b_nodecoder_seed11.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/eval_llama1b_nodecoder_seed22_checkpoint_sweep.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_dual_cluster_training_race.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_hpc2_gpu_containers.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_llama1b_multiseed.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_llama1b_multiseed_final.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_llama1b_nodecoder_hpc2.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_llama1b_nodecoder_multiseed.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_llama1b_nodecoder_quadratic_eval.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_llama1b_nodecoder_quadratic_seed22.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_llama1b_nodecoder_quadratic_sweep.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_llama1b_nodecoder_retry1_evals.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_llama1b_nodecoder_seed22_retry1.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/monitor_llama1b_simcot_sircl_seed22_repro.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/prepare_llama1b_nodecoder_provenance.py` |
| `M` | `CODI/train_on_gsm8k_dataset/train_llama1b.sh` |
| `??` | `CODI/train_on_gsm8k_dataset/train_llama1b_nodecoder.sh` |
| `M` | `CODI/train_on_gsm8k_dataset/train_llama8b.sh` |

### 4. CODI CommonsenseQA、评测和 SIRCL 分析脚本（16 项）

| 状态 | 文件 |
| --- | --- |
| `??` | `CODI/qwentrain/slurm_eval_commonsense_checkpoint_sweep_debug.sh` |
| `??` | `CODI/qwentrain/slurm_eval_gpt2_simcot_pair_debug.sh` |
| `??` | `CODI/qwentrain/slurm_eval_gpt2_simcot_sircl_debug.sh` |
| `??` | `CODI/qwentrain/slurm_eval_missing_completed_debug.sh` |
| `??` | `CODI/qwentrain/slurm_train_commonsense_sircl.sh` |
| `??` | `CODI/scripts/euclidean_16_comm.sh` |
| `??` | `CODI/scripts/measure_sircl_preprojection.py` |
| `??` | `CODI/scripts/slurm_commonsense_llama1b_simcot_16_emergency.sh` |
| `??` | `CODI/scripts/slurm_commonsense_llama1b_simcot_32_emergency.sh` |
| `??` | `CODI/scripts/slurm_debug_eval_commonsense_simcot_posthoc.sh` |
| `??` | `CODI/scripts/slurm_eval_commonsense_simcot_posthoc.sh` |
| `??` | `CODI/scripts/slurm_measure_sircl_preprojection_debug.sh` |
| `??` | `CODI/scripts/slurm_measure_sircl_preprojection_full.sh` |
| `??` | `CODI/scripts/train_commonsense_sft_cot_single_a800.py` |
| `??` | `CODI/scripts/train_llama3b_commonsenseqa_decoder_single_a800.sh` |
| `??` | `CODI/scripts/train_llama3b_commonsenseqa_decoder_sircl_single_a800.sh` |

### 5. Coconut 训练、评测、失败分析及配套测试（25 项）

| 状态 | 文件 |
| --- | --- |
| `??` | `Coconut/analyze_paired_predictions.py` |
| `M` | `Coconut/coconut.py` |
| `??` | `Coconut/experiments/sircl_failure_analysis/README.md` |
| `??` | `Coconut/experiments/sircl_failure_analysis/generate_configs.py` |
| `??` | `Coconut/experiments/sircl_failure_analysis/monitor.py` |
| `??` | `Coconut/experiments/sircl_failure_analysis/prepare_commonsense.py` |
| `??` | `Coconut/experiments/sircl_failure_analysis/run_analysis.sh` |
| `??` | `Coconut/experiments/sircl_failure_analysis/slurm_calibration_probe.sbatch` |
| `??` | `Coconut/experiments/sircl_failure_analysis/slurm_commonsense_calibration.sbatch` |
| `??` | `Coconut/experiments/sircl_failure_analysis/slurm_eval_a800.sbatch` |
| `??` | `Coconut/experiments/sircl_failure_analysis/slurm_eval_smoke.sbatch` |
| `??` | `Coconut/experiments/sircl_failure_analysis/slurm_monitor.sbatch` |
| `??` | `Coconut/experiments/sircl_failure_analysis/slurm_smoke.sbatch` |
| `??` | `Coconut/experiments/sircl_failure_analysis/slurm_train_a800.sbatch` |
| `??` | `Coconut/experiments/sircl_failure_analysis/start_monitor.sh` |
| `??` | `Coconut/experiments/sircl_failure_analysis/submit_formal.sh` |
| `??` | `Coconut/experiments/sircl_failure_analysis/submit_smoke.sh` |
| `M` | `Coconut/preprocessing/all_data.py` |
| `M` | `Coconut/run.py` |
| `M` | `Coconut/run_eval.py` |
| `??` | `Coconut/test_analyze_paired_predictions.py` |
| `??` | `Coconut/test_coconut_sircl.py` |
| `??` | `Coconut/test_run_eval_trajectory.py` |
| `??` | `Coconut/test_sircl_monitor.py` |
| `M` | `Coconut/trajectory_consistency.py` |

### 6. 绘图与分析源码（3 项）

| 状态 | 文件 |
| --- | --- |
| `M` | `CODI/plots/plot_ablation.py` |
| `M` | `CODI/plots/plot_latent_sweep.py` |
| `??` | `scripts/split_distance_to_final_boxplots.py` |

### 7. 文档与轻量结果索引（4 项）

| 状态 | 文件 |
| --- | --- |
| `??` | `docs/git_workspace_inventory_2026-10-17.md` |
| `??` | `docs/latent_token_result_inventory.csv` |
| `??` | `docs/latent_token_results.md` |
| `??` | `docs/llama3b_commonsense_training_artifacts_2026-05-23.md` |

## 验证范围

- 校验本次结果索引内的来源文件、CSV 结果目录和 Markdown 本地链接。
- 对本次修改的忽略规则做正向/反向检查：本地文件与生成结果应被忽略，保留的源码与新索引应仍可提交。
- 对待提交 Python / shell 文件做静态语法检查；不把它描述为训练/评测功能测试。
- 对照整理前内容哈希确认已有文件未被本次任务改写（`.gitignore` 除外），并核对暂存区未变化。
- 没有启动 GPU 任务、下载模型或执行现有训练测试。
