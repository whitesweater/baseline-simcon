# LLaMA3B CommonsenseQA / SFT-CoT Training Artifact Summary

Generated on 2026-05-23 from the local workspace:
`/hpc2hdd/home/yhao481/jhupload/proj/baseline`.

This note summarizes the local training configurations, retained artifacts,
intermediate checkpoints, final selected checkpoints, and measured accuracies
for the LLaMA-3.2-3B related CommonsenseQA and SFT-CoT runs.

## Executive Summary

| Run | Configuration source | Artifact root | Final checkpoint used | Accuracy |
|---|---|---|---|---:|
| CommonsenseQA LLaMA3B SimCoT/decoder | `CODI/scripts/train_llama3b_commonsenseqa_decoder_single_a800.sh` | `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/` | `checkpoint-3688` | 78.6241% |
| CommonsenseQA LLaMA3B SimCoT/decoder debug retest | `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/retests/retest_debug_20260523_221130_CST/scripts/retest_llama3b_decoder_commonsense_debug.sbatch` | `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/retests/retest_debug_20260523_221130_CST/` | `checkpoint-3688` | 78.6241% |
| CommonsenseQA LLaMA3B SimCoT+SIRCL/decoder | `CODI/scripts/train_llama3b_commonsenseqa_decoder_sircl_single_a800.sh` | `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_sircl_v1/` | `checkpoint-3688` | 79.0336% |
| CommonsenseQA LLaMA3B SFT-CoT single-A800 | `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_sft_cot_v1/` run artifacts | `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_sft_cot_v1/` | `checkpoint-4104` | 67.4857% |
| GSM8K LLaMA3B SFT/CoT Coconut YAML | `Coconut/args/gsm_cot_llama3.yaml`; local copied config `llama3b_sft_container4.yaml` | `CODI_rebuttal_runs/rebuttal_20260325/llama3b_sft_container4_20260505T080956Z/` | `checkpoint_25` | GSM8K 71.3419%; SVAMP 72.7000%; GSM-Hard 21.0766%; ASDiv 74.1866% |

## Shared Model / Dataset Context

- Base model: `Llama-3.2-3B-Instruct`
- CommonsenseQA dataset key in CODI scripts: `commonsense`
- CommonsenseQA evaluation total: `1221` validation samples
- Multi-model staged model root:
  `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/models/Llama-3.2-3B-Instruct`

## Run 1: CommonsenseQA LLaMA3B SimCoT/decoder

### Configuration

Source script:
`CODI/scripts/train_llama3b_commonsenseqa_decoder_single_a800.sh`

Key settings:

| Setting | Value |
|---|---|
| `RUN_ROOT` | `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1` |
| `EXPT_NAME` | `commonsense_llama3b__decoder_single_a800_r01` |
| `data_name` | `commonsense` |
| `num_train_epochs` | `8` |
| `learning_rate` | `3e-4` |
| `per_device_train_batch_size` | `16` |
| `gradient_accumulation_steps` | `1` |
| `seed` | `11` |
| `model_max_length` | `512` |
| precision | `bf16` |
| LoRA | enabled, `lora_r=128`, `lora_alpha=32` |
| latent tokens | `num_latent=6` |
| projection | enabled, `prj_dim=3072`, `prj_dropout=0.0` |
| decoder | enabled |
| distillation factor | `20` |
| periodic test datasets | `commonsense` |

### Training Artifacts

Artifact root size observed locally: about `128G`.

Output root:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/outputs/llama3b/decoder/commonsense_llama3b__decoder_single_a800_r01/Llama-3.2-3B-Instruct/ep_8/lr_0.0003/seed_11/`

Retained checkpoints:

- `checkpoint-461`
- `checkpoint-922`
- `checkpoint-1383`
- `checkpoint-1844`
- `checkpoint-2305`
- `checkpoint-2766`
- `checkpoint-3227`
- `checkpoint-3688`

Final selected/evaluated checkpoint:
`checkpoint-3688`

Observed size of final checkpoint: about `15G`.

### Result

Result CSV:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/results/llama3b/decoder_single_a800_r01/summary/all_results.csv`

Success marker:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/results/llama3b/decoder_single_a800_r01/success.marker`

Result row:

| Dataset | Checkpoint | Accuracy | Correct / Total | Validated at |
|---|---|---:|---:|---|
| CommonsenseQA | `checkpoint-3688` | 78.6241% | 959 / 1221 | 2026-05-04 16:18:24 CST |

### Debug Queue Retest (2026-05-23)

The CommonsenseQA LLaMA3B SimCoT/decoder checkpoint was retested from the
management node via Slurm `debug` queue without writing into the original
result directory. The original result directory remains:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/results/llama3b/decoder_single_a800_r01/`

Retest root:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/retests/retest_debug_20260523_221130_CST/`

Retest sbatch:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/retests/retest_debug_20260523_221130_CST/scripts/retest_llama3b_decoder_commonsense_debug.sbatch`

Runtime details:

| Field | Value |
|---|---|
| Queue | `debug` |
| GPU request | `--gres=gpu:1` |
| Node | `gpu3-9` |
| Successful Slurm job | `9770405` |
| Slurm elapsed | `00:03:03` |
| First attempt | `9770400`, failed before evaluation with exit `127:0` because the initial environment had no `python` command |
| Python used for successful run | `/hpc2hdd/home/yhao481/trash_bin/baseline/.venv/bin/python` |
| Batch size | `8` |

Retest outputs:

- Result CSV:
  `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/retests/retest_debug_20260523_221130_CST/results/batch_8/summary/all_results.csv`
- Success marker:
  `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/retests/retest_debug_20260523_221130_CST/results/batch_8/success.marker`
- Retest summary:
  `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/retests/retest_debug_20260523_221130_CST/retest_summary.md`
- Logs:
  `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_v1/retests/retest_debug_20260523_221130_CST/logs/`

Retest result:

| Dataset | Checkpoint | Accuracy | Correct / Total | Retest timestamp |
|---|---|---:|---:|---|
| CommonsenseQA | `checkpoint-3688` | 78.6241% | 959 / 1221 | 2026-05-23 22:44:02 CST |

The debug retest exactly matches the earlier retained result for this
checkpoint: `78.6241%` on `959 / 1221` CommonsenseQA validation samples.

## Run 2: CommonsenseQA LLaMA3B SimCoT+SIRCL/decoder

### Configuration

Source script:
`CODI/scripts/train_llama3b_commonsenseqa_decoder_sircl_single_a800.sh`

Key settings:

| Setting | Value |
|---|---|
| `RUN_ROOT` | `CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_sircl_v1` |
| `EXPT_NAME` | `commonsense_llama3b__decoder_sircl_single_a800_r01` |
| `data_name` | `commonsense` |
| `num_train_epochs` | `8` |
| `learning_rate` | `3e-4` |
| `per_device_train_batch_size` | `16` |
| `gradient_accumulation_steps` | `1` |
| `seed` | `11` |
| `model_max_length` | `512` |
| precision | `bf16` |
| LoRA | enabled, `lora_r=128`, `lora_alpha=32` |
| latent tokens | `num_latent=6` |
| projection | enabled, `prj_dim=3072`, `prj_dropout=0.0` |
| decoder | enabled |
| SIRCL / trajectory consistency | enabled |
| `trajectory_space_type` | `euclidean` |
| `trajectory_radius_threshold` | `2` |
| `trajectory_loss_factor` | `0.1` |
| periodic test datasets | `commonsense` |

### Training Artifacts

Artifact root size observed locally: about `128G`.

Output root:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_sircl_v1/outputs/llama3b/decoder_sircl/commonsense_llama3b__decoder_sircl_single_a800_r01/Llama-3.2-3B-Instruct/ep_8/lr_0.0003/seed_11/`

Retained checkpoints:

- `checkpoint-461`
- `checkpoint-922`
- `checkpoint-1383`
- `checkpoint-1844`
- `checkpoint-2305`
- `checkpoint-2766`
- `checkpoint-3227`
- `checkpoint-3688`

Final selected/evaluated checkpoint:
`checkpoint-3688`

Observed size of final checkpoint: about `15G`.

### Result

Result CSV:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_sircl_v1/results/llama3b/decoder_sircl_single_a800_r01/summary/all_results.csv`

Success marker:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_llama3b_decoder_sircl_v1/results/llama3b/decoder_sircl_single_a800_r01/success.marker`

Result row:

| Dataset | Checkpoint | Accuracy | Correct / Total | Validated at |
|---|---|---:|---:|---|
| CommonsenseQA | `checkpoint-3688` | 79.0336% | 965 / 1221 | 2026-05-04 18:26:58 CST |

## Run 3: CommonsenseQA LLaMA3B SFT-CoT single-A800

### Configuration

This run is the local single-A800 CommonsenseQA SFT-CoT run under:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_sft_cot_v1/`

Key settings from the run supervisor/config path:

| Setting | Value |
|---|---|
| target | `llama3b` |
| run name | `commonsense_llama3b__sft_cot_single_a800_r01` |
| dataset | `zen-E/CommonsenseQA-GPT4omini` |
| `num_train_epochs` | `8` |
| `learning_rate` | `5e-5` |
| initial train batch | `16` |
| eval batch | `8` |
| `gradient_accumulation_steps` | `1` |
| `model_max_length` | `512` |
| precision | `bf16` |
| gradient checkpointing | enabled |
| LoRA | enabled, `lora_r=128`, `lora_alpha=32`, `lora_dropout=0.0` |
| `max_new_tokens` | `128` |
| `save_total_limit` | `3` |

### Training Artifacts

Artifact root size observed locally: about `12G`.

Output root:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_sft_cot_v1/outputs/llama3b/sft_cot_single_a800_r01/`

Retained checkpoints:

- `checkpoint-3078`
- `checkpoint-3591`
- `checkpoint-4104`

Final selected/evaluated checkpoint:
`checkpoint-4104`

Observed size of final checkpoint: about `2.2G`.

### Result

Result CSV:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_sft_cot_v1/results/llama3b/sft_cot_single_a800_r01/summary/all_results.csv`

Success marker:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_sft_cot_v1/results/llama3b/sft_cot_single_a800_r01/success.marker`

Predictions:
`CODI_rebuttal_runs/rebuttal_20260325/single_a800_commonsense_sft_cot_v1/results/llama3b/sft_cot_single_a800_r01/predictions.jsonl`

Result row:

| Dataset | Checkpoint | Accuracy | Correct / Total | Validated at |
|---|---|---:|---:|---|
| CommonsenseQA | `checkpoint-4104` | 67.4857% | 824 / 1221 | 2026-05-04 22:19:16 CST |

## Run 4: GSM8K LLaMA3B SFT/CoT Coconut YAML

### Configuration

Original YAML:
`Coconut/args/gsm_cot_llama3.yaml`

Local copied run config:
`CODI_rebuttal_runs/rebuttal_20260325/llama3b_sft_container4_20260505T080956Z/configs/llama3b_sft_container4.yaml`

Important note: the original relative checkpoint location
`Coconut/ckpts/gsm-cot-llama3` is not present locally now. The retained
local run artifacts are under the rebuttal/container4 run root listed below.

Key settings:

| Setting | Value |
|---|---|
| project | `coconut` |
| name | `gsm-cot-llama3-container4` |
| base model | `Llama-3.2-3B-Instruct` |
| `coconut` | `false` |
| `cot` | `true` |
| `no_cot` | `false` |
| `c_thought` | `0` |
| `num_epochs` | `25` |
| `lr` | `5e-5` |
| `batch_size_training` | `32` |
| `gradient_accumulation_steps` | `1` |
| precision | `bf16` |
| training method | `only_base_causallm` |
| train path | `Coconut/data/gsm_train.json` |
| val path | `Coconut/data/gsm_test.json` |

### Training Artifacts

Artifact root size observed locally: about `169G`.

Checkpoint root:
`CODI_rebuttal_runs/rebuttal_20260325/llama3b_sft_container4_20260505T080956Z/ckpts/gsm-cot-llama3-container4/`

Retained checkpoints:
`checkpoint_1` through `checkpoint_25`

Final selected/evaluated checkpoint:
`checkpoint_25`

Observed size of final checkpoint: about `6.8G`.

### Result

Summary CSV:
`CODI_rebuttal_runs/rebuttal_20260325/llama3b_sft_container4_20260505T080956Z/llama3b_sft_math_summary.csv`

Result rows:

| Dataset | Checkpoint | Accuracy | Correct / Total |
|---|---|---:|---:|
| GSM8K | `checkpoint_25` | 71.3419% | 941 / 1319 |
| SVAMP | `checkpoint_25` | 72.7000% | 727 / 1000 |
| GSM-Hard | `checkpoint_25` | 21.0766% | 278 / 1319 |
| ASDiv | `checkpoint_25` | 74.1866% | 1710 / 2305 |

## No-CoT YAML Search Result

The user suspected a no-CoT counterpart for the Coconut SFT/CoT YAML. A
read-only search of local YAML/config/run artifacts found no LLaMA3B /
`Llama-3.2-3B-Instruct` no-CoT configuration or run artifact.

The LLaMA3B Coconut SFT/CoT configs present locally are explicitly CoT:

- `Coconut/args/gsm_cot_llama3.yaml`: `cot: True`, `no_cot: False`
- `Coconut/args/gsm_cot_llama3_eval.yaml`: `cot: True`, `no_cot: False`
- `CODI_rebuttal_runs/rebuttal_20260325/llama3b_sft_container4_20260505T080956Z/configs/llama3b_sft_container4.yaml`: `cot: true`, `no_cot: false`
- `CODI_rebuttal_runs/rebuttal_20260325/llama3b_sft_container4_20260505T080956Z/configs/llama3b_sft_container4_eval.yaml`: `cot: true`, `no_cot: false`

The no-CoT artifacts found locally are for GPT-2 and LLaMA1B:

| Scope | Config / artifact | Model | Final checkpoint / result |
|---|---|---|---|
| GSM8K no-CoT training | `myy/args/gsm_no_cot_gpt2.yaml` | GPT-2 | `CODI_rebuttal_runs/rebuttal_20260325/myy_coconut_gsm8k_no_cot/ckpts/gsm-gpt2-no-cot/checkpoint_23` |
| GSM8K no-CoT multidataset eval | `CODI_rebuttal_runs/rebuttal_20260325/myy_gsm_no_cot_gpt2_eval_20260506T145721/configs/eval_gsm_no_cot_gpt2_ckpt23_multidataset.yaml` | GPT-2 | summary in `CODI_rebuttal_runs/rebuttal_20260325/myy_gsm_no_cot_gpt2_eval_20260506T145721/summary.csv` |
| GPT-2 no-CoT fresh eval comparison | `CODI_rebuttal_runs/rebuttal_20260325/gpt2_sft_nocot_fresh_eval_20260506/configs/gpt2_no_cot_trained_eval.yaml` | GPT-2 | summary in `CODI_rebuttal_runs/rebuttal_20260325/gpt2_sft_nocot_fresh_eval_20260506/gpt2_sft_nocot_fresh_summary.csv` |
| CommonsenseQA no-CoT continuation | `CODI_rebuttal_runs/rebuttal_20260325/myy_gpt2_no_cot_commonsense_train_20260506T152530/configs/train_commonsense_gpt2_no_cot_from_ckpt23.yaml` | GPT-2 | latest checkpoint `checkpoint_5`; see `train_completion_summary.json` |
| CommonsenseQA no-CoT continuation | `CODI_rebuttal_runs/rebuttal_20260325/myy_llama1b_no_cot_commonsense_train_20260506T162653/configs/train_commonsense_llama1b_no_cot.yaml` | LLaMA1B | latest checkpoint `checkpoint_1`; see `train_completion_summary.json` |

Key no-CoT GPT-2 multidataset results from
`CODI_rebuttal_runs/rebuttal_20260325/gpt2_sft_nocot_fresh_eval_20260506/gpt2_sft_nocot_fresh_summary.csv`:

| Method | Dataset | Accuracy | Correct / Total |
|---|---|---:|---:|
| GPT-2 no-CoT | GSM8K | 17.8923% | 236 / 1319 |
| GPT-2 no-CoT | SVAMP | 20.6000% | 206 / 1000 |
| GPT-2 no-CoT | GSM-Hard | 3.4117% | 45 / 1319 |
| GPT-2 no-CoT | ASDiv | 27.0716% | 624 / 2305 |

## Local Availability Check

As of this inspection, the following are present locally:

- CommonsenseQA decoder result CSV and `success.marker`
- CommonsenseQA decoder+SIRCL result CSV and `success.marker`
- CommonsenseQA SFT-CoT result CSV, `success.marker`, and `predictions.jsonl`
- CommonsenseQA decoder checkpoints through `checkpoint-3688`
- CommonsenseQA decoder+SIRCL checkpoints through `checkpoint-3688`
- CommonsenseQA SFT-CoT checkpoints through `checkpoint-4104`
- Coconut/container4 SFT-CoT checkpoints through `checkpoint_25`
- Coconut/container4 math summary CSV
- CommonsenseQA decoder debug retest sbatch, logs, result CSV,
  `success.marker`, and `retest_summary.md`
- GPT-2 no-CoT YAML/config/result artifacts listed above
- LLaMA1B no-CoT CommonsenseQA continuation artifacts listed above

The following original relative path is not present locally:

- `Coconut/ckpts/gsm-cot-llama3`

No local `no_cot: true` LLaMA3B / `Llama-3.2-3B-Instruct` YAML or run
artifact was found.
