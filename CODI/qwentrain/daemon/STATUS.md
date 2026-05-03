# 训练任务汇总

更新时间：2026-05-03 18:50 CST

依据：V2 scheduler `--status`、`state/*.tsv`、`queue.tsv`、训练/评测 `nohup_logs/*.log`、本地 checkpoint/result 目录、`squeue`，debug/radius/8gpu-ep20 队列评测汇总 CSV，以及 Coconut `run_eval.py -d all` 结果 JSON。

## 2026-05-03 18:45 更新：commonsense SIRCL 训练已提交 Slurm

口径：这次补跑的是 **commonsense** 数据集的 **SimCoT+SIRCL** 训练，不是前面 GSM8K sweep。统一参数为 `per_device_train_batch_size=32`、`gradient_accumulation_steps=1`，并在训练侧关闭 `run_test_on_save`，避免边训边测干扰排队与吞吐。

提交证据：
- Qwen3-0.6B：Slurm job `9717476`，`codi_comm_qwen_sircl`，`i64m1tga800u`，当前 `PENDING (Priority)`。
- GPT-2：Slurm job `9717477`，`codi_comm_gpt2_sircl`，`i64m1tga800u`，当前 `PENDING (Priority)`。
- 两个 job 的 `scontrol show job` 都已确认分配 `4 GPU / 24 CPU / 240G`，`WorkDir=/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI`。

预期输出：
- Qwen3-0.6B：`/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/outputs/simcot_sircl/commonsense_qwen3_06b__simcot_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11`
- GPT-2：`/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/outputs/gpt2/simcot_sircl/commonsense_gpt2_latent_decoder-ddp__simcot_sircl/gpt2/ep_40/lr_0.003/seed_11`
- 新提交脚本：`CODI/qwentrain/slurm_train_commonsense_sircl.sh`
- 后台 watch 报告：`.omx/reports/commonsense_sircl_train_9717476_9717477.md`；PID 文件：`.omx/reports/commonsense_sircl_train_9717476_9717477.monitor.pid`。

## 2026-05-03 18:29 更新：Commonsense checkpoint sweep debug 结果

口径：本节只覆盖 `commonsense` 单数据集 checkpoint sweep，结果单独写入 `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_commonsense_debug/`；不覆盖 `results/commonsense_post_train/*` final-only 锚点，也不混入上方 six-dataset `best avg` 表。执行 wrapper 为 `CODI/qwentrain/slurm_eval_commonsense_checkpoint_sweep_debug.sh`（`debug` 分区、单任务 `gpu:1`、`00:30:00`）。

提交 / 完成证据：
- 最终按用户给定上限控制为 **8 个 array tasks**：Qwen 10 个 checkpoint -> `9717438_[0-4]`，5 tasks，每 task 2 个；GPT-2 40 个 checkpoint -> `9717439_[0-2]`，3 tasks，分片 13/13/14。
- `sacct`：`9717438_[0-4]` 与 `9717439_[0-2]` 均为 `debug COMPLETED ExitCode=0:0`；Qwen array elapsed 约 `00:07:33` 到 `00:15:38`，GPT-2 array elapsed 约 `00:03:18` 到 `00:03:33`。
- 早先超过上限的试提交 `9717433`/`9717434` 已取消，不纳入结果；Qwen partial root 已移到 `.../seed_11.cancelled_9717433_20260503_174005`。最终 active summary 的 `sweep_failures.txt` 均为空。
- 人类可读汇总报告：`.omx/reports/commonsense_checkpoint_sweep_debug_9717438_9717439.md`。

| target | 完整性 | best | final / final-only anchor | Top-5 commonsense checkpoints | CSV |
| --- | --- | --- | --- | --- | --- |
| `qwen3_06b_simcot` | `10` rows = `10/10` ckpt，dataset=`commonsense` | `checkpoint-232`：54.71% (`668/1221`) | sweep final `checkpoint-580`：47.83% (`584/1221`)，rank #3；此前 final-only anchor 为 47.67% (`582/1221`) | `232` 54.71%, `464` 49.96%, `580` 47.83%, `174` 45.54%, `522` 45.13% | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_commonsense_debug/qwen3_06b_simcot/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv) |
| `gpt2_simcot` | `40` rows = `40/40` ckpt，dataset=`commonsense` | `checkpoint-1235`：44.14% (`539/1221`)；`checkpoint-1820` 同为 44.14% (`539/1221`) | sweep final `checkpoint-2600`：42.83% (`523/1221`)，rank #10；此前 final-only anchor 为 42.75% (`522/1221`) | `1235` 44.14%, `1820` 44.14%, `1560` 43.90%, `1690` 43.65%, `2275` 43.57% | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_commonsense_debug/gpt2_simcot/commonsense_gpt2_latent_decoder-ddp__simcot/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv) |

结论：commonsense 单数据集上，Qwen3-0.6B SimCoT 的最佳 checkpoint 不是 final，而是 `checkpoint-232`（比 final 高 `+6.88 pp`）；GPT-2 SimCoT 最佳 checkpoint 也不是 final，而是 `checkpoint-1235`/`checkpoint-1820` 并列（比 final 高 `+1.31 pp`）。

## 2026-05-02 16:30 更新：8 卡 `myy` CoT 与 Qwen3 CODI ep20 运行结果

口径：以下三条训练任务均在历史 `hpc2-a800-8` 容器上用 `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` 运行；状态来自 Scheduler V2 `state/*.tsv`、远端 GPU/进程探测、`nohup_logs/*.log` 和 checkpoint 目录。后续 Coconut `run_eval.py -d all` 对 `myy` 两个 CoT checkpoint 的独立评测也已完成。当前 gpux 容器池已切换为唯一可用容器 `hpc2-a800-1`，4 张 A800-80G，当前 idle，`queue.tsv` 没有剩余 `gpu01234567` 任务。

| tag | 运行状态 | 测试 / 验证结果 | 产物 |
| --- | --- | --- | --- |
| `myy.gsm_cot.qwen3_06b.gpu01234567` | 完成：2026-05-01 23:44:06 -> 2026-05-02 03:48:39，`rc=0`，8 卡 `world_size=8`。Coconut all-dataset eval 完成：2026-05-02 17:33:39 -> 19:17:12，`rc=0`。 | `myy/run.py` validation 25 次；best accuracy epoch 2：`327/504 = 64.88%`；final epoch 25：`305/504 = 60.52%`。CoT exact match best epoch 2：`127/504 = 25.20%`；final：`105/504 = 20.83%`。Coconut `run_eval.py -d all` average accuracy：`23.09%`。 | checkpoint 目录：`CODI_rebuttal_runs/rebuttal_20260325/myy_coconut_gsm8k_cot/ckpts/gsm-qwen3-06b-cot-gpu01234567/`，保存了 `checkpoint_1`、`checkpoint_2`。训练日志：`nohup_logs/myy.gsm_cot.qwen3_06b.gpu01234567.log`。eval JSON：`CODI_rebuttal_runs/rebuttal_20260325/myy_coconut_gsm8k_cot/eval_results/gsm-qwen3-06b-cot-gpu01234567/multi_eval_20260502_191710.json`。 |
| `myy.gsm_cot.gpt2.gpu01234567` | 完成：2026-05-02 03:51:17 -> 2026-05-02 04:48:39，`rc=0`，8 卡。Coconut all-dataset eval 完成：2026-05-02 19:18:35 -> 19:22:11，8 卡 retry，`rc=0`。 | `myy/run.py` validation 25 次；best/final accuracy epoch 25：`49/504 = 9.72%`。CoT exact match best epoch 22，并在 final 保持：`21/504 = 4.17%`。Coconut `run_eval.py -d all` average accuracy：`3.19%`。 | checkpoint 目录：`CODI_rebuttal_runs/rebuttal_20260325/myy_coconut_gsm8k_cot/ckpts/gsm-gpt2-cot-gpu01234567/`，保存了 `checkpoint_1,3,6,8,9,10,21,22,23,25`。训练日志：`nohup_logs/myy.gsm_cot.gpt2.gpu01234567.log`。eval JSON：`CODI_rebuttal_runs/rebuttal_20260325/myy_coconut_gsm8k_cot/eval_results/gsm-gpt2-cot-gpu01234567/multi_eval_20260502_192209.json`。 |
| `qwen3_06b.codi.ep20.gpu01234567` | 训练完成：2026-05-02 04:51:32 -> 2026-05-02 14:20:41，`rc=0`，8 卡，`10000/10000` steps。独立 full-sweep eval 完成：2026-05-02 16:41:13 -> 17:17:21，20/20 ckpt，120 rows，`failures=0`。 | six-dataset best avg `checkpoint-2000`：24.77%；GSM8K #1 也是 `checkpoint-2000`：48.22%。训练完成指标为 `train_loss=1.377711155128479`。 | 训练输出：`CODI_rebuttal_runs/rebuttal_20260325/outputs/codi/qwen3_06b_8gpu__codi/Qwen3-0.6B-Base/ep_20/lr_0.0003/seed_11/`，共 `20` 个 checkpoint，最后 `checkpoint-10000`。评测结果：`CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_8gpu_ep20/qwen3_06b_codi_ep20_gpu01234567/Qwen3-0.6B-Base/ep_20/lr_0.0003/seed_11/summary/all_results.csv`。日志：`nohup_logs/qwen3_06b.codi.ep20.gpu01234567.log`、`nohup_logs/qwen3_06b_codi_ep20_gpu01234567_eval.sweep_eval.log`。 |

### `myy` Coconut `run_eval.py -d all` 结果

口径：`Coconut/run_eval.py`，数据集顺序为 `gsm8k/gsm_hard/multi_arith/svamp/asdiv/math500/aime`，`mode=cot`，结果来自 `multi_eval_*.json`。GPT-2 首次单卡 eval 在 `math500` 约 `301/500` 处触发 GPT-2 context 上限相关 CUDA assert；已给 `run_eval.py` 增加按模型 context 动态限制 `max_new_tokens` 与无 padding 的多卡精确分片后，用 8 卡重跑成功。

| tag | checkpoint | avg | GSM8K | GSM-Hard | Multi-Arith | SVAMP | ASDiv | MATH500 | AIME | result JSON / log |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `myy.gsm_cot.qwen3_06b.gpu01234567` | `checkpoint_2` | 23.09% | 62.85% (`829/1319`) | 23.12% (`305/1319`) | 0.00% (`0/180`) | 67.30% (`673/1000`) | 1.13% (`26/2305`) | 7.20% (`36/500`) | 0.00% (`0/30`) | JSON: `CODI_rebuttal_runs/rebuttal_20260325/myy_coconut_gsm8k_cot/eval_results/gsm-qwen3-06b-cot-gpu01234567/multi_eval_20260502_191710.json`; log: `nohup_logs/myy.gsm_cot.qwen3_06b.gpu01234567.eval_all.log` |
| `myy.gsm_cot.gpt2.gpu01234567` | `checkpoint_25` | 3.19% | 8.42% (`111/1319`) | 2.12% (`28/1319`) | 0.00% (`0/180`) | 10.30% (`103/1000`) | 0.09% (`2/2305`) | 1.40% (`7/500`) | 0.00% (`0/30`) | JSON: `CODI_rebuttal_runs/rebuttal_20260325/myy_coconut_gsm8k_cot/eval_results/gsm-gpt2-cot-gpu01234567/multi_eval_20260502_192209.json`; log: `nohup_logs/myy.gsm_cot.gpt2.gpu01234567.eval_all.retry8gpu.log` |

### Base 模型 Coconut `run_eval.py -d all` 结果

口径：`Coconut/run_eval.py -d all`，直接从 base `model_id` 加载，`load_model_path: None`，不加载任何微调 checkpoint；使用 `step_by_step` prompt、`numeric_last` 数字抽取、`decode_generated_only=True`，`eval_batch_size=16`。此前独立 direct-transformers 脚本只用于排查，不纳入正式结论。低值根因已确认是 base 模型 eval prompt / answer extraction 不匹配：Qwen3-0.6B GSM8K 128 条 smoke 中，`plain` 为 4.69% (`6/128`)，`answer` 为 13.28% (`17/128`)，`step_by_step` 为 20.31% (`26/128`)；正式全量 eval 使用 `step_by_step` 口径。GPT-2 先前 2 卡 DDP 同口径结果为 avg 0.84%、GSM8K 2.12% (`28/1319`)；按用户要求已改为单卡、非 `torchrun`、非 DDP 重跑，以下 GPT-2 行采用该单卡结果。

| tag | base model | Slurm job | avg | GSM8K | GSM-Hard | Multi-Arith | SVAMP | ASDiv | MATH500 | AIME | result JSON / log |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `base.qwen3_06b.coconut_eval.step_all` | `models/Qwen3-0.6B-Base` | `9716879`，`debug`，`COMPLETED`，`00:15:40` | 13.94% | 23.73% (`313/1319`) | 8.04% (`106/1319`) | 0.00% (`0/180`) | 48.20% (`482/1000`) | 0.82% (`19/2305`) | 16.80% (`84/500`) | 0.00% (`0/30`) | JSON: `CODI_rebuttal_runs/rebuttal_20260325/myy_coconut_gsm8k_cot/eval_results/base-qwen3-06b-coconut-eval/multi_eval_20260502_222612.json`; log: `nohup_logs/base.qwen3_06b.coconut_eval.step_all.debug.log` |
| `base.gpt2.coconut_eval.step_all.single_gpu` | `models/gpt2` | 单卡 `CUDA_VISIBLE_DEVICES=0`，非 `torchrun`/非 DDP，2026-05-03 00:31:18 -> 00:41:05 | 0.68% | 1.44% (`19/1319`) | 0.61% (`8/1319`) | 0.00% (`0/180`) | 1.50% (`15/1000`) | 0.04% (`1/2305`) | 1.20% (`6/500`) | 0.00% (`0/30`) | JSON: `CODI_rebuttal_runs/rebuttal_20260325/myy_coconut_gsm8k_cot/eval_results/base-gpt2-coconut-eval/multi_eval_20260503_004104.json`; log: `nohup_logs/base.gpt2.coconut_eval.step_all.single_gpu.log` |

调度器修复也已验证：`gpux` busy probe 已能匹配 `torchrun.*run.py` / `python.*run.py`，避免 `myy/run.py` 训练期间把容器误判为空闲。`CODI/qwentrain/daemon/tests/test_scheduler_v2.sh` 通过 `13/13` 个场景。

## 2026-05-02 20:55 更新：gpux 容器池

- 当前只保留 1 个 gpux 容器：`hpc2-a800-1`。
- 容器登录信息已更新到本机 `~/.config/gpux/hosts.tsv`，别名 `hpc2-a800-1`，SSH 用户 `a800_4_1`，端口 `6988`。
- 验证：`gpux hpc2-a800-1 'hostname; whoami; nvidia-smi'` 可连通，容器内可见 `4` 张 `NVIDIA A800-SXM4-80GB`。
- Scheduler V2 后端验证：`gpux.sh hosts` 只返回 `hpc2-a800-1`；`gpux.sh refresh` 返回 `hpc2-a800-1 idle matching_procs=0`；`state/resources.tsv` 已清理旧 `hpc2-a800-8` stale resource。

## 2026-04-29 20:32 更新：`qwen3_06b.simcot` ep20 重训排队

- 旧的 `qwen3_06b.simcot` 只训练了 `10` epochs，历史结果位于 `.../outputs/simcot/qwen3_06b__simcot/Qwen3-0.6B-Base/ep_10/...` 与 `results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot/...`。
- 已新增 ep20 重训任务：`qwen3_06b.simcot.ep20`。
- 队列命令：`env EXPT_NAME=qwen3_06b NUM_TRAIN_EPOCHS=20 USE_DECODER=True USE_TRAJECTORY_CONSISTENCY=False RUN_TEST_ON_SAVE=False MASTER_PORT=29270 CUDA_VISIBLE_DEVICES=0,1,2,3 bash /hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI/qwentrain/qwen3_06b.sh`。
- 预期训练输出：`CODI_rebuttal_runs/rebuttal_20260325/outputs/simcot/qwen3_06b__simcot/Qwen3-0.6B-Base/ep_20/lr_0.0003/seed_11`。
- 当前 V2 队列状态：有效任务 2 条，`qwen3_06b.r8.codi_sircl.eval` 排在前面；`qwen3_06b.simcot.ep20` 为 `queued`，等待可用 gpux 容器。

## 2026-04-27 19:40 更新：radius sweep 对照与 GSM8K Top-5

口径：`summary/all_results.csv` 中每个 checkpoint 的 `gsm8k/math500/aime/svamp/gsm-hard/asdiv` 六数据集 accuracy 取平均作为 `best avg`；GSM8K Top-5 只按 `dataset=gsm8k` accuracy 排名。已完成 sweep 的状态表同步到同一口径；截至 2026-04-29 20:32，Qwen r6 两组与 r8 SimCoT+SIRCL 已进入结果表，Qwen r8 CODI+SIRCL 仍在训练中。

### Qwen r6/r8 训练补充当前状态

- 已补齐 Qwen3-0.6B radius 训练矩阵：`r6/r8` × `simcot_sircl/codi_sircl` 四条，全部设置 `NUM_TRAIN_EPOCHS=20`，对应训练总步数 `19980`。
- 已完成并有 full-sweep 结果：`qwen3_06b.r6.simcot_sircl`、`qwen3_06b.r6.codi_sircl`、`qwen3_06b.r8.simcot_sircl`。
- 仍在训练：`qwen3_06b.r8.codi_sircl`，2026-04-29 20:32 进度约 `16615/19980`，16 ckpt，latest `checkpoint-15984`。
- 已排队等待训练跑满后评测：`qwen3_06b.r8.codi_sircl.eval`，同时有 Slurm 备份 job `9713792` 处于 `PD (Priority)`。
- 为避免后续 Qwen 任务反复尝试 HF mirror/proxy，`CODI/qwentrain/qwen3_06b.sh` 已默认启用本地缓存离线模式；已运行的 r6 两条仍正常从本地 tokenized cache 进入训练。

### 原始 8 项 best avg 对照

| tag | rows | ckpts | best avg checkpoint | best avg |
|---|---:|---:|---|---:|
| `qwen3_06b.simcot` | 60 | 10 | `checkpoint-8991` | 33.60% |
| `qwen3_06b.simcot_sircl` | 60 | 10 | `checkpoint-9990` | 30.18% |
| `qwen3_06b.codi` | 60 | 10 | `checkpoint-9990` | 18.76% |
| `qwen3_06b.codi_sircl` | 60 | 10 | `checkpoint-8991` | 30.55% |
| `gpt2.simcot` | 240 | 40 | `checkpoint-36000` | 25.19% |
| `gpt2.simcot_sircl` | 12 | 2 | `checkpoint-40000` | 24.76% |
| `gpt2.codi` | 240 | 40 | `checkpoint-40000` | 25.25% |
| `gpt2.codi_sircl` | 240 | 40 | `checkpoint-39000` | 24.19% |

### 已完成 Radius 追加实验 vs 原始 8 项对应基线

| radius tag | rows | ckpts | best avg checkpoint | best avg | 对应原始基线 | 原始 best avg | delta |
|---|---:|---:|---|---:|---|---:|---:|
| `qwen3_06b.r4.simcot_sircl` | 60 | 10 | `checkpoint-2997` | 13.03% | `qwen3_06b.simcot_sircl` | 30.18% | -17.15 pp |
| `qwen3_06b.r4.codi_sircl` | 60 | 10 | `checkpoint-9990` | 30.06% | `qwen3_06b.codi_sircl` | 30.55% | -0.49 pp |
| `qwen3_06b.r6.simcot_sircl` | 120 | 20 | `checkpoint-18981` | 29.92% | `qwen3_06b.simcot_sircl` | 30.18% | -0.26 pp |
| `qwen3_06b.r6.codi_sircl` | 120 | 20 | `checkpoint-16983` | 19.78% | `qwen3_06b.codi_sircl` | 30.55% | -10.77 pp |
| `qwen3_06b.r8.simcot_sircl` | 120 | 20 | `checkpoint-6993` | 27.85% | `qwen3_06b.simcot_sircl` | 30.18% | -2.33 pp |
| `gpt2.r4.simcot_sircl` | 240 | 40 | `checkpoint-40000` | 25.59% | `gpt2.simcot_sircl` | 24.76% | +0.83 pp |
| `gpt2.r6.simcot_sircl` | 240 | 40 | `checkpoint-38000` | 24.77% | `gpt2.simcot_sircl` | 24.76% | +0.01 pp |
| `gpt2.r8.simcot_sircl` | 240 | 40 | `checkpoint-38000` | 25.80% | `gpt2.simcot_sircl` | 24.76% | +1.04 pp |
| `gpt2.r4.codi_sircl` | 240 | 40 | `checkpoint-33000` | 24.50% | `gpt2.codi_sircl` | 24.19% | +0.31 pp |
| `gpt2.r6.codi_sircl` | 240 | 40 | `checkpoint-35000` | 25.49% | `gpt2.codi_sircl` | 24.19% | +1.30 pp |
| `gpt2.r8.codi_sircl` | 240 | 40 | `checkpoint-38000` | 25.67% | `gpt2.codi_sircl` | 24.19% | +1.48 pp |

### GSM8K Top-5 checkpoints（原始 8 项）

| tag | #1 | #2 | #3 | #4 | #5 |
|---|---|---|---|---|---|
| `qwen3_06b.simcot` | `checkpoint-5994` (57.16%) | `checkpoint-7992` (56.86%) | `checkpoint-8991` (56.25%) | `checkpoint-2997` (39.35%) | `checkpoint-6993` (17.51%) |
| `qwen3_06b.simcot_sircl` | `checkpoint-8991` (55.72%) | `checkpoint-9990` (55.65%) | `checkpoint-7992` (54.81%) | `checkpoint-6993` (53.90%) | `checkpoint-4995` (47.61%) |
| `qwen3_06b.codi` | `checkpoint-7992` (20.24%) | `checkpoint-9990` (18.27%) | `checkpoint-8991` (17.51%) | `checkpoint-1998` (6.60%) | `checkpoint-4995` (4.70%) |
| `qwen3_06b.codi_sircl` | `checkpoint-8991` (53.07%) | `checkpoint-9990` (51.25%) | `checkpoint-999` (9.17%) | `checkpoint-6993` (8.87%) | `checkpoint-3996` (6.82%) |
| `gpt2.simcot` | `checkpoint-40000` (44.81%) | `checkpoint-37000` (44.73%) | `checkpoint-39000` (44.58%) | `checkpoint-36000` (44.28%) | `checkpoint-38000` (44.20%) |
| `gpt2.simcot_sircl` | `checkpoint-39000` (41.47%) | `checkpoint-40000` (41.39%) | - | - | - |
| `gpt2.codi` | `checkpoint-40000` (45.19%) | `checkpoint-35000` (44.88%) | `checkpoint-39000` (44.81%) | `checkpoint-37000` (44.66%) | `checkpoint-38000` (44.66%) |
| `gpt2.codi_sircl` | `checkpoint-36000` (42.00%) | `checkpoint-35000` (41.39%) | `checkpoint-38000` (41.39%) | `checkpoint-39000` (41.32%) | `checkpoint-40000` (41.32%) |

### GSM8K Top-5 checkpoints（radius 追加实验）

| tag | #1 | #2 | #3 | #4 | #5 |
|---|---|---|---|---|---|
| `qwen3_06b.r4.simcot_sircl` | `checkpoint-2997` (33.06%) | `checkpoint-1998` (22.97%) | `checkpoint-9990` (2.35%) | `checkpoint-7992` (2.20%) | `checkpoint-6993` (2.12%) |
| `qwen3_06b.r4.codi_sircl` | `checkpoint-9990` (58.76%) | `checkpoint-7992` (57.85%) | `checkpoint-8991` (57.09%) | `checkpoint-6993` (51.10%) | `checkpoint-3996` (47.31%) |
| `qwen3_06b.r6.simcot_sircl` | `checkpoint-18981` (57.62%) | `checkpoint-19980` (57.16%) | `checkpoint-17982` (56.86%) | `checkpoint-16983` (56.63%) | `checkpoint-15984` (55.65%) |
| `qwen3_06b.r6.codi_sircl` | `checkpoint-6993` (37.15%) | `checkpoint-17982` (24.72%) | `checkpoint-19980` (23.58%) | `checkpoint-18981` (20.70%) | `checkpoint-14985` (17.74%) |
| `qwen3_06b.r8.simcot_sircl` | `checkpoint-5994` (49.96%) | `checkpoint-6993` (49.28%) | `checkpoint-13986` (48.82%) | `checkpoint-10989` (48.75%) | `checkpoint-12987` (42.23%) |
| `gpt2.r4.simcot_sircl` | `checkpoint-40000` (45.41%) | `checkpoint-39000` (45.26%) | `checkpoint-38000` (45.11%) | `checkpoint-35000` (44.96%) | `checkpoint-36000` (44.96%) |
| `gpt2.r6.simcot_sircl` | `checkpoint-35000` (44.20%) | `checkpoint-37000` (44.12%) | `checkpoint-38000` (44.12%) | `checkpoint-31000` (43.97%) | `checkpoint-39000` (43.90%) |
| `gpt2.r8.simcot_sircl` | `checkpoint-38000` (46.17%) | `checkpoint-37000` (45.79%) | `checkpoint-36000` (45.72%) | `checkpoint-39000` (45.72%) | `checkpoint-40000` (45.49%) |
| `gpt2.r4.codi_sircl` | `checkpoint-39000` (41.55%) | `checkpoint-40000` (41.32%) | `checkpoint-33000` (41.09%) | `checkpoint-36000` (41.02%) | `checkpoint-38000` (41.02%) |
| `gpt2.r6.codi_sircl` | `checkpoint-33000` (41.24%) | `checkpoint-34000` (41.17%) | `checkpoint-35000` (41.09%) | `checkpoint-37000` (41.02%) | `checkpoint-31000` (40.94%) |
| `gpt2.r8.codi_sircl` | `checkpoint-36000` (42.76%) | `checkpoint-40000` (42.61%) | `checkpoint-37000` (42.53%) | `checkpoint-38000` (42.53%) | `checkpoint-39000` (42.53%) |

## 当前结论

- **原始 8 个任务状态表已补全**：8/8 个 backbone/method 训练均完成，并且 8/8 个都已有 `debug` 队列全数据集 checkpoint sweep 结果。
- 全部 full sweep 均使用 `CODI/test_multi_dataset.py`，数据集为 `gsm8k/math500/aime/svamp/gsm-hard/asdiv`，`batch_size=32`，`num_runs=1`，`seed=11`，`greedy=True`，`inf_latent_iterations=6`。
- 完整性核验：Qwen3-0.6B 四组各 `10/10` ckpt、`60` rows；GPT-2 `simcot/codi/codi_sircl` 各 `40/40` ckpt、`240` rows；GPT-2 `simcot_sircl` 当前可用 `2/2` ckpt、`12` rows。
- SimCoT/CODI 轨迹一致性统计已经落盘：每个 run 保留 `trajectory_stats.json`（含 per-batch radius/violation 统计），每个 target 另有 `summary/trajectory_stats_summary.csv`。本次已重建漏掉的 GPT-2 SimCoT/SimCoT+SIRCL trajectory summary。
- Slurm 队列最后检查：当前 `squeue -u yhao481` 为空；gpux `queue.tsv` 当前有效任务数为 `0`。此前等待的 `qwen3_06b.r8.codi_sircl.eval` 与 `qwen3_06b.simcot.ep20` 均已由 V2 释放。
- **已完成结果的 radius 追加实验 12/12 已完成 full-sweep**：Qwen3-0.6B r4 两组各 `10/10` ckpt，r6 两组与 r8 两组各 `20/20` ckpt；GPT-2 r4/r6/r8 六组各 `40/40` ckpt。
- **其他已释放训练 / 评测**：`qwen3_06b.simcot.ep20` 已完成 20 ckpt 训练；`qwen3_06b.codi.ep20.gpu01234567` 已完成 20 ckpt 训练，并已完成独立 six-dataset full-sweep eval（20/20 ckpt，120 rows，`failures=0`）。
- Radius 结果保存根目录：`CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_debug/`（Qwen r4 与 GPT-2 r4/r6/r8）和 `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_ep20/`（Qwen r6/r8 ep20）；每个实验的 target-level 汇总在对应 `.../summary/all_results.csv`，逐 checkpoint shard 在 `.../checkpoint-*/summary/all_results.csv`。
- 与原始 8 项对照：GPT-2 radius 追加中 `r8.codi_sircl` best avg 提升最大（`+1.48 pp`），其次是 `r6.codi_sircl`（`+1.30 pp`）、`r8.simcot_sircl`（`+1.04 pp`）、`r4.simcot_sircl`（`+0.83 pp`）；Qwen3 已完成追加中 `r6.simcot_sircl` 基本持平（`-0.26 pp`），`r4.codi_sircl` 基本持平（`-0.49 pp`），`r8.simcot_sircl` 下降 `-2.33 pp`，`r6.codi_sircl` 下降 `-10.77 pp`，`r4.simcot_sircl` 下降 `-17.15 pp`。
- GSM8K 数据集最佳 checkpoint 的前 5 名已经放在上方两张 `GSM8K Top-5 checkpoints` 表里，分别覆盖原始 8 项和 11 条已完成 radius 追加实验；本次 `qwen3_06b.codi.ep20.gpu01234567` 的 full-sweep Top-5 见下方独立 best-checkpoints 小节。
- Daemon 已切到 V2：本地 tmux `codi-scheduler-v2` 存在，旧 `codi-daemon` 不存在；旧入口 `daemon.sh`、`start.sh` 已删除，只保留 `start_v2.sh`/`scheduler.sh`。`queue.tsv` 当前有效任务数为 `0`。

## 8 个任务状态表（原始任务）

| # | tag                        | backbone   | method         | 训练状态                                                      | debug 全数据集评测         | 当前 best avg checkpoint     | 结果 / 轨迹统计                                                                                                   |
| -: | -------------------------- | ---------- | -------------- | ------------------------------------------------------------- | -------------------------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| 1 | `qwen3_06b.simcot`       | Qwen3-0.6B | simcot         | 完成；10 ckpt (`999`..`9990`)                             | 完成：10/10 ckpt，60 rows  | `checkpoint-8991`，33.60%  | `results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot/.../summary/all_results.csv`；trajectory 60 rows       |
| 2 | `qwen3_06b.simcot_sircl` | Qwen3-0.6B | simcot + SIRCL | 完成；10 ckpt                                                 | 完成：10/10 ckpt，60 rows  | `checkpoint-9990`，30.18%  | `results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot_sircl/.../summary/all_results.csv`；trajectory 60 rows |
| 3 | `qwen3_06b.codi`         | Qwen3-0.6B | codi           | 完成；10 ckpt                                                 | 完成：10/10 ckpt，60 rows  | `checkpoint-9990`，18.76%  | `results/checkpoint_sweeps_debug_shards/qwen3_06b_codi/.../summary/all_results.csv`；trajectory 60 rows         |
| 4 | `qwen3_06b.codi_sircl`   | Qwen3-0.6B | codi + SIRCL   | 训练跑满；10 ckpt；周期 GSM8K eval dtype mismatch 不影响 ckpt | 完成：10/10 ckpt，60 rows  | `checkpoint-8991`，30.55%  | `results/checkpoint_sweeps_debug_shards/qwen3_06b_codi_sircl/.../summary/all_results.csv`；trajectory 60 rows   |
| 5 | `gpt2.simcot`            | GPT-2      | simcot         | 完成；40 ckpt                                                 | 完成：40/40 ckpt，240 rows | `checkpoint-36000`，25.19% | `results/checkpoint_sweeps_debug_shards/gpt2_simcot/.../summary/all_results.csv`；trajectory 240 rows           |
| 6 | `gpt2.codi`              | GPT-2      | codi           | 完成；40 ckpt                                                 | 完成：40/40 ckpt，240 rows | `checkpoint-40000`，25.25% | `results/checkpoint_sweeps_debug_shards/gpt2_codi/.../summary/all_results.csv`；trajectory 240 rows             |
| 7 | `gpt2.codi_sircl`        | GPT-2      | codi + SIRCL   | 训练跑满；40 ckpt；周期 GSM8K eval dtype mismatch 不影响 ckpt | 完成：40/40 ckpt，240 rows | `checkpoint-39000`，24.19% | `results/checkpoint_sweeps_debug_shards/gpt2_codi_sircl/.../summary/all_results.csv`；trajectory 240 rows       |
| 8 | `gpt2.simcot_sircl`      | GPT-2      | simcot + SIRCL | 完成；当前可用 2 ckpt (`39000`, `40000`)                  | 完成：2/2 ckpt，12 rows    | `checkpoint-40000`，24.76% | `results/checkpoint_sweeps_debug_shards/gpt2_simcot_sircl/.../summary/all_results.csv`；trajectory 12 rows      |

## 轨迹一致性统计口径

- `CODI/test_multi_dataset.py` 在推理时输出 `[Radius] batch=... max=... mean=... std=... viol_count=... viol_rate=...`，并在每个 run 的 `trajectory_stats.json` 保存 per-batch 明细。
- 每个 `summary/trajectory_stats_summary.csv` 包含：`checkpoint,dataset,run_id,num_batches,total_samples,radius_threshold,radius_max,radius_mean,radius_mean_std,radius_std_mean,violation_count_total,violation_rate_mean,violation_rate_max,trajectory_stats_path`。
- 对较早生成、缺少 top-level summary 的 GPT-2 SimCoT 与 GPT-2 SimCoT+SIRCL，已用 `.omx/reports/rebuild_trajectory_summaries.py` 从逐 run JSON 重建汇总。

## Radius retrain / eval 状态（独立追加实验，非上方原始 8 任务矩阵）

结果 URL 指向对应 target-level `summary/all_results.csv`，用于核对所有 checkpoint × 数据集的原始 accuracy 行。

| tag | 训练状态 | full-sweep 测试结果 | best avg / GSM8K #1 | 结果 URL |
| --- | --- | --- | --- | --- |
| `qwen3_06b.r4.codi_sircl` | 完成：2026-04-26 15:55，`9990/9990`，10 ckpt，`train_loss=1.3717611810227892`，`rc=0`。 | 完成：10 ckpt，60 rows。 | best avg `checkpoint-9990`，30.06%；GSM8K #1 `checkpoint-9990`，58.76%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_debug/qwen3_06b_r4_codi_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv) |
| `qwen3_06b.r4.simcot_sircl` | 完成：2026-04-27 10:30，`9990/9990`，10 ckpt，`train_loss=1.7385332532353825`，`rc=0`。 | 完成：10 ckpt，60 rows。 | best avg `checkpoint-2997`，13.03%；GSM8K #1 `checkpoint-2997`，33.06%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_debug/qwen3_06b_r4_simcot_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv) |
| `qwen3_06b.r6.simcot_sircl` | 完成：2026-04-29 06:15，`19980/19980`，20 ckpt，`train_loss=1.6539626553490594`，wrapper `rc=127` 但训练已跑满并落盘。 | 完成：20 ckpt，120 rows，`failures=0`。 | best avg `checkpoint-18981`，29.92%；GSM8K #1 `checkpoint-18981`，57.62%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_ep20/qwen3_06b_r6_simcot_sircl/Qwen3-0.6B-Base/ep_20/lr_0.0003/seed_11/summary/all_results.csv) |
| `qwen3_06b.r6.codi_sircl` | 完成：2026-04-28 22:44，`19980/19980`，20 ckpt，`train_loss=1.4034165037764204`，wrapper `rc=127` 但训练已跑满并落盘。 | 完成：20 ckpt，120 rows，`failures=0`。 | best avg `checkpoint-16983`，19.78%；GSM8K #1 `checkpoint-6993`，37.15%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_ep20/qwen3_06b_r6_codi_sircl/Qwen3-0.6B-Base/ep_20/lr_0.0003/seed_11/summary/all_results.csv) |
| `qwen3_06b.r8.simcot_sircl` | 完成：2026-04-29 09:22，`19980/19980`，20 ckpt，`train_loss=1.558425025825386`，`rc=0`。 | 完成：20 ckpt，120 rows，`failures=0`。 | best avg `checkpoint-6993`，27.85%；GSM8K #1 `checkpoint-5994`，49.96%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_ep20/qwen3_06b_r8_simcot_sircl/Qwen3-0.6B-Base/ep_20/lr_0.0003/seed_11/summary/all_results.csv) |
| `qwen3_06b.r8.codi_sircl` | 完成：20 ckpt，latest `checkpoint-19980`，V2 状态 `released`。 | 完成：20 ckpt，120 rows。 | best avg `checkpoint-3996`，15.06%；GSM8K #1 `checkpoint-1998`，23.43%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_ep20/qwen3_06b_r8_codi_sircl/Qwen3-0.6B-Base/ep_20/lr_0.0003/seed_11/summary/all_results.csv) |
| `gpt2.r4.simcot_sircl` | 完成：2026-04-26 12:08，`40000/40000`，40 ckpt，`train_loss=0.8059657164037227`，`rc=0`。 | 完成：40 ckpt，240 rows。 | best avg `checkpoint-40000`，25.59%；GSM8K #1 `checkpoint-40000`，45.41%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_debug/gpt2_r4_simcot_sircl/gsm8k_gpt_latent_decoder-2-ddp_r4__simcot_sircl/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv) |
| `gpt2.r4.codi_sircl` | 完成：2026-04-26 20:02，`40000/40000`，40 ckpt，`train_loss=0.7199330086112022`，`rc=0`。 | 完成：40 ckpt，240 rows。 | best avg `checkpoint-33000`，24.50%；GSM8K #1 `checkpoint-39000`，41.55%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_debug/gpt2_r4_codi_sircl/gsm8k_gpt_latent_decoder-2-ddp_r4__codi_sircl/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv) |
| `gpt2.r6.simcot_sircl` | 完成：2026-04-27 05:40，`40000/40000`，40 ckpt，`train_loss=0.86509007447958`，`rc=0`。 | 完成：40 ckpt，240 rows。 | best avg `checkpoint-38000`，24.77%；GSM8K #1 `checkpoint-35000`，44.20%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_debug/gpt2_r6_simcot_sircl/gsm8k_gpt_latent_decoder-2-ddp_r6__simcot_sircl/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv) |
| `gpt2.r6.codi_sircl` | 完成：2026-04-27 11:08，`40000/40000`，40 ckpt，`train_loss=0.6750597001969815`，`rc=0`。 | 完成：40 ckpt，240 rows。 | best avg `checkpoint-35000`，25.49%；GSM8K #1 `checkpoint-33000`，41.24%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_debug/gpt2_r6_codi_sircl/gsm8k_gpt_latent_decoder-2-ddp_r6__codi_sircl/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv) |
| `gpt2.r8.simcot_sircl` | 完成：2026-04-27 14:47，`40000/40000`，40 ckpt，`train_loss=0.8222056612372398`，`rc=0`。 | 完成：40 ckpt，240 rows。 | best avg `checkpoint-38000`，25.80%；GSM8K #1 `checkpoint-38000`，46.17%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_debug/gpt2_r8_simcot_sircl/gsm8k_gpt_latent_decoder-2-ddp_r8__simcot_sircl/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv) |
| `gpt2.r8.codi_sircl` | 完成：2026-04-27 17:59，`40000/40000`，40 ckpt，`train_loss=0.6892396897315979`，`rc=0`。 | 完成：40 ckpt，240 rows。 | best avg `checkpoint-38000`，25.67%；GSM8K #1 `checkpoint-36000`，42.76%。 | [all_results.csv](/hpc2hdd/home/yhao481/jhupload/proj/baseline/CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_radius_debug/gpt2_r8_codi_sircl/gsm8k_gpt_latent_decoder-2-ddp_r8__codi_sircl/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv) |

### 其他追加重训队列

| tag | 状态 | 预期输出 / 结果 |
| --- | --- | --- |
| `qwen3_06b.simcot.ep20` | 已完成并释放：`NUM_TRAIN_EPOCHS=20`，`USE_DECODER=True`，`USE_TRAJECTORY_CONSISTENCY=False`，20 ckpt。 | 训练输出：`CODI_rebuttal_runs/rebuttal_20260325/outputs/simcot/qwen3_06b__simcot/Qwen3-0.6B-Base/ep_20/lr_0.0003/seed_11`；尚未纳入本页 six-dataset full-sweep 结果表。 |

## Daemon / 队列

- 当前启动的是 V2：`tmux` session `codi-scheduler-v2` 存在；V1 session `codi-daemon` 不存在。
- 旧入口已删除：`CODI/qwentrain/daemon/daemon.sh` 和 `CODI/qwentrain/daemon/start.sh` 均不存在；保留入口为 `CODI/qwentrain/daemon/start_v2.sh`。
- `queue.tsv` 当前有效任务数为 `0`。`qwen3_06b.r6.simcot_sircl`、`qwen3_06b.r6.codi_sircl`、`qwen3_06b.r8.simcot_sircl`、`qwen3_06b.r8.codi_sircl` 已完成训练和 full-sweep；`qwen3_06b.simcot.ep20` 与本次 8 卡三任务也均已释放。
- `gpux provider` 报 `unknown subcommand` 是 gpux 工具本身没有这个子命令，不是当前 V2 的 blocker。V2 的 provider 配置来自 `providers.tsv`，远端执行使用的是 gpux 支持的隐式形式：`gpux <alias> '<cmd>'`。
- 已补 V2 一个实际发现的问题：gpux 远端任务结束后，scheduler 会在下一次 refresh 看到 host idle 时释放 active lease，并把对应 task row 从 `running` 标记为 `released`。测试覆盖已更新。

## 已知问题 / 风险

1. 训练 wrapper 的 periodic GSM8K eval 仍会遇到 dtype mismatch：`expected mat1 and mat2 to have the same dtype, but got: c10::BFloat16 != float`。当前可报告结果以后续独立 full-sweep CSV 为准；radius 追加实验目前 12/12 已完整落盘。本次 `qwen3_06b.codi.ep20.gpu01234567` 已补跑独立 six-dataset full-sweep。
2. `hpc2-a800-2` 最新 gpux probe 返回 `offline/probe=empty`；不影响已完成结果，但会减少 V2 可用 gpux 容器容量。后续若要继续用该 host，需要先确认 gpux/ssh 探测恢复。
3. Radius eval 以 V2 gpux lane 为主；当前无 Slurm 备份 job、`queue.tsv` 为空。后续新增同类长 sweep 时同时核验 `scheduler.sh --status`、`queue.tsv` 有效行数和 `squeue`。

## 快速核验命令

```bash
# Slurm 队列
squeue -u yhao481 -o '%.18i %.9P %.24j %.2t %.10M %.10L %R'

# queue.tsv 有效任务数
awk '!/^[[:space:]]*(#|$)/ {n++} END {print n + 0}' CODI/qwentrain/daemon/queue.tsv

# V2 scheduler 状态
bash CODI/qwentrain/daemon/scheduler.sh --status

# V2 scheduler 测试
bash CODI/qwentrain/daemon/tests/test_scheduler_v2.sh

# 重新生成原始 8 项 debug 汇总
python3 .omx/reports/summarize_debug_eval_results.py > .omx/reports/debug_eval_summary.md

# 轨迹统计汇总行数
python3 .omx/reports/rebuild_trajectory_summaries.py

# radius 结果汇总位置
find CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results \(
  -path '*/checkpoint_sweeps_radius_debug/*/summary/all_results.csv' -o
  -path '*/checkpoint_sweeps_radius_ep20/*/summary/all_results.csv'
\) -print
```

## Debug Full-Dataset Checkpoint Sweep Results (2026-04-26)

Evaluation policy: Slurm `debug`, `test_multi_dataset.py`, datasets `gsm8k/math500/aime/svamp/gsm-hard/asdiv`, `num_runs=1`, `seed=11`, `batch_size=32`, `greedy=True`, `inf_latent_iterations=6`. Ranking is mean accuracy across the six datasets. Trajectory/radius batch stats are saved in each run's `trajectory_stats.json` and summarized by `summary/trajectory_stats_summary.csv`; Slurm logs include `[Radius] batch=...` lines.

### Completion matrix

| tag                        | expected ckpts | full-result ckpts | result rows | summary CSV                                                                                                                                                                                                                     | trajectory summary                                                                                                                                                                                                                                      |
| -------------------------- | -------------: | ----------------: | ----------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `qwen3_06b.simcot`       |             10 |                10 |          60 | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`                               | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/trajectory_stats_summary.csv` (60 rows)                                |
| `qwen3_06b.simcot_sircl` |             10 |                10 |          60 | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`                         | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/trajectory_stats_summary.csv` (60 rows)                          |
| `qwen3_06b.codi`         |             10 |                10 |          60 | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_codi/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`                                 | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_codi/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/trajectory_stats_summary.csv` (60 rows)                                  |
| `qwen3_06b.codi_sircl`   |             10 |                10 |          60 | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_codi_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`                           | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_codi_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/trajectory_stats_summary.csv` (60 rows)                            |
| `gpt2.simcot`            |             40 |                40 |         240 | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_simcot/gsm8k_gpt_latent_decoder-2-ddp__simcot/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv`         | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_simcot/gsm8k_gpt_latent_decoder-2-ddp__simcot/gpt2/ep_40/lr_0.003/seed_11/summary/trajectory_stats_summary.csv` (240 rows)         |
| `gpt2.codi`              |             40 |                40 |         240 | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_codi/gsm8k_gpt_latent_decoder-2-ddp__codi/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv`             | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_codi/gsm8k_gpt_latent_decoder-2-ddp__codi/gpt2/ep_40/lr_0.003/seed_11/summary/trajectory_stats_summary.csv` (240 rows)             |
| `gpt2.codi_sircl`        |             40 |                40 |         240 | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_codi_sircl/gsm8k_gpt_latent_decoder-2-ddp__codi_sircl/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv` | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_codi_sircl/gsm8k_gpt_latent_decoder-2-ddp__codi_sircl/gpt2/ep_40/lr_0.003/seed_11/summary/trajectory_stats_summary.csv` (240 rows) |
| `gpt2.simcot_sircl`      |              2 |                 2 |          12 | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_simcot_sircl/gsm8k_gpt_latent_decoder-2-ddp/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv`           | `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_simcot_sircl/gsm8k_gpt_latent_decoder-2-ddp/gpt2/ep_40/lr_0.003/seed_11/summary/trajectory_stats_summary.csv` (12 rows)            |

### qwen3_06b.simcot best checkpoints

Source: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`
Trajectory summary: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/trajectory_stats_summary.csv`

| Rank | Checkpoint          |    Avg |  GSM8K | MATH500 |  AIME |  SVAMP | GSM-Hard |  ASDiv |
| ---: | ------------------- | -----: | -----: | ------: | ----: | -----: | -------: | -----: |
|    1 | `checkpoint-8991` | 33.60% | 56.25% |   4.00% | 0.00% | 61.00% |   16.76% | 63.60% |
|    2 | `checkpoint-7992` | 31.67% | 56.86% |   3.80% | 0.00% | 52.50% |   17.51% | 59.35% |
|    3 | `checkpoint-5994` | 30.54% | 57.16% |   4.40% | 3.33% | 46.50% |   16.91% | 54.92% |
|    4 | `checkpoint-2997` | 23.83% | 39.35% |   1.80% | 0.00% | 42.50% |    9.25% | 50.11% |
|    5 | `checkpoint-9990` | 21.74% | 15.09% |   4.20% | 0.00% | 51.00% |    3.94% | 56.18% |

Per-dataset best checkpoints:

| Dataset  | Best checkpoint     | Accuracy |
| -------- | ------------------- | -------: |
| gsm8k    | `checkpoint-5994` |   57.16% |
| math500  | `checkpoint-5994` |    4.40% |
| aime     | `checkpoint-5994` |    3.33% |
| svamp    | `checkpoint-8991` |   61.00% |
| gsm-hard | `checkpoint-7992` |   17.51% |
| asdiv    | `checkpoint-8991` |   63.60% |

### qwen3_06b.simcot_sircl best checkpoints

Source: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`
Trajectory summary: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_simcot_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/trajectory_stats_summary.csv`

| Rank | Checkpoint          |    Avg |  GSM8K | MATH500 |  AIME |  SVAMP | GSM-Hard |  ASDiv |
| ---: | ------------------- | -----: | -----: | ------: | ----: | -----: | -------: | -----: |
|    1 | `checkpoint-9990` | 30.18% | 55.65% |   3.00% | 0.00% | 49.50% |   16.45% | 56.49% |
|    2 | `checkpoint-7992` | 29.86% | 54.81% |   3.40% | 0.00% | 48.00% |   16.22% | 56.75% |
|    3 | `checkpoint-8991` | 29.63% | 55.72% |   2.00% | 0.00% | 47.00% |   16.00% | 57.05% |
|    4 | `checkpoint-6993` | 29.52% | 53.90% |   4.20% | 0.00% | 49.00% |   14.86% | 55.18% |
|    5 | `checkpoint-4995` | 26.88% | 47.61% |   2.20% | 0.00% | 43.50% |   13.50% | 54.45% |

Per-dataset best checkpoints:

| Dataset  | Best checkpoint     | Accuracy |
| -------- | ------------------- | -------: |
| gsm8k    | `checkpoint-8991` |   55.72% |
| math500  | `checkpoint-6993` |    4.20% |
| aime     | `checkpoint-5994` |    3.33% |
| svamp    | `checkpoint-9990` |   49.50% |
| gsm-hard | `checkpoint-9990` |   16.45% |
| asdiv    | `checkpoint-8991` |   57.05% |

### qwen3_06b.codi best checkpoints

Source: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_codi/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`
Trajectory summary: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_codi/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/trajectory_stats_summary.csv`

| Rank | Checkpoint          |    Avg |  GSM8K | MATH500 |  AIME |  SVAMP | GSM-Hard |  ASDiv |
| ---: | ------------------- | -----: | -----: | ------: | ----: | -----: | -------: | -----: |
|    1 | `checkpoint-9990` | 18.76% | 18.27% |   1.00% | 0.00% | 43.00% |    4.62% | 45.68% |
|    2 | `checkpoint-7992` | 17.66% | 20.24% |   1.60% | 0.00% | 40.00% |    6.44% | 37.70% |
|    3 | `checkpoint-1998` | 15.53% |  6.60% |   0.00% | 0.00% | 36.00% |    2.27% | 48.33% |
|    4 | `checkpoint-8991` | 12.12% | 17.51% |   1.60% | 0.00% | 22.00% |    4.25% | 27.38% |
|    5 | `checkpoint-999`  |  6.44% |  3.26% |   0.60% | 0.00% | 20.50% |    0.68% | 13.58% |

Per-dataset best checkpoints:

| Dataset  | Best checkpoint     | Accuracy |
| -------- | ------------------- | -------: |
| gsm8k    | `checkpoint-7992` |   20.24% |
| math500  | `checkpoint-8991` |    1.60% |
| aime     | `checkpoint-9990` |    0.00% |
| svamp    | `checkpoint-9990` |   43.00% |
| gsm-hard | `checkpoint-7992` |    6.44% |
| asdiv    | `checkpoint-1998` |   48.33% |

### qwen3_06b.codi.ep20.gpu01234567 best checkpoints

Source: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_8gpu_ep20/qwen3_06b_codi_ep20_gpu01234567/Qwen3-0.6B-Base/ep_20/lr_0.0003/seed_11/summary/all_results.csv`
Trajectory summary: 未生成（本次 `test_multi_dataset.py` 结果目录无 `trajectory_stats_summary.csv`；以 `all_results.csv` accuracy 为准）。

| Rank | Checkpoint           |    Avg |  GSM8K | MATH500 |  AIME |  SVAMP | GSM-Hard |  ASDiv |
| ---: | -------------------- | -----: | -----: | ------: | ----: | -----: | -------: | -----: |
|    1 | `checkpoint-2000`  | 24.77% | 48.22% |   0.80% | 0.00% | 41.50% |   13.34% | 44.73% |
|    2 | `checkpoint-1500`  | 17.80% |  9.78% |   0.00% | 0.00% | 45.00% |    2.12% | 49.89% |
|    3 | `checkpoint-8500`  | 13.89% | 13.80% |   1.20% | 0.00% | 31.00% |    4.09% | 33.28% |
|    4 | `checkpoint-5000`  | 10.46% | 17.21% |   1.00% | 0.00% | 23.50% |    4.70% | 16.36% |
|    5 | `checkpoint-5500`  |  9.84% | 12.59% |   1.80% | 0.00% | 21.50% |    3.34% | 19.83% |

Per-dataset best checkpoints:

| Dataset  | Best checkpoint      | Accuracy |
| -------- | -------------------- | -------: |
| gsm8k    | `checkpoint-2000`  |   48.22% |
| math500  | `checkpoint-2500`  |    2.60% |
| aime     | `checkpoint-10000` |    0.00% |
| svamp    | `checkpoint-1500`  |   45.00% |
| gsm-hard | `checkpoint-2000`  |   13.34% |
| asdiv    | `checkpoint-1500`  |   49.89% |

### qwen3_06b.codi_sircl best checkpoints

Source: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_codi_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/all_results.csv`
Trajectory summary: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/qwen3_06b_codi_sircl/Qwen3-0.6B-Base/ep_10/lr_0.0003/seed_11/summary/trajectory_stats_summary.csv`

| Rank | Checkpoint          |    Avg |  GSM8K | MATH500 |  AIME |  SVAMP | GSM-Hard |  ASDiv |
| ---: | ------------------- | -----: | -----: | ------: | ----: | -----: | -------: | -----: |
|    1 | `checkpoint-8991` | 30.55% | 53.07% |   4.80% | 0.00% | 52.00% |   15.39% | 58.05% |
|    2 | `checkpoint-9990` | 30.12% | 51.25% |   4.60% | 0.00% | 53.00% |   14.71% | 57.14% |
|    3 | `checkpoint-999`  | 16.47% |  9.17% |   0.00% | 0.00% | 39.00% |    1.82% | 48.81% |
|    4 | `checkpoint-6993` | 10.36% |  8.87% |   1.40% | 0.00% | 25.00% |    1.82% | 25.08% |
|    5 | `checkpoint-3996` |  6.52% |  6.82% |   1.40% | 0.00% | 14.50% |    1.74% | 14.66% |

Per-dataset best checkpoints:

| Dataset  | Best checkpoint     | Accuracy |
| -------- | ------------------- | -------: |
| gsm8k    | `checkpoint-8991` |   53.07% |
| math500  | `checkpoint-8991` |    4.80% |
| aime     | `checkpoint-9990` |    0.00% |
| svamp    | `checkpoint-9990` |   53.00% |
| gsm-hard | `checkpoint-8991` |   15.39% |
| asdiv    | `checkpoint-8991` |   58.05% |

### gpt2.simcot best checkpoints

Source: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_simcot/gsm8k_gpt_latent_decoder-2-ddp__simcot/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv`
Trajectory summary: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_simcot/gsm8k_gpt_latent_decoder-2-ddp__simcot/gpt2/ep_40/lr_0.003/seed_11/summary/trajectory_stats_summary.csv`

| Rank | Checkpoint           |    Avg |  GSM8K | MATH500 |  AIME |  SVAMP | GSM-Hard |  ASDiv |
| ---: | -------------------- | -----: | -----: | ------: | ----: | -----: | -------: | -----: |
|    1 | `checkpoint-36000` | 25.19% | 44.28% |   1.80% | 0.00% | 43.50% |    9.93% | 51.63% |
|    2 | `checkpoint-35000` | 25.14% | 43.82% |   2.40% | 0.00% | 43.50% |    9.48% | 51.63% |
|    3 | `checkpoint-39000` | 25.13% | 44.58% |   2.00% | 0.00% | 43.00% |    9.63% | 51.58% |
|    4 | `checkpoint-40000` | 25.06% | 44.81% |   1.80% | 0.00% | 42.50% |    9.63% | 51.63% |
|    5 | `checkpoint-38000` | 25.04% | 44.20% |   2.00% | 0.00% | 43.00% |    9.48% | 51.58% |

Per-dataset best checkpoints:

| Dataset  | Best checkpoint      | Accuracy |
| -------- | -------------------- | -------: |
| gsm8k    | `checkpoint-40000` |   44.81% |
| math500  | `checkpoint-24000` |    4.20% |
| aime     | `checkpoint-10000` |    3.33% |
| svamp    | `checkpoint-36000` |   43.50% |
| gsm-hard | `checkpoint-36000` |    9.93% |
| asdiv    | `checkpoint-37000` |   52.19% |

### gpt2.codi best checkpoints

Source: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_codi/gsm8k_gpt_latent_decoder-2-ddp__codi/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv`
Trajectory summary: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_codi/gsm8k_gpt_latent_decoder-2-ddp__codi/gpt2/ep_40/lr_0.003/seed_11/summary/trajectory_stats_summary.csv`

| Rank | Checkpoint           |    Avg |  GSM8K | MATH500 |  AIME |  SVAMP | GSM-Hard |  ASDiv |
| ---: | -------------------- | -----: | -----: | ------: | ----: | -----: | -------: | -----: |
|    1 | `checkpoint-40000` | 25.25% | 45.19% |   1.80% | 0.00% | 43.00% |   10.39% | 51.11% |
|    2 | `checkpoint-39000` | 25.23% | 44.81% |   1.80% | 0.00% | 43.50% |   10.16% | 51.11% |
|    3 | `checkpoint-34000` | 25.20% | 43.67% |   2.40% | 0.00% | 44.50% |    9.93% | 50.72% |
|    4 | `checkpoint-38000` | 25.14% | 44.66% |   2.20% | 0.00% | 42.50% |   10.16% | 51.32% |
|    5 | `checkpoint-32000` | 25.13% | 44.12% |   2.20% | 0.00% | 43.50% |   10.39% | 50.59% |

Per-dataset best checkpoints:

| Dataset  | Best checkpoint      | Accuracy |
| -------- | -------------------- | -------: |
| gsm8k    | `checkpoint-40000` |   45.19% |
| math500  | `checkpoint-19000` |    3.60% |
| aime     | `checkpoint-20000` |    3.33% |
| svamp    | `checkpoint-34000` |   44.50% |
| gsm-hard | `checkpoint-40000` |   10.39% |
| asdiv    | `checkpoint-38000` |   51.32% |

### gpt2.codi_sircl best checkpoints

Source: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_codi_sircl/gsm8k_gpt_latent_decoder-2-ddp__codi_sircl/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv`
Trajectory summary: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_codi_sircl/gsm8k_gpt_latent_decoder-2-ddp__codi_sircl/gpt2/ep_40/lr_0.003/seed_11/summary/trajectory_stats_summary.csv`

| Rank | Checkpoint           |    Avg |  GSM8K | MATH500 |  AIME |  SVAMP | GSM-Hard |  ASDiv |
| ---: | -------------------- | -----: | -----: | ------: | ----: | -----: | -------: | -----: |
|    1 | `checkpoint-39000` | 24.19% | 41.32% |   2.20% | 0.00% | 41.50% |    9.17% | 50.98% |
|    2 | `checkpoint-40000` | 24.18% | 41.32% |   2.20% | 0.00% | 41.50% |    9.25% | 50.80% |
|    3 | `checkpoint-38000` | 24.16% | 41.39% |   2.20% | 0.00% | 41.00% |    9.55% | 50.80% |
|    4 | `checkpoint-37000` | 24.06% | 41.24% |   2.80% | 0.00% | 40.00% |    9.40% | 50.89% |
|    5 | `checkpoint-35000` | 23.99% | 41.39% |   2.00% | 0.00% | 40.00% |    9.33% | 51.19% |

Per-dataset best checkpoints:

| Dataset  | Best checkpoint      | Accuracy |
| -------- | -------------------- | -------: |
| gsm8k    | `checkpoint-36000` |   42.00% |
| math500  | `checkpoint-2000`  |    4.00% |
| aime     | `checkpoint-24000` |    3.33% |
| svamp    | `checkpoint-40000` |   41.50% |
| gsm-hard | `checkpoint-38000` |    9.55% |
| asdiv    | `checkpoint-36000` |   51.24% |

### gpt2.simcot_sircl best checkpoints

Source: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_simcot_sircl/gsm8k_gpt_latent_decoder-2-ddp/gpt2/ep_40/lr_0.003/seed_11/summary/all_results.csv`
Trajectory summary: `CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1/results/checkpoint_sweeps_debug_shards/gpt2_simcot_sircl/gsm8k_gpt_latent_decoder-2-ddp/gpt2/ep_40/lr_0.003/seed_11/summary/trajectory_stats_summary.csv`

| Rank | Checkpoint           |    Avg |  GSM8K | MATH500 |  AIME |  SVAMP | GSM-Hard |  ASDiv |
| ---: | -------------------- | -----: | -----: | ------: | ----: | -----: | -------: | -----: |
|    1 | `checkpoint-40000` | 24.76% | 41.39% |   1.20% | 3.33% | 42.00% |    9.63% | 51.02% |
|    2 | `checkpoint-39000` | 24.73% | 41.47% |   1.40% | 3.33% | 41.50% |    9.55% | 51.11% |

Per-dataset best checkpoints:

| Dataset  | Best checkpoint      | Accuracy |
| -------- | -------------------- | -------: |
| gsm8k    | `checkpoint-39000` |   41.47% |
| math500  | `checkpoint-39000` |    1.40% |
| aime     | `checkpoint-40000` |    3.33% |
| svamp    | `checkpoint-40000` |   42.00% |
| gsm-hard | `checkpoint-40000` |    9.63% |
| asdiv    | `checkpoint-39000` |   51.11% |
