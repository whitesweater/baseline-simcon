# CODI 6-token 四卡训练的显存与吞吐优化

用户要求先优化每张卡的显存使用和 GPU 利用率，再讨论增加卡数。每任务保持 4 GPU；seed 11、6-token、global batch 128、完整数据、训练轮数和 SIRCL lambda=0.1 / R=2 保持原计划。

## 已完成的 H100 实测

HPC3 独立作业 **737734**，4×H100 80GB，2026-10-19 16:36–16:47 北京时间完成。每个配置用同一个 M02 数据/模型/代码快照训练 16 个优化步；所有配置完成且日志数值有限。启动、加载和保存不计入 Trainer 的训练时间。

| 配置 | 单卡 batch | 累积步数 | 秒/优化步 | 显存峰值 MiB | 训练期平均 GPU 利用率 | 外推 23992 步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原配置：梯度检查点开启 | 8 | 4 | 8.275 | 17045 | 34.1% | 55.15 小时 |
| 梯度检查点关闭 | 8 | 4 | 4.085 | 28901 | 48.6% | 27.23 小时 |
| 梯度检查点关闭 | 16 | 2 | 2.179 | 44423 | 61.1% | 14.52 小时 |
| 梯度检查点关闭 | 32 | 1 | 1.529 | 76163 | 68.4% | 10.19 小时 |

**用户随后明确纠正：没有 OOM 就继续使用，不因显存余量少而降 batch。以此要求为准，取消 10% 显存余量门槛，数学任务进入 batch 32 / accumulation 1 / GC=False 的完整训练。** 原先基于余量选择 batch 16 的建议已被替代；Qwen 曾因峰值较高被暂时调小，也已在启动前恢复为 batch 32。

32 配置在短测中未发生 OOM，速度约为原配置的 5.4 倍。正式训练继续验证长样本。只有训练阶段日志确认 CUDA OOM，才保留失败产物后自动重试 batch16 / accumulation2；其他错误直接报告，不降 batch 掩盖故障。有限 loss、实际吞吐和完整训练是否成功是选择依据，显存比例本身不触发回退。

原始证据位于 HPC3 `CODI_rebuttal_runs/rebuttal_20260325/codi_t6_h100_speed_probe_20261019_v1/` 的 `results.json`、`recommendation.json` 和各 trial 的配置、训练日志、逐秒 GPU 样本。

## KV cache 与实验口径

原训练日志包含 `use_cache=True is incompatible with gradient checkpointing` 警告。CODI 的问题编码和后续 latent 推理会传递 `past_key_values`；当前安装的 Transformers 4.57.5 在启用梯度检查点时会关闭 cache，并在检查点层清除传入的 `past_key_values`。这是需要纠正的训练兼容性问题，不仅是显存设置。

关闭梯度检查点的结果单独保存，不能当作旧配置的无差异续训。增大 microbatch 也会改变蒸馏损失中 `ref_selected.std()` 的统计范围，因此不宣称数学上逐步等价。CODI 与 CODI+SIRCL 在新配置下重新配对，从相同原始模型初始化，保留旧权重/日志，不混合新旧口径。CommonsenseQA 的异常低分是否由 cache 引起，尚未得到完整验证。

## 正式运行

新 HPC3 目录：`CODI_rebuttal_runs/rebuttal_20260325/codi_t6_optimized_hpc3_20261019_v1/`。代码快照与旧轮次相同，模型和已有 tokenized cache 复用；配置显式记录 GC=False。

| 任务 | 作业 | GPU | Epoch | 配置 |
| --- | --- | ---: | ---: | --- |
| M01 LLaMA-3B 数学 CODI | 737955 | 4 | 8 | 请求 batch32 / accumulation1 / GC=False |
| M02 LLaMA-3B 数学 CODI+SIRCL | 737956 | 4 | 8 | 请求 batch32 / accumulation1 / GC=False |
| C01 Qwen CommonsenseQA CODI | 737925 | 4 | 15 | batch32 / accumulation1 / GC=False |
| C02 Qwen CommonsenseQA CODI+SIRCL | 737926 | 4 | 15 | batch32 / accumulation1 / GC=False |
| C03 LLaMA CommonsenseQA CODI | 737915 | 4 | 15 | batch16 / accumulation2 / GC=False |
| C04 LLaMA CommonsenseQA CODI+SIRCL | 737916 | 4 | 15 | batch16 / accumulation2 / GC=False |

数学 batch32 两项位于独立目录 `codi_t6_batch32_hpc3_20261019_v1`，此前 batch16 数学作业 737892/737893 的产物保留于 `codi_t6_optimized_hpc3_20261019_v1`。后者持续训练测得约 1.94–1.96 秒/步、显存峰值约53 GiB、平均利用率约61–64%，训练部分约13小时。旧 GC=True 数学作业 737457/736978 已被替代，全部原产物保留。

CommonsenseQA 四项仍位于 `codi_t6_optimized_hpc3_20261019_v1`。Qwen batch32 的首次训练 737913 无 OOM，因余量门槛被过早停止，已保留到 `profile_trials/C01_batch32_job737913`；用户纠正后不再采用此规则。

HPC2 容器的数学32配置位于 `codi_t6_batch32_hpc2_containers_20261019_v1`：a800_4_4 运行 M02，a800_8 的 GPU0–3 运行 M01。CommonsenseQA 配对任务由 a800_4_1 在 `codi_t6_optimized_hpc2_containers_20261019_v1` 依次执行。原有1B长任务仍占用 a800_8 的 GPU4–7，未被中断。取消的 HPC2 Slurm 数组13208204未重新提交。

每项先经过四步 smoke，再开始完整训练。若 batch32 实际 OOM，失败目录移入同一 stage 的 `profile_trials/<ID>_oom_<timestamp>`，plan 与 `resolved_config.json` 记录真实回退值；报告对照时必须核对实际 microbatch，不能把不同配置拼成严格配对结果。提交不等于开始训练，最新状态以 `runs/*/status.json` 和 Slurm 为准。

## 后续主动检查

新 launcher 在正式训练期间每 5 秒采样本任务的 4 张 GPU，记录 `gpu_samples.jsonl`，并更新 `resource_usage.json`，包括显存、利用率、功耗、持续步速和剩余训练时间。

加载和初始 10 步不参与持续利用率判断。观察窗口超过 120 秒后，平均 GPU 利用率低于 50% 或平均显存低于 50% 会写入 `action_required`，供主动诊断和短基准比较。低显存本身不代表性能差，最终按稳定吞吐选择配置。**低余量不降 batch；实际训练 CUDA OOM 才执行已配置的一次回退。** 性能调整前后保持用户指定的卡数和训练预算，涉及训练语义变化时保留独立配置与配对结果。

HPC3 与容器均有独立后台监控进程，每300秒更新状态，运行句柄见各目录 `monitor/handle.json`。自动OOM回退的5项边界测试已通过，包括真实OOM、smoke OOM、非OOM错误、评测阶段OOM和低余量但正常完成。

## 17:38 的持续训练核验

- HPC2 数学两项均通过 batch32 的四步四卡 smoke，进入完整23992步训练。SIRCL 在56步时持续步速约2.28秒/步，平均GPU利用率79.3%，显存峰值80827 MiB（约78.9 GiB），无OOM，保持32继续运行。此时的训练部分外推约15.2小时，不含评测；初始窗口较短，后续以持续窗口更新。
- HPC3 Qwen CommonsenseQA 的 CODI / SIRCL 分别295 / 304步，持续约1.22 / 1.18秒/步，显存峰值77309 / 77267 MiB，无OOM，继续使用batch32。
- HPC3 数学32配置737955/737956仍为PENDING（QOSMaxGRESPerUser），等已运行的四卡CommonsenseQA任务释放配额；排队时长不计作实测训练时间。
- 上述均为进行中的性能证据，完整训练及评测尚未结束，不作为最终准确率结果。具体采样在容器stage的 `monitor/performance_snapshot_20261019_1738.json` 和各任务 `resource_usage.json` 中。
