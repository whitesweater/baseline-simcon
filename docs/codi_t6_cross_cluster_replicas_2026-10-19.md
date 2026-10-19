# 六组 6-token 实验：HPC3、HPC2 队列与容器副本

**17:30 后更新：本文以下作业表和 ETA 是旧配置记录。原数学慢作业已由关闭梯度检查点的新配置替代，最新作业、实测吞吐和用户明确的“没有 OOM 不因余量少降 batch”要求，见 [GPU 优化记录](codi_t6_gpu_optimization_2026-10-19.md)。原1B长任务继续运行，HPC2已取消队列未重启。**

用户于 2026-10-19 授权同时使用 HPC2 队列与三个已有容器，允许重复训练。保留现有 HPC3 健康作业及 HPC2 原长任务；不扩多 seed、不增加参数搜索。

**15:28 用户更新：确认容器持续训练后，HPC2 队列副本无需继续。数组 13208204 的六个子任务已全部取消，均未进入训练；队列监控已停止并留存取消记录。容器、HPC3 和原长任务继续运行。**

## 配对实验和队列作业

| 条件 | 模型 | 数据集 | 方法 | Epoch | HPC3 当前作业 | HPC2 队列子任务（已取消） |
| --- | --- | --- | --- | ---: | --- | --- |
| C01 | Qwen3-0.6B-Base | CommonsenseQA | CODI | 15 | 737455 | 13208204_0 |
| C02 | Qwen3-0.6B-Base | CommonsenseQA | CODI+SIRCL | 15 | 736974 | 13208204_1 |
| C03 | Llama-3.2-3B-Instruct | CommonsenseQA | CODI | 15 | 737456 | 13208204_2 |
| C04 | Llama-3.2-3B-Instruct | CommonsenseQA | CODI+SIRCL | 15 | 736976 | 13208204_3 |
| M01 | Llama-3.2-3B-Instruct | GSM8K-Aug | CODI | 8 | 737457 | 13208204_4 |
| M02 | Llama-3.2-3B-Instruct | GSM8K-Aug | CODI+SIRCL | 8 | 736978 | 13208204_5 |

所有副本均为 seed 11、训练和推理 6-token、每任务 4 GPU、global batch 128。SIRCL lambda 0.1、R=2；其他协议见 `docs/codi_t6_hpc3_training_2026-10-19.md`。

HPC2 队列分区、QoS 均为 `i64m1tga800u`，account `root`，每项 4×A800、32 CPU、200G；数组最多并发 4 项。CommonsenseQA 子任务的资源时限已缩短为 8 小时，便于 backfill；数学任务保留 72 小时。它们是资源时限，不是运行时间估计。初始状态为 `PENDING (Resources)`。

## 容器调度

| 容器 | 使用 GPU | 首个任务 | 偏好 |
| --- | --- | --- | --- |
| a800_4_4 | 0,1,2,3 | C01 | 先处理 Qwen CommonsenseQA，再接数学任务 |
| a800_4_1 | 0,1,2,3 | C03 | 先处理 LLaMA CommonsenseQA，再接数学任务 |
| a800_8 | 0,1,2,3 | M01 | 先处理数学任务 |

这三个容器共使用新空闲的 12 张卡；a800_8 的 GPU 4–7 保留给原来已运行的长任务。

15:13 已核验三个新任务都通过四步四卡 smoke 并进入正式训练：C01 为 290/870 步，C03 为 84/870 步，M01 为 28/23992 步。15:12 的硬件快照显示三个容器共 16 张卡都有训练进程，包含保留的原长任务。

容器副本共享六项任务池。每个 worker 在领取任务前检查所选四张卡的显存和计算进程，使用共享文件锁防止重复领取同一个副本。当前任务结束后，自动领取剩余任务；每项均使用四卡。不同集群、队列和容器副本保存在不同运行目录，checkpoint、日志和统计不混写。

## 目录与监控

相对仓库根的三个运行目录均位于 `CODI_rebuttal_runs/rebuttal_20260325/`：

- HPC3：`codi_qwen06b_llama3b_t6_hpc3_20261019_v1`。
- HPC2 队列：`codi_qwen06b_llama3b_t6_hpc2_queue_20261019_v1`。
- HPC2 容器：`codi_qwen06b_llama3b_t6_hpc2_containers_20261019_v1`。

各目录下的 `plan.json`、`monitor/STATUS.md`、`monitor/progress.json`、`monitor/handle.json` 保存协议和状态。队列目录另有 `submission.json` 与 `monitor/cancellation.json`；容器目录另有 `workers/`、`claims/`、`container_logs/`。HPC3 和容器保留每 1800 秒更新的真实后台监控，HPC2 队列目录保留取消后的最终快照。

## 15:30 的完成时间估算

以下按六个实验条件各获得一份完整训练/评测结果估算，取已经运行的最快副本，不要求所有重复副本都结束。

| 任务 | 预计还需时间（含保存、评测余量） | 预计完成时段（北京时间） |
| --- | --- | --- |
| CommonsenseQA 四组全部齐全 | 约 1–1.5 小时 | 10 月 19 日 16:30–17:00 |
| LLaMA-3B 数学 CODI | 约 26–30 小时 | 10 月 20 日 17:30–21:30 |
| LLaMA-3B 数学 CODI+SIRCL | 约 50–56 小时 | 10 月 21 日 17:30–23:30 |

依据为实测日志：HPC3 数学 CODI 在 229/23992 步时累计训练 15:14，数学 CODI+SIRCL 在 727/23992 步时累计训练 1:33:45，平均分别约 4.0 秒/步和 7.7 秒/步。ETA 不含异常结果后续诊断、修复或额外重训。逐条计算依据在 HPC3 运行目录的本地镜像 `monitor/eta_20261019_1530.json`。

## 已核验结果与修复

HPC3 C02 已完成。15-epoch Qwen CommonsenseQA CODI+SIRCL 的最佳 checkpoint-406 为 **751/1221 = 61.51%**；最终 checkpoint-870 为 **668/1221 = 54.71%**。两项均已重新计数原始预测，最佳与最终分开保存。

HPC3 C04 也已完成，但结果异常低：最佳 checkpoint-464 为 **4/1221 = 0.33%**，最终 checkpoint-870 为 **0/1221 = 0%**。两项均核对了原始预测。最佳 checkpoint 有 1211 条预测为无法解析的 `inf`，抽查的原始输出为空字符串；训练 loss 日志保持有限值。这是待诊断的生成/预测退化，尚未确定训练或推理环节的原因，不能作为正向有效性证据。

原纯 CODI 作业 736973、736975、736977 的 DDP 启动问题已修复并补投。仅开启未使用参数检测，失败产物完整归档；未改变训练超参数或打断健康的 SIRCL 作业。所有新副本使用该修复，并继续先通过四步 GPU smoke 再开始正式训练。
