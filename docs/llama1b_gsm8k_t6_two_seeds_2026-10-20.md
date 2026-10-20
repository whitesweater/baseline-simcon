# LLaMA-1B GSM8K：6-token 双 seed 复验

用户于 2026-10-20 恢复多 seed 工作，并明确只需要两个 seed；采用其给出的 **456156、7861**。
范围为 LLaMA-3.2-1B-Instruct、GSM8K-Aug、6 个 latent token，四种方法各两个新 seed，共 **8 次训练**。
既有训练保留，本轮输出另建目录。

| 数组任务 | 方法 | Seed | Decoder | SIRCL λ / R |
| ---: | --- | ---: | --- | --- |
| 0 | CODI | 456156 | False | 关闭 |
| 1 | CODI+SIRCL | 456156 | False | 0.1 / 2 |
| 2 | SIM-CoT | 456156 | True | 关闭 |
| 3 | SIM-CoT+SIRCL | 456156 | True | 0.1 / 2 |
| 4 | CODI | 7861 | False | 关闭 |
| 5 | CODI+SIRCL | 7861 | False | 0.1 / 2 |
| 6 | SIM-CoT | 7861 | True | 关闭 |
| 7 | SIM-CoT+SIRCL | 7861 | True | 0.1 / 2 |

各方法统一 **12 epoch**，global batch 128 = 4 GPU × 每卡 batch 32 × accumulation 1；
学习率 8e-4，cosine，warmup 0.03，LoRA r=128 / alpha=32，BF16，distillation factor=20，
max_token_num=200，projector dimension=2048，梯度裁剪 2.0，weight decay=0.1。
固定 `gradient_checkpointing=False`，保留训练时 latent KV cache；使用经过验证的
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
SIM-CoT 启用 DDP unused-parameter detection；CODI 沿用 False。
训练和评测命令都显式使用各自的新 seed，避免复用启动器内的旧 seed 11 默认值。

这是一轮训练预算对齐的新比较。历史 CODI 的 10/12 epoch 和 SIM-CoT 的 10/14 epoch
结果分别保留，不与本轮新 seed 合并统计。

## 执行与评测

- 集群：HPC3，`acd_u`，account=`yhao481`，qos=`formal-user`。
- 每项：4 GPU、32 CPU、200G、48 小时上限；数组 `0-7%4`，最多同时占用 16 GPU。
- `debug` 分区当前 drained；每项在正式分配内先做 4-step smoke，成功才从头执行完整训练。
- 只读复用已有离线模型和 tokenized cache；训练及评测源码和启动器均保留独立 SHA256 快照。
- 每个 epoch 保存权重并评测 GSM8K / SVAMP / GSM-Hard / ASDiv；训练和推理长度均为 6。
- 主结果固定 epoch 12；最高 GSM8K checkpoint 单列作诊断，同一行四个数据集使用同一个 checkpoint。
- 两个 seed 都完成后报告逐 seed、均值及样本标准差；单独报告同 seed 的 SIRCL 配对差值。
- 不自动增加 seed，不自动按 seed 改 batch；若发生 OOM，保留错误及产物后统一处理。
- GPU 采样及持续低利用率提示沿用现有监控；任务状态每 30 分钟检查一次，间隔执行 `sleep 1800`。

HPC3 项目根：`/data/user/yhao481/proj/baseline`。
本轮根目录：
`CODI_rebuttal_runs/rebuttal_20260325/llama1b_gsm8k_t6_12ep_two_seeds_20261020_v1/`。

2026-10-20 12:25 CST 已提交数组 **740928**，任务对应 `740928_0` 至 `740928_7`。
提交后核实每项申请 4 GPU、32 CPU；提交瞬时状态为 PENDING，不能据此宣称已开始训练。
独立半小时监控已启动，句柄见 `monitor/launch.json`，原任务的监控保留。

入口：

- `CODI/train_on_gsm8k_dataset/train_llama1b_t6_multiseed.py`
- `CODI/train_on_gsm8k_dataset/slurm_llama1b_t6_multiseed.sh`

逐项命令见 `commands/*.json`；实际提交句柄以 `submission.json` 为准；
`monitor/STATUS.md`、`monitor/progress.json`、`monitor/handle.json` 保存监控信息。
`runs/<method>_s<seed>/` 包含 smoke、实际训练配置、GPU 采样、checkpoint、逐 epoch 评测和最终汇总。
