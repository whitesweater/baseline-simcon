# 多长度缺口补齐审批单

状态：**A01–A08 已获用户批准：每组 2 GPU，共 16 GPU；本轮在 HPC2 执行。** 多 seed 扩展降级为后续工作。
此前自动提交进程已停止，旧多 seed 正式数组 `730050` 的 12 个待运行任务已全部撤回；该旧流程继续保持停止。
两个已完成的 GPU smoke 仅验证两步训练及评测，不算完整实验结果。

## 统计范围与结论

本轮先按 **LLaMA-3.2-1B-Instruct、seed 11、T=16/32** 统计。
每条 baseline 均包括原版和 +SIRCL：SIM-CoT 为 `use_decoder=True`，CODI 为 `use_decoder=False`。
不把多 seed、其他 backbone 或新增 T=6 对照混进本次数量。

- 新增方法/数据集覆盖缺口：**8 组，全部为 CODI / CODI+SIRCL**。
- **本轮新训练审批范围为 A01–A08，共 8 组。** 新训练沿用已确认的 12 epoch。
- B01–B08 为已有结果清单，**不安排重跑，不计入新训练数量**。
  新实验使用 12 epoch，不等于追溯要求所有历史实验改成 12 epoch。
  比较时记录实际训练预算；如将来确需同预算对照，再单独讨论，不能把它自动列为当前缺口。

“1 组实验”在这里指一次特定训练域、方法、长度、seed 的训练。
同一 checkpoint 的多个数据集评测不重复计为训练组数。

## A：真正未覆盖的 8 组，建议优先

所有行均为 seed 11、12 epoch；当前在所查仓库、已知下载权重目录及 HPC3 rebuttal 目录中未找到对应的完整训练结果。

| ID | 训练域 | 方法 | T | Decoder | 动作 |
| --- | --- | --- | ---: | --- | --- |
| A01 | GSM8K-Aug | CODI | 16 | False | 新训练 |
| A02 | GSM8K-Aug | CODI | 32 | False | 新训练 |
| A03 | GSM8K-Aug | CODI+SIRCL | 16 | False | 新训练 |
| A04 | GSM8K-Aug | CODI+SIRCL | 32 | False | 新训练 |
| A05 | CommonsenseQA-CoT | CODI | 16 | False | 新训练 |
| A06 | CommonsenseQA-CoT | CODI | 32 | False | 新训练 |
| A07 | CommonsenseQA-CoT | CODI+SIRCL | 16 | False | 新训练 |
| A08 | CommonsenseQA-CoT | CODI+SIRCL | 32 | False | 新训练 |

CODI 的历史推理长度 sweep 不能充当 T=16/32 训练：其原始训练参数为 T=6。
GSM8K 训练的 CODI 在 CommonsenseQA 上输出数学答案的迁移评测，也不能充当 CommonsenseQA 训练实验。
其他 backbone 的结果不填入这个 LLaMA-1B 矩阵。

## B：已有覆盖的 8 组，仅保留与核对

此前把 B 全部列为重跑，是将新实验的 12-epoch 要求扩大到了已有结果，现已撤回。
CommonsenseQA 的四组 SIM-CoT / SIM-CoT+SIRCL 均为 10 epoch；不能说这一整组训练预算不一致。
GSM8K 的原版为 10 epoch，SIRCL 原计划为 12 epoch；该差异单独记录，不自动触发重训。

| ID | 训练域 | 方法 | T | 现有证据 | 本轮动作 |
| --- | --- | --- | ---: | --- | --- |
| B01 | GSM8K-Aug | SIM-CoT | 16 | 10 epoch 最终 checkpoint；GSM8K 52.77% | 保留并复用 |
| B02 | GSM8K-Aug | SIM-CoT | 32 | 10 epoch 最终 checkpoint；GSM8K 47.54% | 保留并复用 |
| B03 | GSM8K-Aug | SIM-CoT+SIRCL | 16 | 12 epoch 计划，当前选用 epoch 11；GSM8K 57.77% | 只读核对原有最终 checkpoint |
| B04 | GSM8K-Aug | SIM-CoT+SIRCL | 32 | 12 epoch 计划，当前选用 epoch 10；GSM8K 57.24% | 只读核对原有最终 checkpoint |
| B05 | CommonsenseQA-CoT | SIM-CoT | 16 | 10 epoch 最终 checkpoint；69.94% | 保留并复用 |
| B06 | CommonsenseQA-CoT | SIM-CoT | 32 | 10 epoch 最终 checkpoint；71.74% | 保留并复用 |
| B07 | CommonsenseQA-CoT | SIM-CoT+SIRCL | 16 | 10 epoch 最终 checkpoint；71.66% | 保留并复用 |
| B08 | CommonsenseQA-CoT | SIM-CoT+SIRCL | 32 | 10 epoch 最终 checkpoint；70.19% | 保留并复用 |

选中 checkpoint 位于第 10/11 epoch，只说明当前核验了这些文件，不能证明原始训练未完成。
如找到已有第 12 epoch checkpoint，先核对及补评测；找不到也不在本轮自行决定重训。

因此 CommonsenseQA 并非“所有方法都没有多长度结果”。四组旧 LLaMA-1B SIM-CoT 结果已逐一核验：
`num_latent` 为 16/32、保存 epoch 为 10、step 为 580、seed 为 11；权重均含 decoder 参数。

## 已批准的执行配置

| 项目 | 本轮批准值 |
| --- | --- |
| Backbone | LLaMA-3.2-1B-Instruct |
| Seed | 11，其他 seed 暂缓 |
| Epoch | 所有新训练均为 12 |
| Global batch | 128：2 GPU × per-GPU 32 × accumulation 2 |
| 优化器日程 | 沿用现有 Trainer：lr=8e-4、cosine、warmup_ratio=0.03、weight_decay=0.1、max_grad_norm=2 |
| LoRA / projector | r=128、alpha=32；projector dim=2048；保持各方法原有目标，distill factor=20 |
| 输入限制 | model_max_length=512、max_token_num=200；记录过滤后样本数与数据指纹 |
| SIRCL（已批准） | Euclidean；T=16 用 R=6，T=32 用 R=10；λ=0.05，沿用已核验的长链 SIM-CoT 配方并作为 CODI 的预先固定配置 |
| 主结果 | 预先指定第 12 epoch 最终 checkpoint，不按测试集挑最优 checkpoint |
| 评测 | greedy；`num_latent=inf_latent_iterations=T` |
| 存储 | 新建单 seed 缺口补齐 run 树，不写入原多 seed 目录、不覆盖历史结果 |
| 目标执行环境 | HPC2；优先使用用户指定的三个空闲容器，每任务 2 GPU；HPC2 Slurm 队列也在授权范围内 |
| 并发 | 8 组同时运行，共 16 GPU；8 卡容器跑四组 GSM8K，两个 4 卡容器按 T=16/32 分放 CommonsenseQA |

SIRCL 的 R 随 T 改变，这是沿用的长度配方，不是固定 R 的单因素长度实验。
本轮不额外做 R/λ 搜索；如需改变这些值，应先修改这张审批单，不能在测试结果出来后选择。

## 数据、评测数量及执行顺序

- GSM8K-Aug：本地离线原始 train 为 385620 条；每个方法使用相同的数据版本与过滤规则。
  每个最终模型评测 GSM8K / SVAMP / GSM-Hard / ASDiv，规模为 1319 / 200 / 1319 / 2305。
- CommonsenseQA：使用已有 `zen-E/CommonsenseQA-GPT4omini` 的 CoT 数据，HPC3 离线已读出
  train=8196、validation=1221。这里是该 CoT 子集，不能标成未核验的完整原始训练集。
  每个方法必须在此训练集上训练，最终在对应 validation 评测。
- A 阶段：8 次正式训练 + 20 份最终 checkpoint 的数据集评测。
- B 清单：0 次新训练；只读核对已有产物。若发现具体评测文件缺失，再单列需要补的评测任务。

批准后的执行顺序（用户进一步要求直接登录容器启动，已通过本地测试）：

1. 参数化现有 CODI 无 decoder 入口，支持数据域、seed 11、T=16/32、12 epoch。
   当前 `train_llama1b_nodecoder.sh` 固定 T=6，且只允许 seed 1/22、固定训练步数，不能原样提交。
2. 生成 A01–A08 的逐项命令、独立目录和运行 manifest，核对方法、SIRCL 开关、长度、数据域和 epoch。
   使用同一 Trainer / 数据处理流程，不改变模型核心逻辑。
3. 本地参数矩阵与完整启动/产物审计流程已验证，三个容器核验 GPU、共享文件、运行库及离线数据；直接启动正式训练。
4. 固定分配每组两张互斥 GPU，同一容器尽量运行相同训练域和 token 长度；每个任务失败即记录，不自动修改训练参数。
5. 每个完成任务记录固定最终 checkpoint、实际 epoch / step、训练时间、峰值显存和结果路径。
   不自动重跑 B 清单；多 seed 不自动恢复。

## 旧结果入口与审计材料

- [原始长度结果索引](latent_token_results.md) 包含数学权重、重测结果和 CommonsenseQA 结果路径。
- CommonsenseQA SIM-CoT：`CODI_rebuttal_runs/rebuttal_20260325/commonsense_llama1b_simcot_latent_budget_v1/results_posthoc_debug/latent{16,32}/summary/all_results.csv`。
- CommonsenseQA SIM-CoT+SIRCL：`CODI_rebuttal_runs/rebuttal_20260325/commonsense_llama1b_simcot_sircl_latent_budget_v1/results/latent{16,32}/summary/all_results.csv`。
- 本次 checkpoint 参数审计、HPC3 数据与停止自动提交的记录位于本地忽略目录
  `CODI_rebuttal_runs/rebuttal_20260325/continuation_audit_20261017/`。
- 机器可读逐项表：[length_gap_approval_2026-10-17.csv](length_gap_approval_2026-10-17.csv)。

**已批准范围：A01–A08 共 8 组新训练，每组 2 GPU、12 epoch。B01–B08 保留既有结果；多 seed 不恢复。容器分配与操作入口见 [HPC2 执行记录](length_gap_A_hpc2_2026-10-18.md)。**
