# Qwen0.6B CommonsenseQA 并发对照

用户将当前诊断范围明确为 Qwen3-0.6B 的 CommonsenseQA，并授权同时运行多个短训练，检查学习率和 batch size。2026-10-20 16:58 CST 已启动三个四卡 worker，共 12 张 A800；有界队列共 14 项，不自动增加试验。

## 原始日志依据

论文 Qwen GSM8K 两行已对应到原始日志、checkpoint 和逐题预测：

| 方法 | GSM8K | 被选 checkpoint / epoch | 计划 epoch | 原始日志 |
| --- | ---: | --- | ---: | --- |
| SIM-CoT | 754/1319 = 57.1645% | 5994 / 6 | 10 | `CODI/qwenmanul4.log:2` |
| SIM-CoT+SIRCL | 760/1319 = 57.6194% | 18981 / 19 | 20 | `multimodel_gsm8k_math500_aime_v1/nohup_logs/qwen3_06b.r6.simcot_sircl.log:4` |

两份实际启动命令均为 Qwen3-0.6B-Base、decoder=True、6 latent、LR=3e-4、4 GPU × 每卡 batch96 × accumulation1，即全局 batch384；LoRA r128 / alpha32。SIRCL 为 lambda0.05、R6。CLI 声明 dropout0，但邻近历史训练源码硬编码 LoRA dropout0.1；缺少当时运行模块的直接记录，因此实际 dropout0.1 属于有源码支持的推断。

原始训练历史全部匹配相应 console 日志。两 checkpoint 的 12 项数据集指标均通过恢复答案原始类型后的预测复算。论文 SIRCL 的 SVAMP 数值取自其他 checkpoint，GSM8K 两行也不是相同 epoch 对照，须保留这些条件。

完整证据位于：
`CODI_rebuttal_runs/rebuttal_20260325/diagnosis_cross_backbone_20261020/qwen_gsm8k_paper_original_log_audit.md`
及同目录证据 JSON。

## 外部参照

- [CODI 作者脚本](https://github.com/zhenyi4/codi/blob/2c2314662c63e9f482ebc46614ffe9af17a241e5/scripts/train_llama1b_gsm8k-aug.sh) 的 8e-4、10 epoch 对应 Llama-1B；不能当作 Qwen 的已验证设置。
- [SIM-CoT 作者 3B 脚本](https://github.com/InternLM/SIM-CoT/blob/d1d56afbe705cfcbf5911b588da6c3083825598d/CODI/scripts/train_llama3b_gsm8k-aug-decoder-2.sh) 明确 3e-4、8 epoch、r128/alpha32、decoder=True。论文报告的 3B batch64 与公开脚本的每卡32、累积4存在口径差异，脚本没有明确实际设备数。
- [ByteDance VeOmni Qwen0.6B-Base 配置](https://github.com/ByteDance-Seed/VeOmni/blob/main/configs/text/qwen3_lora.yaml) 提供 LR=1e-4 的普通 SFT 参照；其任务、LoRA 和 batch 配置不同，本轮只将其用于学习率候选范围。

## 本轮共同条件与变量

所有任务为 Qwen3-0.6B-Base、CommonsenseQA、CODI 或 CODI+SIRCL、6 latent、15 epoch、seed11、每项4卡，保留 r128/alpha32、实际 LoRA dropout0.1、BF16、cosine、warmup0.03、weight decay0.1、clip2、distillation factor20 和 GC=False。训练缓存含7400条，评测为1221条验证集。

12 个核心任务是：

`LR {1e-4, 2e-4, 3e-4} × global batch {128, 384} × {CODI, CODI+SIRCL(lambda0.05,R2)}`

另加两个参照：

- LR3e-4、global128、lambda0.1/R2：当前较差配方的受控参照。
- LR3e-4、global384、lambda0.05/R6：历史 GSM8K 参数的迁移候选。

所有任务固定每卡 batch32，global128/384 分别使用 accumulation1/3。这样先比较有效 batch 对更新日程的影响；它不等同于历史每卡96/累积1的逐项复现。batch 相关的蒸馏标准差仍按本轮一致的 microbatch32 计算。

## 初始化与可比性

原入口在构造模型之后才由 Trainer 设置 seed，不能保证同 seed 的两个模型具有相同的随机初始化。本轮只在独立源码快照中将 seeding 提前到模型、LoRA 和 projector 构造之前；不改动运行中任务使用的快照。

每个任务的 smoke/formal、每个 rank 都必须匹配同一份初始化 SHA256：全部398个可训练张量（82,841,600参数）以及特殊 token embedding/head 行。首批三个任务的24份初始化记录已全部通过；不一致会在训练前报错。任一任务失败会停止领取后续任务，已运行任务保留。

每个 epoch 保存并评测；最终 epoch15 与验证集最佳 checkpoint 分开汇报。该队列用于验证集参数搜索，不作为独立测试集上的确认实验。单次小样本 mask 对照未恢复 Qwen 的差距，因此本轮保持原 mask 行为，专门检验优化配方。

## 产物与监控

实验根：`CODI_rebuttal_runs/rebuttal_20260325/qwen06b_commonsense_controlled_20261020_v1/`

- `plan.json`、`commands/`、`code/provenance.json`：任务、完整命令和源码变化。
- `initialization_reference.json`、`runs/Qxx/initialization/`：初始化一致性证据。
- `workers/`、`claims/`、`launch.json`：容器、卡组、进程和接续任务。
- `monitor/progress.json`、`monitor/events.jsonl`：半小时巡检，间隔实际执行 `sleep 1800`。
- `runs/Qxx/summary.json`、`all_checkpoint_results.csv`：逐 epoch 和最终结果。

既有 Llama-1B 双 seed 的 HPC3 数组740928继续运行；本轮对照完成后，两批结果及原有已完成副本统一进入最终 HTML 报告。
