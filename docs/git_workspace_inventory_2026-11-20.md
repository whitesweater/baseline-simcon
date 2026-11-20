# Git 工作区整理（2026-11-20）

整理分支：`codex/rebuttal-workspace-cleanup`；远端：`origin`（`whitesweater/baseline-simcon`）。开始整理并 fetch 后，本地领先远端 57 个提交，无远端新增提交需要合并。

## 提交范围

- 资产准备：保留外部指定的 cache 目录，增加 Qwen2.5-0.5B-Instruct 配置，模型下载时显式解除 Hugging Face 离线模式。Python 文件按 Black 格式化。
- 历史汇报：纳入 `experiment_results_summary_2026-10-18.md` 和对应的独立 HTML。两者为原有日期的历史快照；本次未重新核验实验指标，也未将其更新为当前结果。
- 论文绘图：纳入 `paper_figures_wander_20261117/README.md` 与七个 Python 源文件。将原 `logs/sweep_runtime.py` 复制至 `scripts/` 以保留可复用的文字审计入口；原文件仍在本地。绘图源码按 Black 格式化，保留原分析算法。
- 仓库规则：补充会话导出、当前论文 PDF、绘图输出、索引页、manifest 和核验快照的精确忽略规则。

## 仅保留本地的文件

新忽略的文件包括根目录 `codex-session-*.md`、`nips2026_YuwenHao.pdf`，以及 `paper_figures_wander_*/` 下的生成产物。README 和 `scripts/` 继续受版本控制；不忽略整套绘图源码。

以下 32 个已跟踪路径通过 `git rm --cached` 停止跟踪，文件没有从磁盘删除：

- `.claude/settings.json`：机器本地的 agent 配置。
- `Coconut/ckpts/gsm_cot`：指向本机 checkpoint 的符号链接。
- `CODI_rebuttal_runs/rebuttal_20260325/manual_eval_best_ckpts/llama3b_simcot_ckpt53982_aime_svamp/`：15 个原始评测文件。
- `CODI_rebuttal_runs/rebuttal_20260325/manual_eval_best_ckpts/llama3b_simcot_sircl_ckpt53982_aime_svamp/`：15 个原始评测文件。

这 32 个路径已逐个核对：普通文件与 HEAD 内容一致，LFS 文件与原指针的 SHA-256 一致，符号链接目标与 HEAD 一致。同步移除两条评测输出目录的 LFS 规则；保留 `Coconut/data/*.json` 的 LFS 管理。已有 Git 历史保持完整。

没有对其他已版本化的小型汇总表、文档插图、依赖锁文件或被工具入口引用的 `imported_skills/` 源码进行批量取消跟踪。

## 验证

- 原有 57 个待推送提交的 218 个新增 blob 完成常见凭据格式扫描，未发现匹配。整理提交后再次扫描全部待推送 blob，仍未发现匹配；最大文件为约 200 KB 的历史 HTML 汇报。
- 八个 Python 文件完成语法检查和 Black 检查；资产准备和四个小型绘图辅助模块通过 Ruff。
- 两个改动的 shell 文件通过 `bash -n`。
- Qwen2.5 本地完整模型复用及 manifest 写入、环境 cache 覆盖、图库相对链接均通过临时目录 smoke 检查，未下载模型、未启动训练或评测任务。
- 三个复制来的旧绘图模块全量 Ruff 检查仍有 63 项既存问题，主要为未使用导入、变量和导入位置；本次未重写这些历史分析代码。
- 以下已有针对性测试全部通过：**63 passed in 94.16s**。测试文件为 `CODI/test_result_metrics.py`、`CODI/test_seed_statistics.py`，以及 `CODI/train_on_gsm8k_dataset/` 下的 `test_train_llama1b_launcher.py`、`test_codi_four_gpu.py`、`test_codi_length_gap_launcher.py`、`test_codi_t6_oom_fallback.py` 和 `test_latent_length_smoke_gate.py`。

模型、数据、checkpoint、原始日志及生成图片继续留在本地；从新克隆复现绘图时需要先准备 README 所列的输入数据。
