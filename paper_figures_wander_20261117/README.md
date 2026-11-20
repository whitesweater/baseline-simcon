# wander 论文图表重绘副本

打开 [index.html](index.html) 浏览本目录实际生成的图片；点击缩略图可打开完整 PNG。索引和图片使用相对路径，保留目录结构即可离线浏览。

2026-11-17 本轮生成后扫描到 **26 张 PNG、4 个 CSV**：latent analysis 为 17 张图与 1 个 CSV，latent sweep 为 9 张图与 3 个 CSV。后续重绘的实际清单以重新生成的索引为准。

本次只修改复制后的绘图脚本中对外展示的方法名：`SIRCL` 改为小写 `wander`，例如 `CODI + wander`、`SIM-CoT + wander`。内部 `sircl`、`codi_sircl` 等键名和匹配规则保持，用于读取已有数据。原始脚本、图片和输入数据保持原样。

## 数据与范围

- `../latent_token_analys_on_gsm8k/`：已有 GSM8K latent 分析结果，供 latent analysis 图重绘。
- `../latent_sweep_gsm8k/`：已有 latent token sweep 结果，供结果汇总与绘图。
- GSM-Hard 等多数据集 sweep、training latent sweep 使用原绘图脚本中已有的固定表；这是旧表重绘，不表示重新评测或新核验了实验数值。
- `figures/latent_analysis/`、`figures/latent_sweep/`：本次重绘输出。实际图数和 CSV 数以索引扫描结果为准。

## 运行环境

从 baseline 根目录执行。使用已有解释器 `.venv/bin/python`，无需安装依赖。`MPLBACKEND=Agg` 用于无显示器绘图；缓存统一写入新目录 `.cache/`。

```bash
# 在 baseline 仓库根目录执行
export MPLBACKEND=Agg
export XDG_CACHE_HOME="$PWD/paper_figures_wander_20261117/.cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
```

重绘 latent sweep：前三张结果曲线读取已有 CSV；training latent sweep 和多数据集 sweep 保留脚本中的原固定表。

```bash
MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib/sweep" \
.venv/bin/python paper_figures_wander_20261117/scripts/plot_latent_sweep.py \
  --results-dir latent_sweep_gsm8k \
  --output-dir paper_figures_wander_20261117/figures/latent_sweep
```

重绘 latent analysis 组合图、分组图及收敛面板：下面的专用 runner 读取已保存 latent 结果，沿用原分析与绘图逻辑，不执行 UMAP / t-SNE，也不重新运行模型。

```bash
MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib/latent" \
.venv/bin/python paper_figures_wander_20261117/scripts/regenerate_latent_figures.py \
  --input-dir latent_token_analys_on_gsm8k \
  --output-dir paper_figures_wander_20261117/figures/latent_analysis
```

复制的底层 `plot_individual_figures.py`、`analyze_latent_visualization.py` 也保留 `--results_dir` / `--output_dir` 参数；本次批量重绘推荐使用上面的 runner。

生成图片后，运行索引命令刷新实际文件清单。索引脚本只扫描已存在文件，不生成或改动图片与数据。

```bash
.venv/bin/python paper_figures_wander_20261117/scripts/build_gallery.py
```

索引优先列出 `convergence_distance_panel.png`、`convergence_similarity_panel.png`（如已生成），然后是 `latent_sweep_codi_group.png`、`llama1b_latent_sweep_gsm_hard.png`，其余 PNG 全部列出。不存在的图不会以占位链接冒充已生成结果。

## Git 跟踪范围

Git 保留本说明及 `scripts/` 下的绘图、索引和文本审计源码。生成的 `figures/`、`logs/`、`index.html`、manifest、核验快照及缓存留在本地并忽略；新克隆需要先准备上述输入数据，再运行重绘与索引命令。

`scripts/sweep_runtime.py` 可在运行 sweep 时额外记录图片中的文字和曲线数据：

```bash
mkdir -p paper_figures_wander_20261117/logs
SWEEP_TEXT_AUDIT_PATH="$PWD/paper_figures_wander_20261117/logs/sweep_text_audit.json" \
.venv/bin/python paper_figures_wander_20261117/scripts/sweep_runtime.py \
  paper_figures_wander_20261117/scripts/plot_latent_sweep.py \
  --results-dir latent_sweep_gsm8k \
  --output-dir paper_figures_wander_20261117/figures/latent_sweep
```
