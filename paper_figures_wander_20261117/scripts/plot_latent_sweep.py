#!/usr/bin/env python3
"""
从 latent_sweep_gsm8k 结果目录提取数据并画图

横坐标: latent token num (1-18)
纵坐标: GSM8K 准确率

图1: codi vs codi_sircl
图2: simcon vs sircl
图4: training latent tokens 对 Sim-CoT / Sim-CoT+SIRCL 的影响
"""

import argparse
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Import the palette copied beside this script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from color_config import COLOR_LIST, COLORS

# 模型显示名称映射
MODEL_DISPLAY_NAMES = {
    "codi": "CODI",
    "codi_sircl": "CODI+wander",
    "simcon": "Sim-CoT",
    "simcon_sircl": "SIM-CoT+wander",
}

# 模型颜色映射（参考 color_config.py 的同色系，但在本文件里加深）
# CODI 组使用 red/blue，Sim-CoT 组使用 purple/teal，避免两张 group 图颜色完全相同。
MODEL_COLORS = {
    "codi": "#F57178",
    "codi_sircl": "#5B93D6",
    "simcon": "#ED992C",
    "simcon_sircl": "#66D4CD",
}

# 训练 latent token 面积图单独使用红蓝对比，突出 +SIRCL 的增益区域。
TRAIN_COLORS = {
    "simcon": "#F57178",
    "simcon_sircl": "#4E85C8",
}

# 模型标记样式
MODEL_MARKERS = {"codi": "o", "codi_sircl": "s", "simcon": "^", "simcon_sircl": "D"}

TRAIN_LATENT_SWEEP = [
    {"latent_num": 6, "simcon": 53.22, "simcon_sircl": 56.10, "delta_pp": 2.88},
    {"latent_num": 16, "simcon": 44.50, "simcon_sircl": 58.00, "delta_pp": 13.50},
    {"latent_num": 32, "simcon": 43.06, "simcon_sircl": 57.01, "delta_pp": 13.95},
]

LLAMA1B_DATASET_LATENT_SWEEP = [
    {"dataset": "GSM8K", "latent_num": 6, "no_sircl": 53.20, "sircl": 56.10},
    {"dataset": "GSM8K", "latent_num": 16, "no_sircl": 52.77, "sircl": 57.77},
    {"dataset": "GSM8K", "latent_num": 32, "no_sircl": 47.54, "sircl": 57.24},
    {"dataset": "SVAMP", "latent_num": 6, "no_sircl": 60.20, "sircl": 60.60},
    {"dataset": "SVAMP", "latent_num": 16, "no_sircl": 60.50, "sircl": 64.50},
    {"dataset": "SVAMP", "latent_num": 32, "no_sircl": 58.50, "sircl": 64.00},
    {"dataset": "GSM-Hard", "latent_num": 6, "no_sircl": 12.40, "sircl": 12.70},
    {"dataset": "GSM-Hard", "latent_num": 16, "no_sircl": 11.83, "sircl": 13.12},
    {"dataset": "GSM-Hard", "latent_num": 32, "no_sircl": 10.84, "sircl": 13.50},
    {"dataset": "ASDiv", "latent_num": 6, "no_sircl": 64.50, "sircl": 65.50},
    {"dataset": "ASDiv", "latent_num": 16, "no_sircl": 65.55, "sircl": 65.94},
    {"dataset": "ASDiv", "latent_num": 32, "no_sircl": 63.73, "sircl": 65.47},
    {"dataset": "CommonsenseQA", "latent_num": 6, "no_sircl": 71.00, "sircl": 71.80},
    {"dataset": "CommonsenseQA", "latent_num": 16, "no_sircl": 71.83, "sircl": 71.66},
    {"dataset": "CommonsenseQA", "latent_num": 32, "no_sircl": 69.70, "sircl": None},
]

LLAMA1B_DATASET_SLUGS = {
    "GSM8K": "gsm8k",
    "SVAMP": "svamp",
    "GSM-Hard": "gsm_hard",
    "ASDiv": "asdiv",
    "CommonsenseQA": "commonsenseqa",
}

LLAMA1B_COT_SFT_BASELINES = {
    "GSM8K": 60.8,
    "CommonsenseQA": 62.8,
    "SVAMP": 64.0,
    "GSM-Hard": 14.1,
    "ASDiv": 66.7,
}

PAPER_LABEL_SIZE = 20
PAPER_TICK_SIZE = 17
PAPER_LEGEND_SIZE = 17
PAPER_LINE_WIDTH = 3.2
PAPER_MARKER_SIZE = 11
PAPER_DPI = 300
GROUP_LABEL_SIZE = 32
GROUP_TICK_SIZE = 22
GROUP_LEGEND_SIZE = 22
GROUP_LINE_WIDTH = 4.0
GROUP_MARKER_SIZE = 14
TRAIN_LABEL_SIZE = 28
TRAIN_TICK_SIZE = 15
TRAIN_LEGEND_SIZE = 14
TRAIN_AXIS_ANNOT_SIZE = 20
TRAIN_DELTA_SIZE = 17

# 设置中文字体支持（如果需要）
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def collect_results(results_dir: str) -> pd.DataFrame:
    """从各个 latent_N 目录收集结果"""
    all_data = []

    results_path = Path(results_dir)

    for latent_dir in sorted(results_path.glob("latent_*")):
        if not latent_dir.is_dir():
            continue

        # 提取 latent 数值
        try:
            latent_num = int(latent_dir.name.split("_")[1])
        except (IndexError, ValueError):
            continue

        # 读取 all_results.csv
        csv_path = latent_dir / "summary" / "all_results.csv"
        if not csv_path.exists():
            print(f"警告: {csv_path} 不存在")
            continue

        try:
            df = pd.read_csv(csv_path)
            df["latent_num"] = latent_num
            all_data.append(df)
        except Exception as e:
            print(f"读取 {csv_path} 失败: {e}")
            continue

    if not all_data:
        raise ValueError(f"未找到任何结果数据: {results_dir}")

    return pd.concat(all_data, ignore_index=True)


def plot_latent_sweep(df: pd.DataFrame, output_dir: str):
    """生成两个图: codi组 和 simcon组"""

    os.makedirs(output_dir, exist_ok=True)

    # 按模型和 latent_num 分组，取平均准确率
    summary = df.groupby(["model", "latent_num"])["accuracy"].mean().reset_index()

    # 打印数据摘要
    print("\n" + "=" * 60)
    print("数据摘要")
    print("=" * 60)
    pivot = summary.pivot(index="latent_num", columns="model", values="accuracy")
    print(pivot.to_string())

    # 保存数据到 CSV
    csv_path = os.path.join(output_dir, "latent_sweep_summary.csv")
    pivot.to_csv(csv_path)
    print(f"\n数据已保存: {csv_path}")

    # =========================================================================
    # 图1: codi vs codi_sircl
    # =========================================================================
    fig1, ax1 = plt.subplots(figsize=(11, 7))

    models_group1 = ["codi", "codi_sircl"]
    colors_group1 = [MODEL_COLORS["codi"], MODEL_COLORS["codi_sircl"]]
    markers_group1 = [MODEL_MARKERS["codi"], MODEL_MARKERS["codi_sircl"]]

    for model, color, marker in zip(models_group1, colors_group1, markers_group1):
        if model in summary["model"].values:
            model_data = summary[summary["model"] == model].sort_values("latent_num")
            ax1.plot(
                model_data["latent_num"],
                model_data["accuracy"] * 100,
                marker=marker,
                color=color,
                linewidth=GROUP_LINE_WIDTH,
                markersize=GROUP_MARKER_SIZE,
                label=MODEL_DISPLAY_NAMES[model],
                alpha=0.9,
            )

    ax1.set_xlabel("Latent Tokens Number", fontsize=GROUP_LABEL_SIZE)
    ax1.set_ylabel("Accuracy (%)", fontsize=GROUP_LABEL_SIZE)
    ax1.tick_params(axis="both", labelsize=GROUP_TICK_SIZE)
    ax1.legend(loc="best", fontsize=GROUP_LEGEND_SIZE)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(range(1, 19))
    ax1.set_xlim(0.5, 18.5)

    # 设置 Y 轴范围
    y_min = summary[summary["model"].isin(models_group1)]["accuracy"].min() * 100 - 5
    y_max = summary[summary["model"].isin(models_group1)]["accuracy"].max() * 100 + 5
    ax1.set_ylim(max(0, y_min), min(100, y_max))

    plt.tight_layout()
    fig1_path = os.path.join(output_dir, "latent_sweep_codi_group.png")
    fig1.savefig(fig1_path, dpi=PAPER_DPI, bbox_inches="tight")
    print(f"图1已保存: {fig1_path}")
    plt.close(fig1)

    # =========================================================================
    # 图2: simcon vs sircl
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(11, 7))

    models_group2 = ["simcon", "simcon_sircl"]
    colors_group2 = [MODEL_COLORS["simcon"], MODEL_COLORS["simcon_sircl"]]
    markers_group2 = [MODEL_MARKERS["simcon"], MODEL_MARKERS["simcon_sircl"]]

    for model, color, marker in zip(models_group2, colors_group2, markers_group2):
        if model in summary["model"].values:
            model_data = summary[summary["model"] == model].sort_values("latent_num")
            ax2.plot(
                model_data["latent_num"],
                model_data["accuracy"] * 100,
                marker=marker,
                color=color,
                linewidth=GROUP_LINE_WIDTH,
                markersize=GROUP_MARKER_SIZE,
                label=MODEL_DISPLAY_NAMES[model],
                alpha=0.9,
            )

    ax2.set_xlabel("Latent Tokens Number", fontsize=GROUP_LABEL_SIZE)
    ax2.set_ylabel("Accuracy (%)", fontsize=GROUP_LABEL_SIZE)
    ax2.tick_params(axis="both", labelsize=GROUP_TICK_SIZE)
    ax2.legend(loc="best", fontsize=GROUP_LEGEND_SIZE)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(range(1, 19))
    ax2.set_xlim(0.5, 18.5)

    # 设置 Y 轴范围
    if summary[summary["model"].isin(models_group2)].shape[0] > 0:
        y_min = (
            summary[summary["model"].isin(models_group2)]["accuracy"].min() * 100 - 5
        )
        y_max = (
            summary[summary["model"].isin(models_group2)]["accuracy"].max() * 100 + 5
        )
        ax2.set_ylim(max(0, y_min), min(100, y_max))

    plt.tight_layout()
    fig2_path = os.path.join(output_dir, "latent_sweep_simcon_group.png")
    fig2.savefig(fig2_path, dpi=PAPER_DPI, bbox_inches="tight")
    print(f"图2已保存: {fig2_path}")
    plt.close(fig2)

    # =========================================================================
    # 图3: 所有模型对比 (合并图)
    # =========================================================================
    fig3, ax3 = plt.subplots(figsize=(13, 8))

    all_models = ["codi", "codi_sircl", "simcon", "simcon_sircl"]
    all_colors = [MODEL_COLORS[m] for m in all_models]
    all_markers = [MODEL_MARKERS[m] for m in all_models]

    for model, color, marker in zip(all_models, all_colors, all_markers):
        if model in summary["model"].values:
            model_data = summary[summary["model"] == model].sort_values("latent_num")
            ax3.plot(
                model_data["latent_num"],
                model_data["accuracy"] * 100,
                marker=marker,
                color=color,
                linewidth=PAPER_LINE_WIDTH,
                markersize=PAPER_MARKER_SIZE,
                label=MODEL_DISPLAY_NAMES[model],
                alpha=0.9,
            )

    ax3.set_xlabel("Latent Token Number", fontsize=PAPER_LABEL_SIZE)
    ax3.set_ylabel("GSM8K Accuracy (%)", fontsize=PAPER_LABEL_SIZE)
    ax3.tick_params(axis="both", labelsize=PAPER_TICK_SIZE)
    ax3.legend(loc="best", fontsize=PAPER_LEGEND_SIZE)
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(range(1, 19))
    ax3.set_xlim(0.5, 18.5)

    plt.tight_layout()
    fig3_path = os.path.join(output_dir, "latent_sweep_all_models.png")
    fig3.savefig(fig3_path, dpi=PAPER_DPI, bbox_inches="tight")
    print(f"图3已保存: {fig3_path}")
    plt.close(fig3)

    return summary


def plot_training_latent_sweep(output_dir: str) -> pd.DataFrame:
    """画训练阶段 latent token 数量对 Sim-CoT / SIRCL 的影响。"""

    os.makedirs(output_dir, exist_ok=True)

    train_df = pd.DataFrame(TRAIN_LATENT_SWEEP)
    csv_path = os.path.join(output_dir, "training_latent_token_sweep_summary.csv")
    train_df.to_csv(csv_path, index=False)
    print(f"\n训练 latent token 数据已保存: {csv_path}")

    fig, ax = plt.subplots(figsize=(9.0, 6.0))

    x_values = train_df["latent_num"].to_numpy()
    simcon_values = train_df["simcon"].to_numpy()
    sircl_values = train_df["simcon_sircl"].to_numpy()
    y_floor = 40

    ax.fill_between(
        x_values,
        y_floor,
        simcon_values,
        color=TRAIN_COLORS["simcon"],
        alpha=0.22,
        label="_nolegend_",
    )
    ax.fill_between(
        x_values,
        simcon_values,
        sircl_values,
        color=TRAIN_COLORS["simcon_sircl"],
        alpha=0.52,
        label="wander gain area",
    )

    ax.plot(
        x_values,
        simcon_values,
        marker=MODEL_MARKERS["simcon"],
        color=TRAIN_COLORS["simcon"],
        linewidth=2.5,
        markersize=8,
        label=MODEL_DISPLAY_NAMES["simcon"],
        alpha=0.95,
    )
    ax.plot(
        x_values,
        sircl_values,
        marker=MODEL_MARKERS["simcon_sircl"],
        color=TRAIN_COLORS["simcon_sircl"],
        linewidth=3.0,
        markersize=8,
        label=MODEL_DISPLAY_NAMES["simcon_sircl"],
        alpha=0.95,
    )

    for _, row in train_df.iterrows():
        x = row["latent_num"]
        y_top = max(row["simcon"], row["simcon_sircl"])
        y_base = min(row["simcon"], row["simcon_sircl"])
        ax.vlines(
            x,
            y_base,
            y_top,
            color="#5C8ECF",
            linewidth=1.6,
            alpha=0.75,
            linestyles="--",
        )
        ax.annotate(
            f"{row['simcon']:.1f}%",
            xy=(x, row["simcon"]),
            xytext=(0, -18),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=TRAIN_AXIS_ANNOT_SIZE,
            color="#9D4D4D",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor="none",
                alpha=0.76,
            ),
        )
        ax.annotate(
            f"{row['simcon_sircl']:.1f}%",
            xy=(x, row["simcon_sircl"]),
            xytext=(0, -15),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=TRAIN_AXIS_ANNOT_SIZE,
            color="#356BAA",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor="none",
                alpha=0.76,
            ),
        )
        ax.annotate(
            f"+{row['delta_pp']:.1f}pp",
            xy=(x, y_top),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=TRAIN_DELTA_SIZE,
            color="#2F5F9F",
            fontweight="bold",
        )

    ax.set_xlabel("Latent Tokens Number", fontsize=TRAIN_LABEL_SIZE)
    ax.set_ylabel("Accuracy (%)", fontsize=TRAIN_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TRAIN_TICK_SIZE)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=3,
        fontsize=TRAIN_LEGEND_SIZE,
        framealpha=0.9,
        columnspacing=1.2,
        handlelength=1.8,
        borderaxespad=0.2,
    )
    ax.grid(True, alpha=0.3)
    ax.set_xticks(x_values)
    ax.set_xlim(4, 34)
    ax.set_ylim(y_floor, 62)

    plt.tight_layout()
    fig_path = os.path.join(output_dir, "training_latent_token_sweep_simcon.png")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"训练 latent token 图已保存: {fig_path}")
    plt.close(fig)

    return train_df


def plot_llama1b_multidataset_latent_sweep(output_dir: str) -> pd.DataFrame:
    """为 LLaMA1B latent16/32 的每个数据集生成一张 no-SIRCL vs SIRCL 图。"""

    os.makedirs(output_dir, exist_ok=True)

    llama_df = pd.DataFrame(LLAMA1B_DATASET_LATENT_SWEEP)
    csv_path = os.path.join(output_dir, "llama1b_latent_sweep_multidataset_summary.csv")
    llama_df.to_csv(csv_path, index=False)
    print(f"\nLLaMA1B 多数据集 latent sweep 数据已保存: {csv_path}")

    for dataset in llama_df["dataset"].drop_duplicates():
        dataset_df = llama_df[llama_df["dataset"] == dataset].sort_values("latent_num")
        x_values = dataset_df["latent_num"].to_numpy()
        no_sircl_values = dataset_df["no_sircl"].to_numpy(dtype=float)
        sircl_values = dataset_df["sircl"].astype(float).to_numpy()
        valid_sircl = ~np.isnan(sircl_values)
        cot_sft_value = LLAMA1B_COT_SFT_BASELINES[dataset]

        valid_values = np.concatenate(
            [no_sircl_values, sircl_values[valid_sircl], [cot_sft_value]]
        )
        y_min = max(0, valid_values.min() - 4)
        y_max = min(100, valid_values.max() + 5)
        y_floor = max(0, y_min - 1)

        fig, ax = plt.subplots(figsize=(7.2, 5.6))

        ax.axhline(
            cot_sft_value,
            color="#444444",
            linewidth=2.2,
            linestyle=(0, (6, 4)),
            alpha=0.82,
            label="CoT-SFT",
        )

        ax.fill_between(
            x_values,
            y_floor,
            no_sircl_values,
            color=TRAIN_COLORS["simcon"],
            alpha=0.18,
            label="_nolegend_",
        )
        if valid_sircl.sum() >= 2:
            ax.fill_between(
                x_values,
                no_sircl_values,
                sircl_values,
                where=valid_sircl,
                color=TRAIN_COLORS["simcon_sircl"],
                alpha=0.42,
                interpolate=True,
                label="wander gain area",
            )
        elif valid_sircl.sum() == 1:
            valid_x = x_values[valid_sircl]
            valid_no_sircl = no_sircl_values[valid_sircl]
            valid_sircl_values = sircl_values[valid_sircl]
            ax.vlines(
                valid_x,
                valid_no_sircl,
                valid_sircl_values,
                color=TRAIN_COLORS["simcon_sircl"],
                linewidth=10,
                alpha=0.25,
                label="wander gain area",
            )

        ax.plot(
            x_values,
            no_sircl_values,
            marker="o",
            color=TRAIN_COLORS["simcon"],
            linewidth=3.0,
            markersize=10,
            label="no-wander",
            alpha=0.96,
        )
        ax.plot(
            x_values[valid_sircl],
            sircl_values[valid_sircl],
            marker="s",
            color=TRAIN_COLORS["simcon_sircl"],
            linewidth=3.2,
            markersize=10,
            label="SIM-CoT+wander",
            alpha=0.96,
        )

        for _, row in dataset_df.iterrows():
            x = row["latent_num"]
            no_sircl = row["no_sircl"]
            sircl = row["sircl"]
            ax.annotate(
                f"{no_sircl:.1f}%",
                xy=(x, no_sircl),
                xytext=(0, -17),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=15,
                color="#9D4D4D",
                bbox=dict(
                    boxstyle="round,pad=0.16",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.78,
                ),
            )
            if pd.notna(sircl):
                y_top = max(no_sircl, sircl)
                ax.vlines(
                    x,
                    min(no_sircl, sircl),
                    y_top,
                    color=TRAIN_COLORS["simcon_sircl"],
                    linewidth=1.5,
                    alpha=0.72,
                    linestyles="--",
                )
                ax.annotate(
                    f"{sircl:.1f}%",
                    xy=(x, sircl),
                    xytext=(0, 12),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=15,
                    color="#356BAA",
                    bbox=dict(
                        boxstyle="round,pad=0.16",
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.78,
                    ),
                )
            else:
                ax.annotate(
                    "pending",
                    xy=(x, no_sircl),
                    xytext=(0, 20),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=15,
                    color="#666666",
                    fontweight="bold",
                    bbox=dict(
                        boxstyle="round,pad=0.18",
                        facecolor="white",
                        edgecolor="#BBBBBB",
                        alpha=0.86,
                    ),
                )

        ax.set_xlabel("Training Latent Tokens Number", fontsize=21)
        ax.set_ylabel(f"{dataset} Accuracy (%)", fontsize=21)
        ax.tick_params(axis="both", labelsize=17)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=4,
            fontsize=12,
            framealpha=0.92,
            columnspacing=0.9,
            handlelength=1.6,
            borderaxespad=0.2,
        )
        ax.grid(True, alpha=0.3)
        ax.set_xticks(x_values)
        ax.set_xlim(4, 34)
        ax.set_ylim(y_floor, y_max)

        plt.tight_layout()
        fig_path = os.path.join(
            output_dir,
            f"llama1b_latent_sweep_{LLAMA1B_DATASET_SLUGS[dataset]}.png",
        )
        fig.savefig(fig_path, dpi=PAPER_DPI, bbox_inches="tight")
        print(f"LLaMA1B {dataset} latent sweep 图已保存: {fig_path}")
        plt.close(fig)

    return llama_df


def main():
    # Keep result identifiers/data intact; configure only input/output paths.
    report_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Redraw latent sweep figures with wander display labels."
    )
    parser.add_argument(
        "--results-dir", type=Path, default=report_root.parent / "latent_sweep_gsm8k"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=report_root / "figures" / "latent_sweep"
    )
    args = parser.parse_args()
    results_dir = str(args.results_dir)
    output_dir = str(args.output_dir)

    print("=" * 60)
    print("Latent Sweep 结果可视化")
    print("=" * 60)
    print(f"结果目录: {results_dir}")
    print(f"输出目录: {output_dir}")

    # 收集数据
    print("\n正在收集数据...")
    df = collect_results(results_dir)
    print(f"共收集到 {len(df)} 条记录")
    print(f"模型: {df['model'].unique().tolist()}")
    print(f"Latent 范围: {df['latent_num'].min()} - {df['latent_num'].max()}")

    # 画图
    print("\n正在生成图表...")
    summary = plot_latent_sweep(df, output_dir)
    plot_training_latent_sweep(output_dir)
    plot_llama1b_multidataset_latent_sweep(output_dir)

    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)
    print(f"\n输出文件:")
    print(f"  - {output_dir}/latent_sweep_summary.csv")
    print(f"  - {output_dir}/latent_sweep_codi_group.png")
    print(f"  - {output_dir}/latent_sweep_simcon_group.png")
    print(f"  - {output_dir}/latent_sweep_all_models.png")
    print(f"  - {output_dir}/training_latent_token_sweep_summary.csv")
    print(f"  - {output_dir}/training_latent_token_sweep_simcon.png")
    print(f"  - {output_dir}/llama1b_latent_sweep_multidataset_summary.csv")
    print(f"  - {output_dir}/llama1b_latent_sweep_gsm8k.png")
    print(f"  - {output_dir}/llama1b_latent_sweep_svamp.png")
    print(f"  - {output_dir}/llama1b_latent_sweep_gsm_hard.png")
    print(f"  - {output_dir}/llama1b_latent_sweep_asdiv.png")
    print(f"  - {output_dir}/llama1b_latent_sweep_commonsenseqa.png")


if __name__ == "__main__":
    main()
