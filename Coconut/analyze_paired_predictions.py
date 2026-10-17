#!/usr/bin/env python3
"""Paired accuracy and trajectory analysis for COCONUT vs COCONUT+SIRCL."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import stats


EQUIVALENCE_MARGIN = 0.01


def load_rows(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    by_id = {}
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id in by_id:
            raise ValueError(f"Duplicate sample_id={sample_id} in {path}")
        by_id[sample_id] = row
    return by_id


def bootstrap_ci(values, rng, iterations, quantiles=(0.025, 0.975)):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return [None, None]
    draws = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        draws[index] = rng.choice(values, size=values.size, replace=True).mean()
    return [float(value) for value in np.quantile(draws, quantiles)]


def holm_adjust(p_values):
    if not p_values:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running = 0.0
    count = len(p_values)
    for rank, original_index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[original_index])
        running = max(running, candidate)
        adjusted[original_index] = running
    return adjusted.tolist()


def bh_adjust(p_values):
    """Benjamini-Hochberg adjusted p-values in the original order."""
    if not p_values:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running = 1.0
    count = len(p_values)
    for reverse_rank, original_index in enumerate(reversed(order), start=1):
        rank = count - reverse_rank + 1
        candidate = min(1.0, count * p_values[original_index] / rank)
        running = min(running, candidate)
        adjusted[original_index] = running
    return adjusted.tolist()


def bootstrap_mean_difference(left, right, rng, iterations):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    draws = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        left_draw = rng.choice(left, size=left.size, replace=True).mean()
        right_draw = rng.choice(right, size=right.size, replace=True).mean()
        draws[index] = left_draw - right_draw
    return [float(value) for value in np.quantile(draws, (0.025, 0.975))]


def paired_rows(baseline_path, sircl_path):
    baseline = load_rows(baseline_path)
    sircl = load_rows(sircl_path)
    if set(baseline) != set(sircl):
        missing_baseline = sorted(set(sircl) - set(baseline))[:5]
        missing_sircl = sorted(set(baseline) - set(sircl))[:5]
        raise ValueError(
            "Prediction IDs differ: "
            f"missing_baseline={missing_baseline}, missing_sircl={missing_sircl}"
        )
    rows = []
    for sample_id in sorted(baseline, key=lambda value: (len(value), value)):
        base_row = baseline[sample_id]
        sircl_row = sircl[sample_id]
        if str(base_row["gold"]) != str(sircl_row["gold"]):
            raise ValueError(f"Gold answer mismatch for sample_id={sample_id}")
        rows.append((base_row, sircl_row))
    return rows


def trajectory_group_summary(rows, transition, min_group_size, rng, iterations):
    selected = [
        pair
        for pair in rows
        if transition_label(bool(pair[0]["correct"]), bool(pair[1]["correct"]))
        == transition
    ]
    metric_names = sorted(
        {
            metric
            for baseline, sircl in selected
            for metric in (
                baseline.get("trajectory_metrics") or {}
            ).keys()
            & (sircl.get("trajectory_metrics") or {}).keys()
            if metric != "n_latents"
        }
    )
    summary = {"n": len(selected), "metrics": {}}
    if len(selected) < min_group_size:
        summary["status"] = "insufficient_n"
        return summary
    for metric in metric_names:
        baseline_values = np.asarray(
            [pair[0]["trajectory_metrics"][metric] for pair in selected],
            dtype=np.float64,
        )
        sircl_values = np.asarray(
            [pair[1]["trajectory_metrics"][metric] for pair in selected],
            dtype=np.float64,
        )
        changes = sircl_values - baseline_values
        summary["metrics"][metric] = {
            "baseline_mean": float(baseline_values.mean()),
            "sircl_mean": float(sircl_values.mean()),
            "mean_change": float(changes.mean()),
            "change_95ci": bootstrap_ci(
                changes,
                rng,
                min(iterations, 2000),
            ),
        }
    summary["status"] = "ok"
    return summary


def trajectory_contrast(
    rows,
    left_transition,
    right_transition,
    min_group_size,
    rng,
    iterations,
):
    """Compare baseline trajectories for two outcome-transition groups."""
    grouped = {}
    for transition in (left_transition, right_transition):
        grouped[transition] = [
            pair[0]
            for pair in rows
            if transition_label(
                bool(pair[0]["correct"]),
                bool(pair[1]["correct"]),
            )
            == transition
        ]
    summary = {
        "left_transition": left_transition,
        "right_transition": right_transition,
        "left_n": len(grouped[left_transition]),
        "right_n": len(grouped[right_transition]),
        "metrics": {},
    }
    if min(summary["left_n"], summary["right_n"]) < min_group_size:
        summary["status"] = "insufficient_n"
        return summary

    metric_sets = []
    for transition in (left_transition, right_transition):
        for row in grouped[transition]:
            metrics = row.get("trajectory_metrics") or {}
            metric_sets.append(set(metrics) - {"n_latents"})
    metric_names = sorted(set.intersection(*metric_sets)) if metric_sets else []

    p_values = []
    analyzed_metrics = []
    for metric in metric_names:
        left_values = np.asarray(
            [
                row["trajectory_metrics"][metric]
                for row in grouped[left_transition]
            ],
            dtype=np.float64,
        )
        right_values = np.asarray(
            [
                row["trajectory_metrics"][metric]
                for row in grouped[right_transition]
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(left_values)) or not np.all(
            np.isfinite(right_values)
        ):
            continue
        mann_whitney = stats.mannwhitneyu(
            left_values,
            right_values,
            alternative="two-sided",
        )
        denominator = left_values.size * right_values.size
        cliffs_delta = 2 * float(mann_whitney.statistic) / denominator - 1
        summary["metrics"][metric] = {
            "left_mean": float(left_values.mean()),
            "right_mean": float(right_values.mean()),
            "mean_difference": float(left_values.mean() - right_values.mean()),
            "difference_95ci": bootstrap_mean_difference(
                left_values,
                right_values,
                rng,
                min(iterations, 2000),
            ),
            "cliffs_delta": cliffs_delta,
            "mann_whitney_p": float(mann_whitney.pvalue),
        }
        analyzed_metrics.append(metric)
        p_values.append(float(mann_whitney.pvalue))

    for metric, adjusted_p in zip(analyzed_metrics, bh_adjust(p_values)):
        summary["metrics"][metric]["bh_adjusted_p"] = adjusted_p
    summary["status"] = "ok" if analyzed_metrics else "no_common_metrics"
    return summary


def transition_label(baseline_correct, sircl_correct):
    return ("C" if baseline_correct else "W") + (
        "C" if sircl_correct else "W"
    )


def analyze_pair(
    dataset,
    seed,
    baseline_path,
    sircl_path,
    bootstrap_iterations,
    bootstrap_seed,
    min_geometry_group_size,
):
    rows = paired_rows(baseline_path, sircl_path)
    transitions = Counter(
        transition_label(bool(base["correct"]), bool(sircl["correct"]))
        for base, sircl in rows
    )
    deltas = np.asarray(
        [
            int(bool(sircl["correct"])) - int(bool(base["correct"]))
            for base, sircl in rows
        ],
        dtype=np.float64,
    )
    baseline_accuracy = float(
        np.mean([bool(base["correct"]) for base, _ in rows])
    )
    sircl_accuracy = float(
        np.mean([bool(sircl["correct"]) for _, sircl in rows])
    )
    delta = float(deltas.mean())
    transition_delta = (transitions["WC"] - transitions["CW"]) / max(1, len(rows))
    if not np.isclose(delta, transition_delta):
        raise AssertionError("Transition counts do not reproduce the accuracy delta")

    discordant = transitions["WC"] + transitions["CW"]
    mcnemar_p = (
        float(
            stats.binomtest(
                transitions["WC"],
                discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
        if discordant
        else 1.0
    )
    rng = np.random.default_rng(bootstrap_seed)
    ci95 = bootstrap_ci(deltas, rng, bootstrap_iterations)
    ci90 = bootstrap_ci(
        deltas,
        rng,
        bootstrap_iterations,
        quantiles=(0.05, 0.95),
    )
    geometry = {
        transition: trajectory_group_summary(
            rows,
            transition,
            min_geometry_group_size,
            rng,
            bootstrap_iterations,
        )
        for transition in ("CC", "CW", "WC", "WW")
    }
    geometry_contrasts = {
        "recovery_vs_persistent_error": trajectory_contrast(
            rows,
            "WC",
            "WW",
            min_geometry_group_size,
            rng,
            bootstrap_iterations,
        ),
        "regression_vs_stable_correct": trajectory_contrast(
            rows,
            "CW",
            "CC",
            min_geometry_group_size,
            rng,
            bootstrap_iterations,
        ),
    }

    return {
        "dataset": dataset,
        "seed": seed,
        "baseline_path": str(baseline_path),
        "sircl_path": str(sircl_path),
        "n": len(rows),
        "baseline_accuracy": baseline_accuracy,
        "sircl_accuracy": sircl_accuracy,
        "delta_accuracy": delta,
        "delta_percentage_points": 100 * delta,
        "transitions": {
            key: int(transitions[key]) for key in ("CC", "CW", "WC", "WW")
        },
        "discordant": int(discordant),
        "mcnemar_exact_p": mcnemar_p,
        "paired_bootstrap_95ci": ci95,
        "paired_bootstrap_90ci": ci90,
        "practically_equivalent_1pp": (
            ci90[0] > -EQUIVALENCE_MARGIN
            and ci90[1] < EQUIVALENCE_MARGIN
        ),
        "item_deltas": deltas.tolist(),
        "trajectory_by_transition": geometry,
        "trajectory_contrasts": geometry_contrasts,
    }


def hierarchical_bootstrap(results, iterations, bootstrap_seed):
    grouped = defaultdict(list)
    for result in results:
        grouped[result["dataset"]].append(
            np.asarray(result["item_deltas"], dtype=np.float64)
        )
    rng = np.random.default_rng(bootstrap_seed)
    summaries = []
    for dataset, seed_arrays in sorted(grouped.items()):
        draws = np.empty(iterations, dtype=np.float64)
        for iteration in range(iterations):
            sampled_seed_indices = rng.integers(
                0,
                len(seed_arrays),
                size=len(seed_arrays),
            )
            seed_means = []
            for seed_index in sampled_seed_indices:
                values = seed_arrays[seed_index]
                seed_means.append(
                    rng.choice(values, size=values.size, replace=True).mean()
                )
            draws[iteration] = np.mean(seed_means)
        ci95 = [float(value) for value in np.quantile(draws, (0.025, 0.975))]
        ci90 = [float(value) for value in np.quantile(draws, (0.05, 0.95))]
        dataset_results = [
            result for result in results if result["dataset"] == dataset
        ]
        combined_p = float(
            stats.combine_pvalues(
                [result["mcnemar_exact_p"] for result in dataset_results],
                method="fisher",
            ).pvalue
        )
        summaries.append(
            {
                "dataset": dataset,
                "seeds": len(seed_arrays),
                "mean_delta": float(
                    np.mean(
                        [
                            result["delta_accuracy"]
                            for result in dataset_results
                        ]
                    )
                ),
                "hierarchical_bootstrap_95ci": ci95,
                "hierarchical_bootstrap_90ci": ci90,
                "combined_mcnemar_p": combined_p,
                "practically_equivalent_1pp": (
                    ci90[0] > -EQUIVALENCE_MARGIN
                    and ci90[1] < EQUIVALENCE_MARGIN
                ),
            }
        )
    adjusted = holm_adjust(
        [summary["combined_mcnemar_p"] for summary in summaries]
    )
    for summary, adjusted_p in zip(summaries, adjusted):
        summary["holm_adjusted_p"] = adjusted_p
    return summaries


def parse_pair_spec(spec):
    try:
        identity, paths = spec.split("=", 1)
        dataset, seed = identity.rsplit("@", 1)
        baseline_path, sircl_path = paths.split(",", 1)
    except ValueError as exc:
        raise ValueError(
            "Pair specs must have the form "
            "DATASET@SEED=BASELINE_JSONL,SIRCL_JSONL"
        ) from exc
    return dataset, seed, baseline_path, sircl_path


def render_markdown(payload):
    lines = [
        "# Paired COCONUT vs COCONUT+SIRCL analysis",
        "",
        "| Dataset | Seed | N | Base | SIRCL | Delta (pp) | CW | WC | McNemar p | 95% CI (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in payload["per_seed"]:
        low, high = result["paired_bootstrap_95ci"]
        lines.append(
            f"| {result['dataset']} | {result['seed']} | {result['n']} | "
            f"{100 * result['baseline_accuracy']:.2f} | "
            f"{100 * result['sircl_accuracy']:.2f} | "
            f"{result['delta_percentage_points']:+.2f} | "
            f"{result['transitions']['CW']} | {result['transitions']['WC']} | "
            f"{result['mcnemar_exact_p']:.4g} | "
            f"[{100 * low:+.2f}, {100 * high:+.2f}] |"
        )
    lines.extend(
        [
            "",
            "## Across-seed summary",
            "",
            "| Dataset | Seeds | Mean delta (pp) | Hierarchical 95% CI (pp) | Holm p | Equivalent within 1 pp |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in payload["across_seed"]:
        low, high = summary["hierarchical_bootstrap_95ci"]
        lines.append(
            f"| {summary['dataset']} | {summary['seeds']} | "
            f"{100 * summary['mean_delta']:+.2f} | "
            f"[{100 * low:+.2f}, {100 * high:+.2f}] | "
            f"{summary['holm_adjusted_p']:.4g} | "
            f"{summary['practically_equivalent_1pp']} |"
        )
    lines.extend(
        [
            "",
            "## Baseline-trajectory contrasts",
            "",
            "| Dataset | Seed | Contrast | Metric | N left/right | Mean difference | 95% CI | Cliff's delta | BH p |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for result in payload["per_seed"]:
        for contrast_name, contrast in result["trajectory_contrasts"].items():
            if contrast["status"] != "ok":
                lines.append(
                    f"| {result['dataset']} | {result['seed']} | "
                    f"{contrast_name} | {contrast['status']} | "
                    f"{contrast['left_n']}/{contrast['right_n']} |  |  |  |  |"
                )
                continue
            for metric, values in contrast["metrics"].items():
                low, high = values["difference_95ci"]
                lines.append(
                    f"| {result['dataset']} | {result['seed']} | "
                    f"{contrast['left_transition']} vs "
                    f"{contrast['right_transition']} | {metric} | "
                    f"{contrast['left_n']}/{contrast['right_n']} | "
                    f"{values['mean_difference']:+.4g} | "
                    f"[{low:+.4g}, {high:+.4g}] | "
                    f"{values['cliffs_delta']:+.3f} | "
                    f"{values['bh_adjusted_p']:.4g} |"
                )
    lines.extend(
        [
            "",
            "Transition labels are baseline→SIRCL: CW is a regression and WC is a recovery.",
            "Equivalence uses the pre-registered ±1 percentage-point margin and a 90% bootstrap interval.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pair",
        action="append",
        required=True,
        help="DATASET@SEED=BASELINE_JSONL,SIRCL_JSONL; repeat as needed",
    )
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260724)
    parser.add_argument("--min-geometry-group-size", type=int, default=30)
    args = parser.parse_args()

    per_seed = []
    for index, spec in enumerate(args.pair):
        dataset, seed, baseline_path, sircl_path = parse_pair_spec(spec)
        per_seed.append(
            analyze_pair(
                dataset,
                seed,
                baseline_path,
                sircl_path,
                args.bootstrap_iterations,
                args.bootstrap_seed + index,
                args.min_geometry_group_size,
            )
        )
    across_seed = hierarchical_bootstrap(
        per_seed,
        args.bootstrap_iterations,
        args.bootstrap_seed,
    )
    for result in per_seed:
        result.pop("item_deltas", None)
    payload = {
        "equivalence_margin": EQUIVALENCE_MARGIN,
        "bootstrap_iterations": args.bootstrap_iterations,
        "bootstrap_seed": args.bootstrap_seed,
        "per_seed": per_seed,
        "across_seed": across_seed,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    Path(args.output_md).write_text(render_markdown(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
