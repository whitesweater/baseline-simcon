#!/usr/bin/env python3
"""Analyze the paired three-seed Llama-1B no-decoder CODI experiment.

The six input CSV files are validated as one complete unit before any report is
published.  Accuracies in the machine-readable outputs remain proportions in
[0, 1]; the Markdown report displays accuracies as percentages.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable


METHODS = ("codi", "codi_sircl")
METHOD_LABELS = {"codi": "CODI", "codi_sircl": "CODI+SIRCL"}
SEEDS = (1, 11, 22)
DATASETS = ("gsm8k", "svamp", "gsm-hard", "asdiv")
OPTIONAL_SOURCE_DATASETS = {"commonsense"}
T_CRITICAL_DF2_95 = 4.3026527299
OUTPUT_FILENAMES = (
    "per_seed_results.csv",
    "summary_statistics.csv",
    "paired_tests.csv",
    "summary.md",
    "analysis.json",
)
RECIPE_CONFOUND = (
    "RECIPE CONFOUND: seed 11 SIRCL used 2 GPUs, global batch size 64, "
    "10 epochs, and lambda=0.05, whereas seed 1/22 SIRCL used 4 GPUs, "
    "global batch size 128, 12 epochs, and lambda=0.1. Therefore these "
    "significance tests are exploratory and this experiment must not be "
    "described as changing only the random seed."
)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    default_stage = (
        repo_root
        / "CODI_rebuttal_runs"
        / "rebuttal_20260325"
        / "llama1b_nodecoder_multiseed_v1"
    )
    parser = argparse.ArgumentParser(
        description=(
            "Create paired three-seed CODI versus CODI+SIRCL statistics from "
            "the fixed-final-epoch evaluations on GSM8K and three OOD datasets."
        )
    )
    parser.add_argument(
        "--stage",
        type=Path,
        default=default_stage,
        help=f"experiment stage root (default: {default_stage})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate all inputs and show the output plan without writing files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace the five report files if any already exist",
    )
    return parser.parse_args()


def input_path(stage: Path, method: str, seed: int) -> Path:
    return (
        stage
        / "evaluation"
        / method
        / f"seed_{seed}"
        / "final_epoch"
        / "summary"
        / "all_results.csv"
    )


def read_one_result(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise ValueError(f"missing input file: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"empty input file: {path}")

    try:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"CSV has no header: {path}")
            missing_columns = {"dataset", "accuracy"} - set(reader.fieldnames)
            if missing_columns:
                raise ValueError(
                    f"CSV is missing columns {sorted(missing_columns)}: {path}"
                )
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as error:
        raise ValueError(f"could not read CSV {path}: {error}") from error

    datasets = [row.get("dataset", "").strip() for row in rows]
    duplicates = sorted(
        dataset for dataset in set(datasets) if datasets.count(dataset) > 1
    )
    if duplicates:
        raise ValueError(f"duplicate datasets in {path}: {duplicates}")
    observed = set(datasets)
    if not set(DATASETS).issubset(observed) or not observed.issubset(
        set(DATASETS) | OPTIONAL_SOURCE_DATASETS
    ):
        missing = sorted(set(DATASETS) - observed)
        unexpected = sorted(observed - set(DATASETS) - OPTIONAL_SOURCE_DATASETS)
        raise ValueError(
            f"dataset audit failed for {path}: missing={missing}, "
            f"unexpected={unexpected}, observed={datasets}"
        )

    result: dict[str, float] = {}
    for row, dataset in zip(rows, datasets):
        raw_accuracy = row.get("accuracy", "").strip()
        try:
            accuracy = float(raw_accuracy)
        except ValueError as error:
            raise ValueError(
                f"non-numeric accuracy for {dataset} in {path}: "
                f"{raw_accuracy!r}"
            ) from error
        if not math.isfinite(accuracy) or not 0.0 <= accuracy <= 1.0:
            raise ValueError(
                f"accuracy must be finite and in [0, 1] for {dataset} in "
                f"{path}, got {raw_accuracy!r}"
            )
        if dataset in DATASETS:
            result[dataset] = accuracy
    return result


def load_all_inputs(
    stage: Path,
) -> tuple[dict[str, dict[int, dict[str, float]]], list[dict[str, Any]]]:
    values: dict[str, dict[int, dict[str, float]]] = {}
    sources: list[dict[str, Any]] = []
    errors: list[str] = []
    for method in METHODS:
        values[method] = {}
        for seed in SEEDS:
            path = input_path(stage, method, seed)
            try:
                values[method][seed] = read_one_result(path)
                sources.append(
                    {
                        "method": method,
                        "seed": seed,
                        "path": str(path.resolve()),
                    }
                )
            except ValueError as error:
                errors.append(str(error))
    if errors:
        joined = "\n  - ".join(errors)
        raise ValueError(
            "input validation failed; no reports were written:\n  - " + joined
        )
    return values, sources


def summarize(sample: Iterable[float]) -> dict[str, float | int]:
    values = list(sample)
    n = len(values)
    if n != 3:
        raise ValueError(f"this analysis requires exactly 3 observations, got {n}")
    mean = statistics.fmean(values)
    std = statistics.stdev(values)
    se = std / math.sqrt(n)
    margin = T_CRITICAL_DF2_95 * se
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "se": se,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def paired_t_test(deltas: list[float]) -> tuple[float, float]:
    """Return the paired t statistic and exact df=2 two-sided p-value.

    For df=2, the two-sided tail probability has the closed form
    1 - |t| / sqrt(t^2 + 2), avoiding a SciPy dependency.
    """

    stats = summarize(deltas)
    mean = float(stats["mean"])
    se = float(stats["se"])
    if se == 0.0:
        return (0.0, 1.0) if mean == 0.0 else (
            math.copysign(math.inf, mean),
            0.0,
        )
    t_statistic = mean / se
    absolute_t = abs(t_statistic)
    p_value = 1.0 - absolute_t / math.sqrt(absolute_t * absolute_t + 2.0)
    return t_statistic, max(0.0, min(1.0, p_value))


def exact_sign_flip_p_value(deltas: list[float]) -> float:
    observed = abs(statistics.fmean(deltas))
    permuted = [
        abs(statistics.fmean(sign * delta for sign, delta in zip(signs, deltas)))
        for signs in itertools.product((-1.0, 1.0), repeat=len(deltas))
    ]
    tolerance = 1e-15
    extreme = sum(value >= observed - tolerance for value in permuted)
    return extreme / len(permuted)


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=lambda index: (p_values[index], index))
    adjusted = [0.0] * count
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted


def build_analysis(
    values: dict[str, dict[int, dict[str, float]]],
    sources: list[dict[str, Any]],
    stage: Path,
) -> dict[str, Any]:
    per_seed: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []

    for dataset in DATASETS:
        for seed in SEEDS:
            codi = values["codi"][seed][dataset]
            sircl = values["codi_sircl"][seed][dataset]
            per_seed.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "codi_accuracy": codi,
                    "codi_sircl_accuracy": sircl,
                    "delta_sircl_minus_codi": sircl - codi,
                }
            )

    for dataset in DATASETS:
        for method in METHODS:
            accuracies = [values[method][seed][dataset] for seed in SEEDS]
            row: dict[str, Any] = {
                "dataset": dataset,
                "method": method,
                "method_label": METHOD_LABELS[method],
            }
            row.update({f"seed_{seed}_accuracy": value for seed, value in zip(SEEDS, accuracies)})
            row.update(summarize(accuracies))
            row["mean_plus_minus_std"] = (
                f"{float(row['mean']):.6f} ± {float(row['std']):.6f}"
            )
            summaries.append(row)

    for dataset in DATASETS:
        deltas = [
            values["codi_sircl"][seed][dataset] - values["codi"][seed][dataset]
            for seed in SEEDS
        ]
        delta_stats = summarize(deltas)
        t_statistic, p_value = paired_t_test(deltas)
        row = {
            "dataset": dataset,
            "n_pairs": len(deltas),
            **{f"delta_seed_{seed}": value for seed, value in zip(SEEDS, deltas)},
            "mean_delta": delta_stats["mean"],
            "std_delta": delta_stats["std"],
            "se_delta": delta_stats["se"],
            "ci95_low": delta_stats["ci95_low"],
            "ci95_high": delta_stats["ci95_high"],
            "t_statistic": t_statistic,
            "degrees_of_freedom": 2,
            "paired_t_p_value_two_sided": p_value,
            "sign_flip_p_value_exact_two_sided": exact_sign_flip_p_value(deltas),
        }
        paired.append(row)

    adjusted = holm_adjust(
        [float(row["paired_t_p_value_two_sided"]) for row in paired]
    )
    for row, corrected in zip(paired, adjusted):
        row["paired_t_p_value_holm"] = corrected

    return {
        "analysis": "Llama-1B no-decoder CODI vs CODI+SIRCL paired multiseed",
        "stage": str(stage.resolve()),
        "accuracy_unit": "proportion",
        "datasets": list(DATASETS),
        "methods": list(METHODS),
        "seeds": list(SEEDS),
        "confidence_interval": {
            "level": 0.95,
            "distribution": "Student t",
            "degrees_of_freedom": 2,
            "critical_value": T_CRITICAL_DF2_95,
        },
        "multiple_testing": {
            "method": "Holm",
            "family": "four paired t-test dataset p-values",
        },
        "recipe_confound": {
            "prominent_warning": RECIPE_CONFOUND,
            "seed_11_sircl": {
                "gpus": 2,
                "global_batch_size": 64,
                "epochs": 10,
                "lambda": 0.05,
            },
            "seed_1_and_22_sircl": {
                "gpus": 4,
                "global_batch_size": 128,
                "epochs": 12,
                "lambda": 0.1,
            },
            "interpretation": (
                "Exploratory only; the design does not isolate random-seed "
                "variation or the effect of lambda."
            ),
        },
        "sources": sources,
        "per_seed_results": per_seed,
        "summary_statistics": summaries,
        "paired_tests": paired,
    }


def csv_text(rows: list[dict[str, Any]], fields: list[str]) -> str:
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in fields})
    return buffer.getvalue()


def format_percent(value: float) -> str:
    return f"{100.0 * value:.2f}"


def build_markdown(analysis: dict[str, Any]) -> str:
    summaries = {
        (row["dataset"], row["method"]): row
        for row in analysis["summary_statistics"]
    }
    paired = {row["dataset"]: row for row in analysis["paired_tests"]}
    lines = [
        "# Llama-1B no-decoder paired multiseed analysis",
        "",
        "> [!CAUTION]",
        f"> **{RECIPE_CONFOUND}**",
        "",
        "## Main results",
        "",
        (
            "Accuracy is shown as **mean ± sample standard deviation** across "
            "three seeds, in percent. Delta is CODI+SIRCL minus CODI in "
            "percentage points."
        ),
        "",
        "| Dataset | CODI mean ± std (%) | CODI+SIRCL mean ± std (%) | "
        "Mean delta (pp) | Paired t p | Holm p | Exact sign-flip p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        codi = summaries[(dataset, "codi")]
        sircl = summaries[(dataset, "codi_sircl")]
        test = paired[dataset]
        lines.append(
            "| {dataset} | {codi_mean} ± {codi_std} | "
            "{sircl_mean} ± {sircl_std} | {delta} | {p:.6g} | "
            "{holm:.6g} | {sign:.6g} |".format(
                dataset=dataset,
                codi_mean=format_percent(float(codi["mean"])),
                codi_std=format_percent(float(codi["std"])),
                sircl_mean=format_percent(float(sircl["mean"])),
                sircl_std=format_percent(float(sircl["std"])),
                delta=format_percent(float(test["mean_delta"])),
                p=float(test["paired_t_p_value_two_sided"]),
                holm=float(test["paired_t_p_value_holm"]),
                sign=float(test["sign_flip_p_value_exact_two_sided"]),
            )
        )

    lines.extend(
        [
            "",
            "## Statistical specification",
            "",
            (
                "Each method/dataset summary uses n=3, sample standard "
                "deviation (ddof=1), SE = std/sqrt(3), and a two-sided 95% "
                f"Student-t interval with df=2 and t*= {T_CRITICAL_DF2_95}."
            ),
            (
                "Paired deltas use matching seed IDs. Paired t-test p-values "
                "are two-sided and corrected jointly across the four datasets "
                "with Holm's method. The exact two-sided sign-flip test "
                "enumerates all 2^3=8 sign assignments."
            ),
            "",
            "## Interpretation boundary",
            "",
            (
                "**These results are exploratory.** Because the seed 11 SIRCL "
                "recipe differs in GPU count, global batch size, epoch count, "
                "and lambda, neither statistical significance nor a larger "
                "mean can be attributed to random seed alone or to lambda=0.1."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def render_outputs(analysis: dict[str, Any]) -> dict[str, str]:
    per_seed_fields = [
        "dataset",
        "seed",
        "codi_accuracy",
        "codi_sircl_accuracy",
        "delta_sircl_minus_codi",
    ]
    summary_fields = [
        "dataset",
        "method",
        "method_label",
        "seed_1_accuracy",
        "seed_11_accuracy",
        "seed_22_accuracy",
        "n",
        "mean",
        "std",
        "se",
        "ci95_low",
        "ci95_high",
        "mean_plus_minus_std",
    ]
    paired_fields = [
        "dataset",
        "n_pairs",
        "delta_seed_1",
        "delta_seed_11",
        "delta_seed_22",
        "mean_delta",
        "std_delta",
        "se_delta",
        "ci95_low",
        "ci95_high",
        "t_statistic",
        "degrees_of_freedom",
        "paired_t_p_value_two_sided",
        "paired_t_p_value_holm",
        "sign_flip_p_value_exact_two_sided",
    ]
    return {
        "per_seed_results.csv": csv_text(
            analysis["per_seed_results"], per_seed_fields
        ),
        "summary_statistics.csv": csv_text(
            analysis["summary_statistics"], summary_fields
        ),
        "paired_tests.csv": csv_text(analysis["paired_tests"], paired_fields),
        "summary.md": build_markdown(analysis),
        "analysis.json": json.dumps(
            json_safe(analysis), indent=2, sort_keys=True, ensure_ascii=False
        )
        + "\n",
    }


def publish_outputs(output_dir: Path, rendered: dict[str, str], force: bool) -> None:
    existing = [output_dir / name for name in OUTPUT_FILENAMES if (output_dir / name).exists()]
    if existing and not force:
        paths = "\n  - ".join(str(path) for path in existing)
        raise FileExistsError(
            "refusing to overwrite existing reports without --force:\n  - " + paths
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_paths: dict[str, Path] = {}
    try:
        for filename in OUTPUT_FILENAMES:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{filename}.", suffix=".tmp", dir=output_dir
            )
            temporary_path = Path(temporary_name)
            temporary_paths[filename] = temporary_path
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
                handle.write(rendered[filename])
                handle.flush()
                os.fsync(handle.fileno())
        for filename in OUTPUT_FILENAMES:
            os.replace(temporary_paths[filename], output_dir / filename)
            temporary_paths.pop(filename, None)
    finally:
        for temporary_path in temporary_paths.values():
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def main() -> int:
    args = parse_args()
    stage = args.stage.expanduser().resolve()
    output_dir = stage / "statistics"
    try:
        values, sources = load_all_inputs(stage)
        analysis = build_analysis(values, sources, stage)
        rendered = render_outputs(analysis)
        existing = [
            output_dir / name
            for name in OUTPUT_FILENAMES
            if (output_dir / name).exists()
        ]
        if existing and not args.force and not args.dry_run:
            paths = "\n  - ".join(str(path) for path in existing)
            raise FileExistsError(
                "refusing to overwrite existing reports without --force:\n  - "
                + paths
            )
        if args.dry_run:
            print("dry-run validation passed: 6/6 complete formal-benchmark CSVs")
            print(RECIPE_CONFOUND)
            print(f"would write {len(OUTPUT_FILENAMES)} files to {output_dir}:")
            for filename in OUTPUT_FILENAMES:
                action = "replace" if (output_dir / filename).exists() else "create"
                print(f"  [{action}] {output_dir / filename}")
            return 0
        publish_outputs(output_dir, rendered, args.force)
    except (ValueError, FileExistsError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"wrote complete analysis to {output_dir}")
    print(RECIPE_CONFOUND)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
