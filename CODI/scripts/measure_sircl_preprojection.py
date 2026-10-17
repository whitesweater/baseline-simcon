#!/usr/bin/env python3
"""Measure SIRCL radii at the exact pre-projection training-loss site.

The training loss uses six recurrent hidden states h_1, ..., h_6 before the
learned projection.  This probe intentionally excludes the initial question
state and never uses projected states when computing the centroid or radii.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

CODI_ROOT = Path(__file__).resolve().parents[1]
if str(CODI_ROOT) not in sys.path:
    sys.path.insert(0, str(CODI_ROOT))

from src.model import ModelArguments, TrainingArguments
from test_multi_dataset import MultiDatasetEvaluator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--dataset-json", required=True)
    parser.add_argument("--probe-output-dir", required=True)
    parser.add_argument("--use-decoder", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--expected-source-samples", type=int, default=1319)
    parser.add_argument("--num-latent", type=int, default=6)
    parser.add_argument("--radius", type=float, default=2.0)
    parser.add_argument(
        "--deltas",
        type=float,
        nargs="+",
        default=(0.25, 0.5, 1.0, 2.0),
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_latent <= 0:
        parser.error("--num-latent must be positive")
    if args.max_samples < 0:
        parser.error("--max-samples must be nonnegative")
    if args.radius < 0:
        parser.error("--radius must be nonnegative")
    if any(delta <= 0 for delta in args.deltas):
        parser.error("all --deltas must be positive")
    return args


def load_questions(path: Path, expected_samples: int) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not isinstance(payload.get("question"), list):
        raise ValueError(
            f"Expected a dict with a question list in {path}, got {type(payload).__name__}"
        )
    questions = [str(question).strip().replace("  ", " ") for question in payload["question"]]
    if len(questions) != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} source samples, found {len(questions)} in {path}"
        )
    return questions


def percentile(values: torch.Tensor, q: float) -> float:
    return float(torch.quantile(values, q).item())


def as_float(value: torch.Tensor) -> float:
    return float(value.item())


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this probe")

    output_dir = Path(args.probe_output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(Path(args.dataset_json), args.expected_source_samples)
    source_sample_count = len(questions)
    if args.max_samples:
        questions = questions[: args.max_samples]

    torch.manual_seed(11)
    torch.cuda.manual_seed_all(11)

    model_args = ModelArguments(
        model_name_or_path=args.model_name_or_path,
        ckpt_dir=args.ckpt_dir,
        lora_r=128,
        lora_alpha=32,
        lora_init=True,
        use_decoder=args.use_decoder,
    )
    training_args = TrainingArguments(
        output_dir=str(output_dir / "hf_runtime"),
        seed=11,
        model_max_length=512,
        bf16=True,
        num_latent=args.num_latent,
        use_lora=True,
        use_prj=True,
        prj_dim=2048,
        prj_no_ln=False,
        prj_dropout=0.0,
        inf_latent_iterations=args.num_latent,
        remove_eos=True,
        trajectory_space_type="euclidean",
        trajectory_radius_threshold=args.radius,
        report_to=[],
    )

    evaluator = MultiDatasetEvaluator(model_args, training_args)
    evaluator.load_model()
    batches = evaluator._prepare_batches(questions, args.batch_size)

    all_distances: list[torch.Tensor] = []
    per_sample_mean: list[torch.Tensor] = []
    per_sample_active_fraction: list[torch.Tensor] = []
    state_rows: list[dict[str, Any]] = []
    sample_offset = 0

    for batch_index, batch in enumerate(batches):
        with torch.inference_mode():
            outputs = evaluator.model.codi(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=True,
                output_hidden_states=True,
            )
            past_key_values = outputs.past_key_values
            latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
            if training_args.use_prj:
                latent_embd = evaluator.model.prj(latent_embd)

            pre_projection_states = []
            for _ in range(args.num_latent):
                outputs = evaluator.model.codi(
                    inputs_embeds=latent_embd,
                    use_cache=True,
                    output_hidden_states=True,
                    past_key_values=past_key_values,
                )
                past_key_values = outputs.past_key_values
                pre_projection = outputs.hidden_states[-1][:, -1, :]
                pre_projection_states.append(pre_projection)
                latent_embd = pre_projection.unsqueeze(1)
                if training_args.use_prj:
                    latent_embd = evaluator.model.prj(latent_embd)

            states = torch.stack(pre_projection_states, dim=1).float()
            centroid = states.mean(dim=1, keepdim=True)
            distances = torch.linalg.vector_norm(states - centroid, dim=-1)
            slacks = torch.clamp(distances - args.radius, min=0.0)
            active = distances > args.radius

        distances_cpu = distances.cpu()
        slacks_cpu = slacks.cpu()
        active_cpu = active.cpu()
        batch_size = distances_cpu.shape[0]
        all_distances.append(distances_cpu.reshape(-1))
        per_sample_mean.append(distances_cpu.mean(dim=1))
        per_sample_active_fraction.append(active_cpu.float().mean(dim=1))

        for local_index in range(batch_size):
            sample_index = sample_offset + local_index
            for latent_index in range(args.num_latent):
                state_rows.append(
                    {
                        "model": args.model_label,
                        "sample_index": sample_index,
                        "latent_index": latent_index + 1,
                        "radius": float(distances_cpu[local_index, latent_index].item()),
                        "active_at_R": int(active_cpu[local_index, latent_index].item()),
                        "slack": float(slacks_cpu[local_index, latent_index].item()),
                    }
                )
        sample_offset += batch_size
        print(
            f"[Probe] {args.model_label}: batch {batch_index + 1}/{len(batches)}, "
            f"samples={sample_offset}/{len(questions)}",
            flush=True,
        )

    distances = torch.cat(all_distances).float()
    sample_mean = torch.cat(per_sample_mean).float()
    sample_active_fraction = torch.cat(per_sample_active_fraction).float()
    slack = torch.clamp(distances - args.radius, min=0.0)
    active = distances > args.radius

    per_step = []
    distance_matrix = distances.reshape(len(questions), args.num_latent)
    for latent_index in range(args.num_latent):
        values = distance_matrix[:, latent_index]
        step_slack = torch.clamp(values - args.radius, min=0.0)
        per_step.append(
            {
                "latent_index": latent_index + 1,
                "radius_mean": as_float(values.mean()),
                "radius_median": percentile(values, 0.5),
                "active_count": int((values > args.radius).sum().item()),
                "active_fraction": as_float((values > args.radius).float().mean()),
                "mean_slack": as_float(step_slack.mean()),
            }
        )

    tail_rates = {
        f"R_plus_{delta:g}": {
            "threshold": args.radius + delta,
            "count": int((distances > args.radius + delta).sum().item()),
            "fraction": as_float((distances > args.radius + delta).float().mean()),
        }
        for delta in args.deltas
    }

    summary = {
        "schema_version": "1.0",
        "model": args.model_label,
        "base_model": os.path.realpath(args.model_name_or_path),
        "checkpoint": os.path.realpath(args.ckpt_dir),
        "dataset": "GSM8K test",
        "dataset_source": os.path.realpath(args.dataset_json),
        "source_sample_count": source_sample_count,
        "evaluated_sample_count": len(questions),
        "representation": "pre_projection_recurrent_hidden_states",
        "states": "h_1,...,h_6; initial question state excluded",
        "num_latent_states_per_sample": args.num_latent,
        "num_state_terms": int(distances.numel()),
        "radius_threshold": args.radius,
        "radius": {
            "mean": as_float(distances.mean()),
            "std_population": as_float(distances.std(unbiased=False)),
            "min": as_float(distances.min()),
            "p10": percentile(distances, 0.10),
            "p25": percentile(distances, 0.25),
            "median": percentile(distances, 0.50),
            "p75": percentile(distances, 0.75),
            "p90": percentile(distances, 0.90),
            "p95": percentile(distances, 0.95),
            "p99": percentile(distances, 0.99),
            "max": as_float(distances.max()),
        },
        "hinge": {
            "active_count": int(active.sum().item()),
            "active_fraction": as_float(active.float().mean()),
            "inactive_count": int((~active).sum().item()),
            "inactive_fraction": as_float((~active).float().mean()),
            "mean_slack": as_float(slack.mean()),
            "mean_slack_given_active": (
                as_float(slack[active].mean()) if bool(active.any()) else 0.0
            ),
        },
        "tail_rates": tail_rates,
        "per_sample": {
            "mean_radius_mean": as_float(sample_mean.mean()),
            "mean_radius_median": percentile(sample_mean, 0.5),
            "active_fraction_mean": as_float(sample_active_fraction.mean()),
            "active_fraction_median": percentile(sample_active_fraction, 0.5),
            "all_states_inactive_fraction": as_float(
                (sample_active_fraction == 0).float().mean()
            ),
            "all_states_active_fraction": as_float(
                (sample_active_fraction == 1).float().mean()
            ),
        },
        "per_step": per_step,
        "runtime": {
            "batch_size": args.batch_size,
            "dtype": "bfloat16 model; float32 radius computation",
            "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device()),
            "torch_version": torch.__version__,
        },
    }

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    rows_path = output_dir / "state_metrics.csv"
    with rows_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(state_rows[0]))
        writer.writeheader()
        writer.writerows(state_rows)

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[Probe] wrote {summary_path}", flush=True)
    print(f"[Probe] wrote {rows_path}", flush=True)


if __name__ == "__main__":
    main()
