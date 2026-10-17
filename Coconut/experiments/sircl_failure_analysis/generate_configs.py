#!/usr/bin/env python3
"""Generate matched COCONUT/SIRCL training and evaluation configs."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml


def absolute_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as in_f:
        for chunk in iter(lambda: in_f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def common_config(model_path, train_path, val_path, seed):
    return {
        "project": "coconut_sircl_failure_analysis",
        "only_eval": False,
        "coconut": False,
        "cot": True,
        "no_thoughts": False,
        "no_cot": False,
        "coconutgpt": True,
        "c_thought": 0,
        "epochs_per_stage": 1,
        "max_latent_stage": 0,
        "pad_latent_to_max": True,
        "save_only_improve": True,
        "uniform_prob": 0.0,
        "model_id": str(model_path),
        "load_model_path": None,
        "seed": seed,
        "resume": 0,
        "bf16": True,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "reset_optimizer": False,
        "batch_size_training": 32,
        "debug": False,
        "gradient_accumulation_steps": 1,
        "num_epochs": 15,
        "lr": 1e-4,
        "weight_decay": 0.01,
        "mode": "coconut_baseline",
        "training_method": "only_base_causallm",
        "train_or_eval": "train",
        "wandb": False,
    }


def coconut_config(parent, arm, seed):
    config = dict(parent)
    config.update(
        {
            "coconut": True,
            "cot": False,
            "c_thought": 2,
            "epochs_per_stage": 3,
            "max_latent_stage": 3,
            "pad_latent_to_max": True,
            "save_only_improve": False,
            "load_model_path": arm["parent_checkpoint"],
            "resume": 3,
            "reset_optimizer": True,
            "num_epochs": 25,
            "mode": "coconut_baseline",
            "use_trajectory_consistency": True,
            "trajectory_radius_threshold": arm.get("radius", 2.0),
            "trajectory_loss_factor": arm["lambda"],
            "seed": seed,
        }
    )
    return config


def write_yaml(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--model-path", required=True)
    args = parser.parse_args()

    repo_root = absolute_path(args.repo_root)
    run_root = absolute_path(args.run_root)
    model_path = absolute_path(args.model_path)
    config_root = run_root / "configs"
    checkpoint_root = run_root / "checkpoints"
    config_root.mkdir(parents=True, exist_ok=True)

    domains = {
        "gsm8k": {
            "train": repo_root / "Coconut/data/gsm_train.json",
            "validation": repo_root / "Coconut/data/gsm_test.json",
            "eval_datasets": ["gsm8k", "svamp", "gsm_hard", "asdiv"],
        },
        "commonsense": {
            "train": run_root / "data/commonsense_train.json",
            "validation": run_root / "data/commonsense_validation.json",
            "eval_datasets": [
                str(run_root / "data/commonsense_validation.json")
            ],
        },
    }
    for domain in domains.values():
        for key in ("train", "validation"):
            if not domain[key].exists():
                raise FileNotFoundError(domain[key])
    if not (model_path / "config.json").exists():
        raise FileNotFoundError(model_path / "config.json")

    manifest = {
        "repo_root": str(repo_root),
        "run_root": str(run_root),
        "model_path": str(model_path),
        "model_config_sha256": sha256(model_path / "config.json"),
        "fixed_design": {
            "backbone": "LLaMA-3.2-1B-Instruct",
            "c_thought": 2,
            "max_latent_stage": 3,
            "fully_implicit_latents": 6,
            "radius": 2.0,
            "baseline_lambda": 0.0,
            "sircl_lambda": 0.1,
            "calibrated_radius": {
                "gsm8k": 70.0,
                "commonsense": 36.0,
            },
            "calibrated_lambda": {
                "gsm8k": 0.001,
                "commonsense": 0.0001,
            },
            "seeds": [0, 1, 2],
        },
        "configs": {},
        "data": {},
    }
    for domain_name, domain in domains.items():
        manifest["data"][domain_name] = {
            key: {
                "path": str(domain[key]),
                "sha256": sha256(domain[key]),
            }
            for key in ("train", "validation")
        }
        for seed in (0, 1, 2):
            parent_name = f"formal/{domain_name}/seed{seed}/cot_parent"
            parent = common_config(
                model_path,
                domain["train"],
                domain["validation"],
                seed,
            )
            parent.update(
                {
                    "save_path": str(checkpoint_root),
                    "name": parent_name,
                }
            )
            parent_path = (
                config_root / "formal" / domain_name / f"seed{seed}" / "cot.yaml"
            )
            write_yaml(parent_path, parent)
            parent_checkpoint = checkpoint_root / parent_name / "checkpoint_15"

            calibrated_radius = 70.0 if domain_name == "gsm8k" else 36.0
            calibrated_lambda = 0.001 if domain_name == "gsm8k" else 0.0001
            calibrated_lambda_name = (
                "l0001" if domain_name == "gsm8k" else "l00001"
            )
            arms = {
                "baseline": {
                    "lambda": 0.0,
                    "name": f"formal/{domain_name}/seed{seed}/coconut_lambda0",
                    "parent_checkpoint": str(parent_checkpoint),
                },
                "sircl": {
                    "lambda": 0.1,
                    "radius": 2.0,
                    "name": (
                        f"formal/{domain_name}/seed{seed}/"
                        "coconut_sircl_r2_l01"
                    ),
                    "parent_checkpoint": str(parent_checkpoint),
                },
                "calibrated": {
                    "lambda": calibrated_lambda,
                    "radius": calibrated_radius,
                    "name": (
                        f"formal/{domain_name}/seed{seed}/"
                        f"coconut_sircl_r{int(calibrated_radius)}_"
                        f"{calibrated_lambda_name}"
                    ),
                    "parent_checkpoint": str(parent_checkpoint),
                },
            }
            for arm_name, arm in arms.items():
                train_config = coconut_config(parent, arm, seed)
                train_config["name"] = arm["name"]
                train_path = (
                    config_root
                    / "formal"
                    / domain_name
                    / f"seed{seed}"
                    / f"{arm_name}.yaml"
                )
                write_yaml(train_path, train_config)

                eval_config = dict(train_config)
                eval_config.update(
                    {
                        "save_path": str(run_root / "eval_summaries"),
                        "name": f"{arm['name']}/eval",
                        "only_eval": True,
                        "load_model_path": str(
                            checkpoint_root / arm["name"] / "checkpoint_25"
                        ),
                        "resume": 9,
                        "train_or_eval": "eval",
                        "eval_batch_size": 1,
                        "eval_prompt_template": "plain",
                        "answer_extraction": "hash",
                        "decode_generated_only": False,
                        "expected_latent_tokens": 6,
                        "eval_datasets": domain["eval_datasets"],
                    }
                )
                eval_path = (
                    config_root
                    / "formal"
                    / domain_name
                    / f"seed{seed}"
                    / f"{arm_name}_eval.yaml"
                )
                write_yaml(eval_path, eval_config)

    smoke_parent_name = "smoke/cot_parent"
    smoke_parent = common_config(
        model_path,
        domains["gsm8k"]["train"],
        domains["gsm8k"]["validation"],
        0,
    )
    smoke_parent.update(
        {
            "save_path": str(checkpoint_root),
            "name": smoke_parent_name,
            "debug": True,
            "batch_size_training": 2,
            "num_epochs": 1,
            "max_train_steps": 3,
            "bf16": True,
        }
    )
    write_yaml(config_root / "smoke/cot.yaml", smoke_parent)
    smoke_checkpoint = checkpoint_root / smoke_parent_name / "checkpoint_1"
    for arm_name, factor in (("baseline", 0.0), ("sircl", 0.1)):
        arm = {
            "lambda": factor,
            "name": f"smoke/coconut_{arm_name}",
            "parent_checkpoint": str(smoke_checkpoint),
        }
        smoke_config = coconut_config(smoke_parent, arm, 0)
        smoke_config.update(
            {
                "name": arm["name"],
                "resume": 9,
                "num_epochs": 10,
                "debug": True,
                "batch_size_training": 2,
                "max_train_steps": 3,
                "bf16": True,
            }
        )
        write_yaml(config_root / f"smoke/{arm_name}.yaml", smoke_config)
        if arm_name == "baseline":
            calibration_probe = dict(smoke_config)
            calibration_probe.update(
                {
                    "name": "smoke/calibration_probe",
                    "max_train_steps": 8,
                }
            )
            write_yaml(
                config_root / "smoke/calibration_probe.yaml",
                calibration_probe,
            )
        smoke_eval = dict(smoke_config)
        smoke_eval.update(
            {
                "save_path": str(run_root / "eval_summaries"),
                "name": f"smoke/coconut_{arm_name}/eval",
                "only_eval": True,
                "load_model_path": str(
                    checkpoint_root
                    / f"smoke/coconut_{arm_name}"
                    / "checkpoint_10"
                ),
                "train_or_eval": "eval",
                "eval_batch_size": 1,
                "eval_prompt_template": "plain",
                "answer_extraction": "hash",
                "decode_generated_only": False,
                "expected_latent_tokens": 6,
            }
        )
        write_yaml(
            config_root / f"smoke/{arm_name}_eval.yaml",
            smoke_eval,
        )
    calibrated_smoke = dict(
        yaml.safe_load((config_root / "smoke/baseline.yaml").read_text())
    )
    calibrated_smoke.update(
        {
            "name": "smoke/coconut_calibrated",
            "trajectory_radius_threshold": 70.0,
            "trajectory_loss_factor": 0.01,
        }
    )
    write_yaml(config_root / "smoke/calibrated.yaml", calibrated_smoke)
    calibrated_low_smoke = dict(calibrated_smoke)
    calibrated_low_smoke.update(
        {
            "name": "smoke/coconut_calibrated_low",
            "trajectory_loss_factor": 0.001,
            "max_train_steps": 8,
        }
    )
    write_yaml(
        config_root / "smoke/calibrated_low.yaml",
        calibrated_low_smoke,
    )

    commonsense_parent_name = "smoke/commonsense/cot_parent"
    commonsense_parent = common_config(
        model_path,
        domains["commonsense"]["train"],
        domains["commonsense"]["validation"],
        0,
    )
    commonsense_parent.update(
        {
            "save_path": str(checkpoint_root),
            "name": commonsense_parent_name,
            "debug": True,
            "batch_size_training": 2,
            "num_epochs": 1,
            "max_train_steps": 3,
            "bf16": True,
        }
    )
    write_yaml(
        config_root / "smoke/commonsense/cot.yaml",
        commonsense_parent,
    )
    commonsense_probe_arm = {
        "lambda": 0.0,
        "radius": 2.0,
        "name": "smoke/commonsense/calibration_probe",
        "parent_checkpoint": str(
            checkpoint_root / commonsense_parent_name / "checkpoint_1"
        ),
    }
    commonsense_probe = coconut_config(
        commonsense_parent,
        commonsense_probe_arm,
        0,
    )
    commonsense_probe.update(
        {
            "name": commonsense_probe_arm["name"],
            "resume": 9,
            "num_epochs": 10,
            "debug": True,
            "batch_size_training": 2,
            "max_train_steps": 8,
            "bf16": True,
        }
    )
    write_yaml(
        config_root / "smoke/commonsense/calibration_probe.yaml",
        commonsense_probe,
    )
    commonsense_calibrated = dict(commonsense_probe)
    commonsense_calibrated.update(
        {
            "name": "smoke/commonsense/coconut_calibrated_low",
            "trajectory_radius_threshold": 36.0,
            "trajectory_loss_factor": 0.001,
        }
    )
    write_yaml(
        config_root / "smoke/commonsense/calibrated_low.yaml",
        commonsense_calibrated,
    )
    commonsense_calibrated_very_low = dict(commonsense_calibrated)
    commonsense_calibrated_very_low.update(
        {
            "name": "smoke/commonsense/coconut_calibrated_very_low",
            "trajectory_loss_factor": 0.0001,
        }
    )
    write_yaml(
        config_root / "smoke/commonsense/calibrated_very_low.yaml",
        commonsense_calibrated_very_low,
    )

    for path in sorted(config_root.rglob("*.yaml")):
        relative = str(path.relative_to(config_root))
        manifest["configs"][relative] = {
            "path": str(path),
            "sha256": sha256(path),
        }
    manifest_path = run_root / "experiment_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "configs": len(manifest["configs"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
