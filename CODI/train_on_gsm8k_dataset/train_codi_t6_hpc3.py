"""Run the six approved four-GPU CODI experiments from an isolated source snapshot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from codi_gpu_monitor import GpuMonitor


ROOT = Path(__file__).resolve().parents[2]
STAGE_TAG = os.environ.get(
    "CODI_T6_STAGE_TAG", "codi_qwen06b_llama3b_t6_hpc3_20261019_v1"
)
assert Path(STAGE_TAG).name == STAGE_TAG
STAGE = ROOT / "CODI_rebuttal_runs/rebuttal_20260325" / STAGE_TAG
CODE = STAGE / "code/CODI"
PLAN = STAGE / "plan.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare(qwen_path, llama_path):
    if PLAN.exists():
        raise FileExistsError(PLAN)
    models = {
        "qwen06b": str(Path(qwen_path).resolve()),
        "llama3b": str(Path(llama_path).resolve()),
    }
    tasks = []
    for task_id, model, dataset, sircl in [
        ("C01", "qwen06b", "commonsense", False),
        ("C02", "qwen06b", "commonsense", True),
        ("C03", "llama3b", "commonsense", False),
        ("C04", "llama3b", "commonsense", True),
        ("M01", "llama3b", "icot", False),
        ("M02", "llama3b", "icot", True),
    ]:
        model_path = Path(models[model])
        config = json.loads((model_path / "config.json").read_text())
        tasks.append(
            {
                "id": task_id,
                "model": model,
                "model_path": str(model_path),
                "data_name": dataset,
                "method": "codi_sircl" if sircl else "codi",
                "seed": 11,
                "tokens": 6,
                "epochs": 15 if dataset == "commonsense" else 8,
                "gpus": 4,
                "per_gpu_batch": 32 if model == "qwen06b" else 8,
                "accumulation": 1 if model == "qwen06b" else 4,
                "global_batch": 128,
                "learning_rate": 0.0003,
                "projection_dimension": config["hidden_size"],
                "lambda": 0.1 if sircl else 0.0,
                "radius": 2 if sircl else None,
                "datasets": (
                    ["commonsense"]
                    if dataset == "commonsense"
                    else ["gsm8k", "svamp", "gsm-hard", "asdiv"]
                ),
                "ddp_find_unused_parameters": not sircl,
            }
        )
    write(
        PLAN,
        {
            "created_at": now(),
            "tasks": tasks,
            "checkpoint_policy": "retain_all_epochs; report_best_and_final_separately",
            "concurrent_jobs": 4,
        },
    )


def verify_source():
    manifest = json.loads((STAGE / "code/source_manifest.json").read_text())
    for relative, expected in manifest.items():
        assert (
            hashlib.sha256((CODE / relative).read_bytes()).hexdigest() == expected
        ), relative


def environment():
    env = os.environ.copy()
    cache = (
        ROOT / "CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1"
    )
    env.update(
        HF_HOME=str(cache / "hf_home"),
        HF_DATASETS_CACHE=str(cache / "hf_datasets_cache"),
        CODI_GSM8K_AUG_CACHE_DIR=str(cache / "hf_datasets_cache"),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_XET="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="4",
        CODI_TOKENIZED_CACHE_DIR=str(STAGE / "cache/tokenized"),
    )
    return env


def train_command(task, smoke=False):
    name = task["id"] + "_" + task["method"] + ("_smoke" if smoke else "")
    run = STAGE / "runs" / task["id"]
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc_per_node=4",
        str(CODE / "train.py"),
    ]
    values = {
        "output_dir": run / ("smoke_outputs" if smoke else "outputs"),
        "expt_name": name,
        "logging_dir": run / ("smoke_tensorboard" if smoke else "tensorboard"),
        "logging_steps": 10,
        "model_name_or_path": task["model_path"],
        "data_name": task["data_name"],
        "seed": 11,
        "model_max_length": 512,
        "per_device_train_batch_size": task["per_gpu_batch"],
        "gradient_accumulation_steps": task["accumulation"],
        "num_train_epochs": task["epochs"],
        "learning_rate": task["learning_rate"],
        "max_grad_norm": 2.0,
        "use_lora": True,
        "lora_r": 128,
        "lora_alpha": 32,
        "save_strategy": "no" if smoke else "epoch",
        "save_total_limit": task["epochs"] + 1,
        "save_safetensors": False,
        "weight_decay": 0.1,
        "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine",
        "report_to": "tensorboard",
        "num_latent": 6,
        "logging_strategy": "steps",
        "use_prj": True,
        "prj_dim": task["projection_dimension"],
        "prj_dropout": 0.0,
        "distill_loss_div_std": True,
        "exp_mode": False,
        "exp_data_num": 200,
        "remove_eos": True,
        "distill_loss_factor": 20,
        "print_ref_model_stats": False,
        "max_token_num": 200,
        "use_decoder": False,
        "use_trajectory_consistency": task["method"] == "codi_sircl",
        "trajectory_loss_type": "sircl",
        "trajectory_space_type": "euclidean",
        "trajectory_loss_factor": task["lambda"],
        "trajectory_radius_threshold": task["radius"] or 2,
        "ddp_find_unused_parameters": task.get(
            "ddp_find_unused_parameters", task["method"] == "codi"
        ),
        "gradient_checkpointing": task.get("gradient_checkpointing", True),
        "dataloader_num_workers": 4,
        "dataloader_pin_memory": True,
        "dataloader_persistent_workers": True,
        "dataloader_prefetch_factor": 2,
        "run_test_on_save": False,
        "inf_latent_iterations": 6,
    }
    for key, value in values.items():
        command.extend(["--" + key, str(value)])
    command.extend(["--bf16", "--lora_init", "--do_train"])
    if smoke:
        command.extend(["--max_steps", "4", "--logging_steps", "1"])
    return command


def eval_command(task, checkpoint, output):
    command = [sys.executable, str(CODE / "test_multi_dataset.py")]
    values = {
        "model_name_or_path": task["model_path"],
        "ckpt_dir": checkpoint,
        "datasets": " ".join(task["datasets"]),
        "num_runs": 1,
        "result_dir": output,
        "save_latents": False,
        "seed": 11,
        "model_max_length": 512,
        "lora_r": 128,
        "lora_alpha": 32,
        "batch_size": 16,
        "greedy": True,
        "num_latent": 6,
        "use_prj": True,
        "prj_dim": task["projection_dimension"],
        "prj_no_ln": False,
        "prj_dropout": 0.0,
        "inf_latent_iterations": 6,
        "remove_eos": True,
        "use_lora": True,
        "use_decoder": False,
    }
    for key, value in values.items():
        command.extend(["--" + key, str(value)])
    return command + ["--bf16", "--lora_init"]


def execute(command, logfile, env):
    with logfile.open("a") as output:
        output.write(json.dumps({"started_at": now(), "command": command}) + "\n")
        output.flush()
        subprocess.run(
            command,
            cwd=CODE,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=True,
        )


def run(task, dry_run=False):
    verify_source()
    assert task["gpus"] * task["per_gpu_batch"] * task["accumulation"] == 128
    if dry_run:
        print(
            json.dumps(
                {
                    "task": task,
                    "smoke_command": train_command(task, True),
                    "train_command": train_command(task),
                    "evaluation_example": eval_command(
                        task, "CHECKPOINT", "RESULT_DIRECTORY"
                    ),
                },
                indent=2,
            )
        )
        return
    run_root = STAGE / "runs" / task["id"]
    run_root.mkdir(parents=True, exist_ok=True)
    lock = run_root / "started.json"
    with lock.open("x") as handle:
        json.dump(
            {
                "started_at": now(),
                "slurm_job": os.environ.get("SLURM_JOB_ID"),
                "task": task,
            },
            handle,
            indent=2,
        )
    status = {
        "task": task,
        "started_at": now(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
    }
    status_path = run_root / "status.json"
    write(run_root / "resolved_config.json", task)
    try:
        import torch

        assert torch.cuda.device_count() == 4, torch.cuda.device_count()
        write(
            run_root / "gpu_inventory.json",
            [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "memory_bytes": torch.cuda.get_device_properties(i).total_memory,
                }
                for i in range(4)
            ],
        )
        env = environment()
        if task.get("cuda_allocator_conf"):
            env["PYTORCH_CUDA_ALLOC_CONF"] = task["cuda_allocator_conf"]
            probe = subprocess.check_output(
                [
                    sys.executable,
                    "-c",
                    "import json,torch; print(json.dumps(torch.cuda.memory._snapshot()['allocator_settings']))",
                ],
                env=env,
                text=True,
            )
            allocator = json.loads(probe)
            assert allocator.get("expandable_segments") is True, allocator
            write(run_root / "allocator_config.json", allocator)
        visible = env.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
        assert len(visible) == 4, visible
        status.update(status="smoke_running")
        write(status_path, status)
        execute(train_command(task, True), run_root / "smoke.log", env)
        smoke_states = list((run_root / "smoke_outputs").rglob("trainer_state.json"))
        assert (
            smoke_states
            and max(json.loads(p.read_text())["global_step"] for p in smoke_states) == 4
        )
        smoke_state = json.loads(smoke_states[-1].read_text())
        assert all(
            math.isfinite(value)
            for row in smoke_state["log_history"]
            for value in row.values()
            if isinstance(value, (int, float))
        ), "Non-finite values in the smoke training history"
        write(
            run_root / "smoke_passed.json",
            {"completed_at": now(), "training_steps": 4, "gpus": 4},
        )
        status.update(status="training")
        write(status_path, status)
        devices = [
            str(getattr(torch.cuda.get_device_properties(i), "uuid", ""))
            for i in range(4)
        ]
        monitored_devices = (
            devices if all(d.startswith("GPU-") for d in devices) else visible
        )
        with GpuMonitor(run_root, monitored_devices):
            execute(train_command(task), run_root / "train.log", env)
        checkpoints = sorted(
            (run_root / "outputs").rglob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        assert len(checkpoints) == task["epochs"], [p.name for p in checkpoints]
        final = json.loads((checkpoints[-1] / "trainer_state.json").read_text())
        assert (
            math.isclose(final["epoch"], task["epochs"])
            and final["global_step"] == final["max_steps"]
        )
        assert all(
            math.isfinite(value)
            for row in final["log_history"]
            for value in row.values()
            if isinstance(value, (int, float))
        ), "Non-finite values in the formal training history"
        status.update(status="evaluating")
        write(status_path, status)

        def evaluate_lane(lane):
            lane_env = env.copy()
            lane_env["CUDA_VISIBLE_DEVICES"] = visible[lane]
            result = []
            for checkpoint in checkpoints[lane::4]:
                destination = run_root / "evaluation" / checkpoint.name
                execute(
                    eval_command(task, checkpoint, destination),
                    run_root / f"eval_gpu{lane}.log",
                    lane_env,
                )
                with (destination / "summary/all_results.csv").open() as handle:
                    rows = list(csv.DictReader(handle))
                assert {r["dataset"] for r in rows} == set(task["datasets"])
                for row in rows:
                    assert math.isclose(
                        float(row["accuracy"]),
                        int(row["correct"]) / int(row["total_samples"]),
                        abs_tol=1e-12,
                    )
                    row["checkpoint"] = checkpoint.name
                result.extend(rows)
            return result

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [
                row for lane in pool.map(evaluate_lane, range(4)) for row in lane
            ]
        primary = "commonsense" if task["data_name"] == "commonsense" else "gsm8k"
        best = max(
            (r for r in results if r["dataset"] == primary),
            key=lambda r: float(r["accuracy"]),
        )
        summary = {
            "completed_at": now(),
            "task": task,
            "selection_dataset": primary,
            "best_checkpoint": best["checkpoint"],
            "final_checkpoint": checkpoints[-1].name,
            "best_checkpoint_results": [
                r for r in results if r["checkpoint"] == best["checkpoint"]
            ],
            "final_checkpoint_results": [
                r for r in results if r["checkpoint"] == checkpoints[-1].name
            ],
        }
        write(run_root / "summary.json", summary)
        with (run_root / "all_checkpoint_results.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        status.update(status="completed", completed_at=now())
        write(status_path, status)
    except BaseException as error:
        status.update(
            failed_phase=status.get("status"),
            status="failed",
            failed_at=now(),
            error=repr(error),
        )
        write(status_path, status)
        raise


def run_with_oom_fallback(task, dry_run=False):
    """Try the requested batch; retry once only after a logged training CUDA OOM."""
    try:
        run(task, dry_run)
    except subprocess.CalledProcessError:
        fallback = task.get("oom_fallback_per_gpu_batch")
        if not fallback or fallback >= task["per_gpu_batch"]:
            raise
        run_root = STAGE / "runs" / task["id"]
        status = json.loads((run_root / "status.json").read_text())
        if status.get("failed_phase") not in {"smoke_running", "training"}:
            raise
        evidence = ""
        for name in ["smoke.log", "train.log"]:
            path = run_root / name
            if path.exists():
                with path.open("rb") as handle:
                    handle.seek(max(0, path.stat().st_size - 131072))
                    evidence += handle.read().decode(errors="replace")
        if not re.search(
            r"CUDA out of memory|CUDA error: out of memory|torch\.OutOfMemoryError",
            evidence,
        ):
            raise
        assert task["global_batch"] % (task["gpus"] * fallback) == 0
        archived = (
            STAGE / "profile_trials" / (task["id"] + "_oom_" + now().replace(":", ""))
        )
        archived.parent.mkdir(exist_ok=True)
        shutil.move(str(run_root), str(archived))
        task = {
            **task,
            "per_gpu_batch": fallback,
            "accumulation": task["global_batch"] // (task["gpus"] * fallback),
            "fallback_reason": "Actual CUDA OOM in training; previous attempt retained at "
            + str(archived),
        }
        with (STAGE / "plan.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            plan = json.loads(PLAN.read_text())
            plan["tasks"] = [
                task if row["id"] == task["id"] else row for row in plan["tasks"]
            ]
            write(PLAN, plan)
        print(json.dumps({"oom_fallback": task}), flush=True)
        run(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--qwen-path")
    parser.add_argument("--llama-path")
    parser.add_argument("--task", type=int, choices=range(6))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        if not args.qwen_path or not args.llama_path:
            parser.error("--prepare requires both model paths")
        prepare(args.qwen_path, args.llama_path)
    elif args.task is not None:
        run_with_oom_fallback(
            json.loads(PLAN.read_text())["tasks"][args.task], args.dry_run
        )
    else:
        parser.error("Use --prepare or --task")


if __name__ == "__main__":
    main()
