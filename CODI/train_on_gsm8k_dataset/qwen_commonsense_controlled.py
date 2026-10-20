"""Run a bounded, paired Qwen0.6B CommonsenseQA optimization comparison."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import train_codi_t6_hpc3 as runtime


ROOT = Path(os.environ.get("CODI_PROJECT_ROOT", Path.cwd())).resolve()
if not (ROOT / "CODI/train.py").is_file():
    raise RuntimeError("Run from the repository root or set CODI_PROJECT_ROOT")
BASE = ROOT / "CODI_rebuttal_runs/rebuttal_20260325"
TAG = os.environ.get("QWEN_CQA_STAGE_TAG", "qwen06b_commonsense_controlled_20261020_v1")
assert Path(TAG).name == TAG
STAGE = BASE / TAG


def bind():
    runtime.ROOT = ROOT
    runtime.STAGE = STAGE
    runtime.CODE = STAGE / "code/CODI"
    runtime.PLAN = STAGE / "plan.json"


def prepare(source_stage, model_path):
    if (STAGE / "plan.json").exists():
        raise FileExistsError(STAGE / "plan.json")
    source_stage = Path(source_stage).resolve()
    model = Path(model_path).resolve()
    config = json.loads((model / "config.json").read_text())
    assert config["model_type"] == "qwen3" and config["hidden_size"] == 1024
    source_manifest = json.loads(
        (source_stage / "code/source_manifest.json").read_text()
    )
    manifest = {}
    for relative, expected in source_manifest.items():
        source = source_stage / "code/CODI" / relative
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
        target = STAGE / "code/CODI" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    train = STAGE / "code/CODI/train.py"
    text = train.read_text()
    parser_line = (
        "    model_args, data_args, training_args = "
        "parser.parse_args_into_dataclasses()\n"
    )
    model_line = "    model = CODI(model_args, training_args, lora_config)\n"
    assert text.count(parser_line) == text.count(model_line) == 1
    text = text.replace(
        parser_line,
        parser_line + "    transformers.set_seed(training_args.seed)\n",
    ).replace(
        model_line,
        model_line
        + "    from record_codi_initialization import record_initialization\n"
        + "    record_initialization(model, training_args)\n",
    )
    train.write_text(text)
    shutil.copy2(
        Path(__file__).with_name("record_codi_initialization.py"),
        STAGE / "code/CODI/record_codi_initialization.py",
    )
    for path in (STAGE / "code/CODI").rglob("*.py"):
        manifest[str(path.relative_to(STAGE / "code/CODI"))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    runtime.write(STAGE / "code/source_manifest.json", manifest)
    runtime.write(
        STAGE / "code/provenance.json",
        {
            "source_stage": str(source_stage),
            "original_source_manifest": source_manifest,
            "change": "Seed before model construction and verify complete trainable/special-token initialization; loss and mask behavior unchanged",
        },
    )
    launcher = STAGE / "launcher"
    launcher.mkdir(exist_ok=True)
    for name in [
        Path(__file__).name,
        "train_codi_t6_hpc3.py",
        "codi_gpu_monitor.py",
        "container_codi_t6.py",
    ]:
        shutil.copy2(Path(__file__).with_name(name), launcher / name)
    core = launcher / "train_codi_t6_hpc3.py"
    core_text = core.read_text()
    invariant = (
        '    assert task["gpus"] * task["per_gpu_batch"] * task["accumulation"] == 128'
    )
    assert core_text.count(invariant) == 1
    core.write_text(
        core_text.replace(
            invariant,
            '    assert task["gpus"] * task["per_gpu_batch"] * task["accumulation"] == task["global_batch"]',
        )
    )
    runtime.write(
        launcher / "manifest.json",
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in launcher.glob("*.py")
        },
    )
    cache = STAGE / "cache/tokenized"
    cache.mkdir(parents=True, exist_ok=True)
    for path in (source_stage / "cache/tokenized").glob("commonsense_*.pt"):
        (cache / path.name).symlink_to(path.resolve())
    # Start with matched baseline, historical CODI weight, and current weight.
    recipes = [
        (3e-4, 128, 0.0, 2),
        (3e-4, 128, 0.05, 2),
        (3e-4, 128, 0.1, 2),
    ]
    for global_batch in [128, 384]:
        for learning_rate in [1e-4, 2e-4, 3e-4]:
            for weight in [0.0, 0.05]:
                recipe = (learning_rate, global_batch, weight, 2)
                if recipe not in recipes:
                    recipes.append(recipe)
    recipes.append((3e-4, 384, 0.05, 6))
    tasks = []
    for index, (lr, batch, weight, radius) in enumerate(recipes, 1):
        tasks.append(
            {
                "id": f"Q{index:02d}",
                "model": "qwen06b",
                "model_path": str(model),
                "data_name": "commonsense",
                "method": "codi_sircl" if weight else "codi",
                "seed": 11,
                "tokens": 6,
                "epochs": 15,
                "gpus": 4,
                "per_gpu_batch": 32,
                "accumulation": batch // 128,
                "global_batch": batch,
                "learning_rate": lr,
                "projection_dimension": 1024,
                "lambda": weight,
                "radius": radius,
                "datasets": ["commonsense"],
                "ddp_find_unused_parameters": not bool(weight),
                "gradient_checkpointing": False,
                "cuda_allocator_conf": "expandable_segments:True",
            }
        )
    runtime.write(
        STAGE / "plan.json",
        {
            "created_at": runtime.now(),
            "tasks": tasks,
            "max_trials": len(tasks),
            "automatic_extension": False,
            "checkpoint_policy": "Retain/evaluate every epoch; compare final epoch15 and validation-best separately",
            "initialization_policy": "Seed11 before model/LoRA/projector construction; all ranks and trials must match common SHA256 reference",
            "design": "Paired CODI/SIRCL lambda0.05 over LR1e-4/2e-4/3e-4 and globalbatch128/384; currentlambda0.1 control and one R6 transfer probe",
            "interpretation": "Controlled hyperparameter search on validation, not held-out confirmation; historical GSM8K settings guide candidates but do not prescribe CommonsenseQA",
        },
    )
    print(json.dumps({"stage": str(STAGE), "trials": len(tasks)}))


def verify_launchers():
    manifest = json.loads((STAGE / "launcher/manifest.json").read_text())
    for name, expected in manifest.items():
        assert (
            hashlib.sha256((STAGE / "launcher" / name).read_bytes()).hexdigest()
            == expected
        ), name


def run_task(index, dry_run):
    verify_launchers()
    tasks = json.loads((STAGE / "plan.json").read_text())["tasks"]
    task = tasks[index]
    os.environ["CODI_INIT_AUDIT_DIR"] = str(
        STAGE / "runs" / task["id"] / "initialization"
    )
    os.environ["CODI_INIT_REFERENCE_FILE"] = str(
        STAGE / "initialization_reference.json"
    )
    runtime.run(task, dry_run)


def idle(devices):
    command = ["nvidia-smi", "--id=" + devices, "--format=csv,noheader,nounits"]
    memory = subprocess.check_output(command + ["--query-gpu=memory.used"], text=True)
    processes = subprocess.check_output(
        command + ["--query-compute-apps=pid"], text=True
    )
    values = [int(x) for x in memory.splitlines()]
    return len(values) == 4 and max(values) < 512 and not processes.strip()


def worker(name, devices):
    if len(devices.split(",")) != 4:
        raise ValueError("Each training worker requires exactly four GPUs")
    handle_path = STAGE / "workers" / f"{name}.json"
    if handle_path.exists():
        raise FileExistsError(handle_path)
    state = {
        "name": name,
        "container": os.environ.get("CODI_CONTAINER_NAME", name),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "devices": devices,
        "status": "waiting",
        "started_at": runtime.now(),
    }
    while True:
        state["heartbeat"] = runtime.now()
        runtime.write(handle_path, state)
        if not idle(devices):
            time.sleep(15)
            continue
        with (STAGE / "claims.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (STAGE / "STOP_ON_FAILURE.json").exists():
                state.update(status="stopped_after_failure", ended_at=runtime.now())
                runtime.write(handle_path, state)
                return
            tasks = json.loads((STAGE / "plan.json").read_text())["tasks"]
            pending = [
                (i, t)
                for i, t in enumerate(tasks)
                if not (STAGE / "claims" / f"{t['id']}.json").exists()
            ]
            if not pending:
                state.update(status="finished", ended_at=runtime.now())
                runtime.write(handle_path, state)
                return
            index, task = pending[0]
            claim = {
                "task": task["id"],
                "worker": name,
                "container": state["container"],
                "worker_pid": os.getpid(),
                "hostname": socket.gethostname(),
                "devices": devices,
                "status": "running",
                "started_at": runtime.now(),
            }
            claim_path = STAGE / "claims" / f"{task['id']}.json"
            runtime.write(claim_path, claim)
        environment = os.environ.copy()
        environment.update(
            CUDA_VISIBLE_DEVICES=devices,
            CODI_PROJECT_ROOT=str(ROOT),
            QWEN_CQA_STAGE_TAG=TAG,
            PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="4",
        )
        log_path = STAGE / "logs" / f"{task['id']}.log"
        log_path.parent.mkdir(exist_ok=True)
        with log_path.open("x") as log:
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__)), "--task", str(index)],
                cwd=ROOT,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        state.update(status="running", task=task["id"], child_pid=child.pid)
        claim["child_pid"] = child.pid
        while child.poll() is None:
            state["heartbeat"] = runtime.now()
            runtime.write(handle_path, state)
            runtime.write(claim_path, claim)
            time.sleep(15)
        claim.update(
            status="completed" if child.returncode == 0 else "failed",
            exit_code=child.returncode,
            ended_at=runtime.now(),
        )
        runtime.write(claim_path, claim)
        if child.returncode != 0:
            runtime.write(
                STAGE / "STOP_ON_FAILURE.json",
                {
                    "task": task["id"],
                    "exit_code": child.returncode,
                    "at": runtime.now(),
                },
            )
            state.update(status="failed", ended_at=runtime.now())
            runtime.write(handle_path, state)
            return
        state.update(status="waiting", task=None, child_pid=None)


def watch(once):
    import container_codi_t6 as collector

    runtime.write(
        STAGE / "monitor/handle.json",
        {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "started_at": runtime.now(),
            "interval_seconds": 1800,
            "sleep_command": ["sleep", "1800"],
        },
    )
    while True:
        terminal = collector.snapshot()
        snapshot = json.loads((STAGE / "monitor/progress.json").read_text())
        rows = snapshot["tasks"]
        event = {
            "checked_at": snapshot["checked_at"],
            "completed": sum(r["claim"]["status"] == "completed" for r in rows),
            "failed": [
                r["task"]["id"] for r in rows if r["claim"]["status"] == "failed"
            ],
            "total": len(rows),
            "all_completed": all(r["claim"]["status"] == "completed" for r in rows),
        }
        with (STAGE / "monitor/events.jsonl").open("a") as handle:
            handle.write(json.dumps(event) + "\n")
        if terminal or once:
            return
        subprocess.run(["sleep", "1800"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--source-stage")
    parser.add_argument("--model-path")
    parser.add_argument("--task", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker")
    parser.add_argument("--devices")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    bind()
    if args.prepare:
        if not args.source_stage or not args.model_path:
            parser.error("--prepare requires --source-stage and --model-path")
        prepare(args.source_stage, args.model_path)
    elif args.task is not None:
        run_task(args.task, args.dry_run)
    elif args.worker:
        if not args.devices:
            parser.error("--worker requires --devices")
        worker(args.worker, args.devices)
    elif args.watch or args.once:
        watch(args.once)
    else:
        parser.error("Use --prepare, --task, or --worker")


if __name__ == "__main__":
    main()
