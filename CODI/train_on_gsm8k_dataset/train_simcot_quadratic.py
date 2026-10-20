"""Run the requested LLaMA-1B SIM-CoT Quadratic Center ablation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

import train_codi_t6_hpc3 as runtime


ROOT = Path(os.environ.get("CODI_PROJECT_ROOT", Path.cwd())).resolve()
TAG = os.environ.get(
    "SIMCOT_QUADRATIC_STAGE_TAG", "llama1b_simcot_quadratic_t6_s22_10ep_20261020_v1"
)
if Path(TAG).name != TAG or not (ROOT / "CODI/train.py").is_file():
    raise ValueError("Use a simple stage tag and run from the repository root")
STAGE = ROOT / "CODI_rebuttal_runs/rebuttal_20260325" / TAG
BASE_TRAIN_COMMAND = runtime.train_command
BASE_EVAL_COMMAND = runtime.eval_command


def replace_option(command, name, value):
    option = "--" + name
    assert command.count(option) == 1, option
    command[command.index(option) + 1] = str(value)


def train_command(task, smoke=False):
    command = BASE_TRAIN_COMMAND(task, smoke)
    for name, value in {
        "seed": task["seed"],
        "use_decoder": True,
        "use_trajectory_consistency": True,
        "trajectory_loss_type": "quadratic_center",
    }.items():
        replace_option(command, name, value)
    return command


def eval_command(task, checkpoint, output):
    command = BASE_EVAL_COMMAND(task, checkpoint, output)
    replace_option(command, "seed", task["seed"])
    replace_option(command, "use_decoder", True)
    return command


def bind():
    runtime.ROOT = ROOT
    runtime.STAGE = STAGE
    runtime.CODE = STAGE / "code/CODI"
    runtime.PLAN = STAGE / "plan.json"
    runtime.train_command = train_command
    runtime.eval_command = eval_command


def prepare(model_path):
    if STAGE.exists():
        raise FileExistsError(STAGE)
    model = Path(model_path).resolve()
    config = json.loads((model / "config.json").read_text())
    assert config["model_type"] == "llama" and config["hidden_size"] == 2048
    assert any(model.glob("*.safetensors")) or any(model.glob("*.bin"))
    sources = [ROOT / "CODI/train.py", ROOT / "CODI/test_multi_dataset.py"]
    sources += sorted((ROOT / "CODI/src").glob("*.py"))
    originals = {}
    for source in sources:
        relative = source.relative_to(ROOT / "CODI")
        target = STAGE / "code/CODI" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        originals[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    train = STAGE / "code/CODI/train.py"
    source = train.read_text()
    seed_line = "    transformers.set_seed(training_args.seed)\n"
    model_line = "    model = CODI(model_args, training_args, lora_config)\n"
    assert source.count(seed_line) == source.count(model_line) == 1
    assert source.index(seed_line) < source.index(model_line)
    train.write_text(
        source.replace(
            model_line,
            model_line
            + "    assert model_args.use_decoder\n"
            + "    assert model.use_trajectory_consistency\n"
            + "    assert model.trajectory_loss_type == 'quadratic_center'\n"
            + "    assert type(model.trajectory_consistency_loss).__name__ == 'QuadraticCenterLoss'\n"
            + "    print('SIM-CoT decoder=True; QuadraticCenterLoss active; lambda=' + str(model.trajectory_loss_factor), flush=True)\n"
            + "    from record_codi_initialization import record_initialization\n"
            + "    record_initialization(model, training_args)\n",
        )
    )
    shutil.copy2(
        Path(__file__).with_name("record_codi_initialization.py"),
        STAGE / "code/CODI/record_codi_initialization.py",
    )
    svamp = ROOT / "CODI/local_datasets/svamp/eval_42.json"
    asset = STAGE / "code/CODI/local_datasets/svamp/eval_42.json"
    asset.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(svamp, asset)
    runtime.write(
        STAGE / "code/source_manifest.json",
        {
            str(p.relative_to(STAGE / "code/CODI")): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in [*(STAGE / "code/CODI").rglob("*.py"), asset]
        },
    )
    runtime.write(
        STAGE / "code/provenance.json",
        {
            "original_source_hashes": originals,
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "changes": "Snapshot-only active-loss assertions and initialization fingerprints; existing quadratic loss is unchanged.",
        },
    )
    launcher = STAGE / "launcher"
    launcher.mkdir()
    for name in [
        Path(__file__).name,
        "train_codi_t6_hpc3.py",
        "codi_gpu_monitor.py",
    ]:
        shutil.copy2(Path(__file__).with_name(name), launcher / name)
    runtime.write(
        launcher / "manifest.json",
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in launcher.glob("*.py")
        },
    )
    cache = STAGE / "cache/tokenized"
    cache.mkdir(parents=True)
    shared_cache = (
        ROOT
        / "CODI_rebuttal_runs/rebuttal_20260325"
        / "multimodel_gsm8k_math500_aime_v1/cache/tokenized"
    )
    for source in shared_cache.glob("icot_*.pt"):
        (cache / source.name).symlink_to(source.resolve())
    task = {
        "id": "simcot_quadratic_s22",
        "model": "llama1b",
        "model_path": str(model),
        "data_name": "icot",
        "method": "simcot_quadratic",
        "seed": 22,
        "tokens": 6,
        "epochs": 10,
        "gpus": 4,
        "per_gpu_batch": 32,
        "accumulation": 1,
        "global_batch": 128,
        "learning_rate": 0.0008,
        "projection_dimension": 2048,
        "lambda": 0.1,
        "radius": None,
        "use_decoder": True,
        "use_trajectory_consistency": True,
        "trajectory_loss_type": "quadratic_center",
        "ddp_find_unused_parameters": True,
        "gradient_checkpointing": False,
        "cuda_allocator_conf": "expandable_segments:True",
        "datasets": ["gsm8k", "svamp", "gsm-hard", "asdiv"],
    }
    runtime.write(
        STAGE / "plan.json",
        {
            "created_at": runtime.now(),
            "tasks": [task],
            "scope": "One SIM-CoT + Quadratic Center run; user changed the budget to 10 epochs.",
            "historical_reference": "CODI Quadratic Center: LLaMA-1B/GSM8K/T6/seed22/lr8e-4/lambda0.1; old 12-epoch results are not a matched-budget comparison.",
            "initialization": "Seed before construction; every rank in smoke and formal must match.",
            "checkpoint_policy": "Save and evaluate all 10 epochs; primary result is epoch10; best is diagnostic only.",
            "radius_policy": "Quadratic Center has no radius threshold; the unused shared CLI radius argument does not affect this loss.",
        },
    )
    print(json.dumps({"stage": str(STAGE), "task": task}))


def verify_launchers():
    for name, expected in json.loads(
        (STAGE / "launcher/manifest.json").read_text()
    ).items():
        assert (
            hashlib.sha256((STAGE / "launcher" / name).read_bytes()).hexdigest()
            == expected
        )


def run(dry_run):
    verify_launchers()
    task = json.loads((STAGE / "plan.json").read_text())["tasks"][0]
    if not dry_run:
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        assert len(devices) == len(set(devices)) == 4
        query = [
            "nvidia-smi",
            "--id=" + ",".join(devices),
            "--format=csv,noheader,nounits",
        ]
        memory = subprocess.check_output(query + ["--query-gpu=memory.used"], text=True)
        processes = subprocess.check_output(
            query + ["--query-compute-apps=pid"], text=True
        )
        assert max(int(x) for x in memory.splitlines()) < 512 and not processes.strip()
        runtime.write(
            STAGE / "runtime_target.json",
            {"hostname": socket.gethostname(), "pid": os.getpid(), "devices": devices},
        )
    os.environ["CODI_INIT_AUDIT_DIR"] = str(
        STAGE / "runs" / task["id"] / "initialization"
    )
    os.environ["CODI_INIT_REFERENCE_FILE"] = str(
        STAGE / "initialization_reference.json"
    )
    runtime.run(task, dry_run)


def watch():
    task = json.loads((STAGE / "plan.json").read_text())["tasks"][0]
    run_root = STAGE / "runs" / task["id"]
    monitor = STAGE / "monitor"
    runtime.write(
        monitor / "handle.json",
        {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "interval_seconds": 1800,
        },
    )
    while True:
        report = {"checked_at": runtime.now(), "task": task}
        for name in ["status", "resource_usage", "summary"]:
            path = run_root / f"{name}.json"
            if path.exists():
                report[name] = json.loads(path.read_text())
        runtime.write(monitor / "progress.json", report)
        status = report.get("status", {}).get("status", "not_started")
        (monitor / "STATUS.md").write_text(
            "# SIM-CoT + Quadratic Center\n\n"
            f"Checked: {report['checked_at']}\n\n"
            f"State: {status}; LLaMA-1B / GSM8K / T6 / seed22 / 10 epochs / 4 GPUs.\n"
        )
        with (monitor / "events.jsonl").open("a") as handle:
            handle.write(json.dumps(report) + "\n")
        if status in {"completed", "failed"}:
            return
        time.sleep(1800)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--watch", action="store_true")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    bind()
    if args.prepare:
        if args.model_path is None:
            parser.error("--prepare requires --model-path")
        prepare(args.model_path)
    elif args.watch:
        watch()
    else:
        run(args.dry_run)


if __name__ == "__main__":
    main()
