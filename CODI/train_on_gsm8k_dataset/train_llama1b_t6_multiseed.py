"""Run the fixed-budget LLaMA-1B T6 comparison with two independent seeds."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import train_codi_t6_hpc3 as runtime


ROOT = Path(
    os.environ.get("CODI_PROJECT_ROOT", Path(__file__).resolve().parents[2])
).resolve()
TAG = os.environ.get(
    "LLAMA1B_T6_STAGE_TAG", "llama1b_gsm8k_t6_12ep_two_seeds_20261020_v1"
)
assert Path(TAG).name == TAG
STAGE = ROOT / "CODI_rebuttal_runs/rebuttal_20260325" / TAG
SEEDS = (456156, 7861)
METHODS = ("codi", "codi_sircl", "simcot", "simcot_sircl")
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
        "use_decoder": task["use_decoder"],
        "use_trajectory_consistency": task["sircl"],
    }.items():
        replace_option(command, name, value)
    return command


def eval_command(task, checkpoint, output):
    command = BASE_EVAL_COMMAND(task, checkpoint, output)
    replace_option(command, "seed", task["seed"])
    replace_option(command, "use_decoder", task["use_decoder"])
    return command


def bind():
    runtime.ROOT = ROOT
    runtime.STAGE = STAGE
    runtime.CODE = STAGE / "code/CODI"
    runtime.PLAN = STAGE / "plan.json"
    runtime.train_command = train_command
    runtime.eval_command = eval_command


def prepare(model_path, source_stage=None):
    if (STAGE / "plan.json").exists():
        raise FileExistsError(STAGE / "plan.json")
    model = Path(model_path).resolve()
    config = json.loads((model / "config.json").read_text())
    assert config["hidden_size"] == 2048, config
    assert any(model.glob("*.safetensors")) or any(model.glob("*.bin")), model
    source_root = ROOT / "CODI"
    if source_stage is not None:
        source_stage = Path(source_stage).resolve()
        source_root = source_stage / "code/CODI"
        original_manifest = json.loads(
            (source_stage / "code/source_manifest.json").read_text()
        )
        sources = [source_root / name for name in original_manifest]
        for source in sources:
            relative = str(source.relative_to(source_root))
            assert (
                hashlib.sha256(source.read_bytes()).hexdigest()
                == original_manifest[relative]
            )
    else:
        sources = [source_root / "train.py", source_root / "test_multi_dataset.py"]
        sources += sorted((source_root / "src").glob("*.py"))
    manifest = {}
    for source in sources:
        relative = source.relative_to(source_root)
        target = STAGE / "code/CODI" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest[str(relative)] = hashlib.sha256(target.read_bytes()).hexdigest()
    train = STAGE / "code/CODI/train.py"
    source = train.read_text()
    original_training_sha256 = hashlib.sha256(source.encode()).hexdigest()
    seed_line = "    transformers.set_seed(training_args.seed)\n"
    model_line = "    model = CODI(model_args, training_args, lora_config)\n"
    if seed_line not in source:
        parser_line = (
            "    model_args, data_args, training_args = "
            "parser.parse_args_into_dataclasses()\n"
        )
        assert source.count(parser_line) == 1
        source = source.replace(parser_line, parser_line + seed_line)
    assert source.count(seed_line) == source.count(model_line) == 1
    assert source.index(seed_line) < source.index(model_line)
    assert "from record_codi_initialization import" not in source
    train.write_text(
        source.replace(
            model_line,
            model_line
            + "    from record_codi_initialization import record_initialization\n"
            + "    record_initialization(model, training_args)\n",
        )
    )
    audit_helper = STAGE / "code/CODI/record_codi_initialization.py"
    shutil.copy2(Path(__file__).with_name(audit_helper.name), audit_helper)
    for path in [train, audit_helper]:
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    # The evaluator resolves SVAMP relative to its isolated working directory.
    svamp = ROOT / "CODI/local_datasets/svamp/eval_42.json"
    asset = STAGE / "code/CODI/local_datasets/svamp/eval_42.json"
    asset.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(svamp, asset)
    manifest[str(asset.relative_to(STAGE / "code/CODI"))] = hashlib.sha256(
        asset.read_bytes()
    ).hexdigest()
    runtime.write(STAGE / "code/source_manifest.json", manifest)
    runtime.write(
        STAGE / "code/initialization_policy.json",
        {
            "seed_before_model_construction": True,
            "base_training_source_sha256": original_training_sha256,
            "source_stage": str(source_stage) if source_stage else None,
            "reference_scope": "Same seed and method family: baseline and SIRCL share full trainable and special-token fingerprints",
            "verification_scope": "Every rank, smoke and formal initialization",
        },
    )
    launcher_manifest = {}
    for name in [
        Path(__file__).name,
        "train_codi_t6_hpc3.py",
        "codi_gpu_monitor.py",
    ]:
        target = STAGE / "launcher" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).with_name(name), target)
        launcher_manifest[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    runtime.write(STAGE / "launcher/manifest.json", launcher_manifest)

    # Preserve the cache key's model path; seed does not enter tokenization.
    shared_cache = (
        ROOT
        / "CODI_rebuttal_runs/rebuttal_20260325"
        / "multimodel_gsm8k_math500_aime_v1/cache/tokenized"
    )
    tokenized = STAGE / "cache/tokenized"
    tokenized.mkdir(parents=True, exist_ok=True)
    for source in shared_cache.glob("icot_*.pt"):
        (tokenized / source.name).symlink_to(source.resolve())

    tasks = []
    for seed in SEEDS:
        for method in METHODS:
            sircl = method.endswith("_sircl")
            tasks.append(
                {
                    "id": f"{method}_s{seed}",
                    "model": "llama1b",
                    "model_path": str(model),
                    "data_name": "icot",
                    "method": method,
                    "seed": seed,
                    "tokens": 6,
                    "epochs": 12,
                    "gpus": 4,
                    "cpus": 32,
                    "per_gpu_batch": 32,
                    "accumulation": 1,
                    "global_batch": 128,
                    "learning_rate": 0.0008,
                    "projection_dimension": config["hidden_size"],
                    "lambda": 0.1 if sircl else 0.0,
                    "radius": 2,
                    "sircl": sircl,
                    "use_decoder": method.startswith("simcot"),
                    "ddp_find_unused_parameters": method.startswith("simcot"),
                    "gradient_checkpointing": False,
                    "verify_initialization": True,
                    "cuda_allocator_conf": "expandable_segments:True",
                    "datasets": ["gsm8k", "svamp", "gsm-hard", "asdiv"],
                }
            )
    runtime.write(
        STAGE / "plan.json",
        {
            "created_at": runtime.now(),
            "tasks": tasks,
            "seeds": SEEDS,
            "concurrent_jobs": 4,
            "checkpoint_policy": "retain_all_epochs; primary=fixed_final_epoch_12; best=diagnostic_only",
            "scope": "LLaMA-3.2-1B-Instruct / GSM8K-Aug / six latent tokens / four methods / two new seeds",
            "historical_comparison": "A fresh matched 12-epoch comparison; do not pool with historical unequal-budget runs or old seeds",
            "automatic_seed_extension": False,
            "initialization_policy": "Seed before model construction; verify all ranks against the common per-seed/per-family initialization fingerprint",
            "oom_policy": "stop and preserve artifacts; no automatic per-seed batch changes",
        },
    )
    print(json.dumps({"stage": str(STAGE), "tasks": len(tasks), "seeds": SEEDS}))


def verify_launchers():
    directory = STAGE / "launcher"
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, expected in manifest.items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected


def configure_initialization_audit(task):
    if not task.get("verify_initialization", False):
        return
    family = "simcot" if task["use_decoder"] else "codi"
    os.environ["CODI_INIT_AUDIT_DIR"] = str(
        STAGE / "runs" / task["id"] / "initialization"
    )
    os.environ["CODI_INIT_REFERENCE_FILE"] = str(
        STAGE / "initialization" / f"{family}_seed{task['seed']}.json"
    )


def snapshot():
    plan = json.loads((STAGE / "plan.json").read_text())
    submission = json.loads((STAGE / "submission.json").read_text())
    array_ids = submission.get("array_job_ids") or [submission["array_job_id"]]
    query_ids = ",".join(array_ids)
    jobs_by_task = {job["task_id"]: job["job_id"] for job in submission["jobs"]}
    queue = subprocess.run(
        ["squeue", "--array", "-h", "-j", query_ids, "-o", "%i|%T|%M|%R"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    accounting = subprocess.run(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-j",
            query_ids,
            "--format=JobID,State,Elapsed,ExitCode",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    live = {line.split("|", 1)[0]: line.split("|")[1:] for line in queue.splitlines()}
    history = {
        line.split("|", 1)[0]: line.split("|")[1:]
        for line in accounting.splitlines()
        if "|" in line
    }
    rows = []
    for task in plan["tasks"]:
        directory = STAGE / "runs" / task["id"]
        status_path = directory / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        usage_path = directory / "resource_usage.json"
        usage = json.loads(usage_path.read_text()) if usage_path.exists() else {}
        job_id = jobs_by_task[task["id"]]
        scheduler = live.get(job_id, history.get(job_id, ["UNKNOWN"]))
        rows.append(
            {
                "task_id": task["id"],
                "method": task["method"],
                "seed": task["seed"],
                "job_id": job_id,
                "scheduler": scheduler,
                "runtime": status,
                "resources": usage,
                "summary_present": (directory / "summary.json").exists(),
            }
        )
    complete = all(
        row["runtime"].get("status") == "completed"
        and row["scheduler"][0] == "COMPLETED"
        and row["scheduler"][-1] == "0:0"
        and row["summary_present"]
        for row in rows
    )
    report = {
        "checked_at": runtime.now(),
        "jobs": rows,
        "counts": dict(Counter(row["scheduler"][0] for row in rows)),
        "queue": queue,
        "accounting": accounting,
        "all_completed": complete,
        "failures": [
            row["task_id"]
            for row in rows
            if row["runtime"].get("status") == "failed"
            or row["scheduler"][0]
            in {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"}
        ],
    }
    runtime.write(STAGE / "monitor/progress.json", report)
    lines = [
        "# LLaMA-1B GSM8K T6 two-seed comparison",
        "",
        f"Checked: {report['checked_at']}",
        "",
        "Each run: 4 GPU, 12 epoch, global batch 128. Primary score: final epoch 12.",
        "",
        "| Task | Seed | Job | Scheduler | Phase |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['seed']} | {row['job_id']} | {row['scheduler'][0]} | {row['runtime'].get('status', 'not_started')} |"
        )
    (STAGE / "monitor/STATUS.md").write_text("\n".join(lines) + "\n")
    with (STAGE / "monitor/events.jsonl").open("a") as handle:
        handle.write(
            json.dumps(
                {
                    k: report[k]
                    for k in ["checked_at", "counts", "all_completed", "failures"]
                }
            )
            + "\n"
        )
    print(
        json.dumps(
            {
                k: report[k]
                for k in ["checked_at", "counts", "all_completed", "failures"]
            }
        ),
        flush=True,
    )
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--model-path")
    parser.add_argument("--source-stage", type=Path)
    parser.add_argument("--task", type=int, choices=range(8))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    bind()
    if args.prepare:
        if not args.model_path:
            parser.error("--prepare requires --model-path")
        prepare(args.model_path, args.source_stage)
    elif args.watch:
        runtime.write(
            STAGE / "monitor/handle.json",
            {
                "pid": os.getpid(),
                "started_at": runtime.now(),
                "interval_seconds": 1800,
                "sleep_command": ["sleep", "1800"],
                "scope": json.loads((STAGE / "submission.json").read_text()),
            },
        )
        while not snapshot() and not args.once:
            subprocess.run(["sleep", "1800"], check=True)
    elif args.task is not None:
        verify_launchers()
        task = json.loads((STAGE / "plan.json").read_text())["tasks"][args.task]
        configure_initialization_audit(task)
        if not args.dry_run:
            assert os.environ.get(
                "SLURM_JOB_ID"
            ), "GPU work requires a Slurm allocation"
        runtime.run(task, args.dry_run)
    else:
        parser.error("Use --prepare, --task, or --watch")


if __name__ == "__main__":
    main()
