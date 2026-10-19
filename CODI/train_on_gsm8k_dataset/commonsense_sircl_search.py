"""Bounded CommonsenseQA lambda/radius search with fixed final-epoch evaluation."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time

import commonsense_codi_sircl_lambda01 as reference
from seed_statistics import summarize_seed_results


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
STAGE = (
    ROOT
    / "CODI_rebuttal_runs/rebuttal_20260325/commonsense_radius_search_15ep_20261018_v1"
)
PLAN = STAGE / "search_plan.json"
TERMINAL = {"completed", "failed"}


def now():
    return reference.runtime.now()


def write(path, value):
    reference.runtime.write_json(path, value)


@contextmanager
def locked():
    STAGE.mkdir(parents=True, exist_ok=True)
    with (STAGE / "search.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def number(value):
    return format(float(value), ".6g")


def make_trial(method, tokens, weight, radius, phase, index, seed=11):
    label = f"{phase}_{method}_t{tokens}_l{number(weight)}_r{number(radius)}".replace(
        ".", "p"
    )
    if seed != 11:
        label += f"_seed{seed}"
    return {
        "id": label,
        "method": method,
        "tokens": tokens,
        "lambda": float(weight),
        "radius": float(radius),
        "epochs": 15,
        "seed": seed,
        "gpus": 2,
        "batch_size": 32,
        "accumulation": 2,
        "phase": phase,
        "index": index,
    }


def state(trial):
    path = STAGE / "trial_states" / f"{trial['id']}.json"
    return json.loads(path.read_text()) if path.exists() else {"status": "pending"}


def init_plan():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    arms = []
    for method in ["simcot", "codi"]:
        for tokens in [16, 32]:
            baseline = json.loads(
                (
                    STAGE / "probes" / f"{method}_baseline_t{tokens}" / "summary.json"
                ).read_text()
            )
            sircl = json.loads(
                (
                    STAGE / "probes" / f"{method}_sircl_t{tokens}" / "summary.json"
                ).read_text()
            )
            old_radius = 6 if tokens == 16 else 10
            radii = sorted(
                {
                    float(old_radius),
                    max(0.5, round(baseline["radius"]["median"] * 2) / 2),
                    max(0.5, round(baseline["radius"]["p90"] * 2) / 2),
                }
            )
            arms.append(
                {
                    "method": method,
                    "tokens": tokens,
                    "radii": radii,
                    "old_radius": old_radius,
                    "baseline_radius": baseline["radius"],
                    "sircl_radius": sircl["radius"],
                }
            )
    trials = []
    # Start the explicitly requested SIM-CoT lambda=0.1 repetitions first.
    for arm in arms:
        trials.append(
            make_trial(
                arm["method"],
                arm["tokens"],
                0.1,
                arm["old_radius"],
                "coarse",
                len(trials),
            )
        )
    for arm in arms:
        for weight in [0.025, 0.05, 0.1, 0.2]:
            for radius in arm["radii"]:
                if weight == 0.1 and radius == arm["old_radius"]:
                    continue
                trials.append(
                    make_trial(
                        arm["method"],
                        arm["tokens"],
                        weight,
                        radius,
                        "coarse",
                        len(trials),
                    )
                )
    write(
        PLAN,
        {
            "created_at": now(),
            "arms": arms,
            "trials": trials,
            "fine_generated": False,
            "coarse_lambda_values": [0.025, 0.05, 0.1, 0.2],
            "max_fine_trials_per_arm": 4,
            "max_total_trials": len(trials) + 16,
            "checkpoint_policy": "fixed_final_epoch_15",
            "selection_dataset": "CommonsenseQA validation, 1221 examples",
            "baseline_policy": "reuse_existing_results_no_baseline_training",
        },
    )
    print(
        json.dumps(
            {
                "coarse_trials": len(trials),
                "maximum_total_trials": len(trials) + 16,
                "arms": [
                    {k: a[k] for k in ["method", "tokens", "radii"]} for a in arms
                ],
            },
            indent=2,
        )
    )


def render(trial):
    assert trial["method"] in {"simcot", "codi"} and trial["tokens"] in {16, 32}
    assert trial["epochs"] == 15 and isinstance(trial["seed"], int)
    assert math.isfinite(trial["lambda"]) and trial["lambda"] > 0
    assert math.isfinite(trial["radius"]) and trial["radius"] > 0
    assert re.fullmatch(r"[a-z0-9_]+", trial["id"])
    source = reference.render()
    replacements = {
        'STAGE_ROOT="${CODI_RUN_ROOT:-${BASELINE_ROOT}/CODI_rebuttal_runs/rebuttal_20260325}/${STAGE_TAG}"': "STAGE_ROOT="
        + shlex.quote(str(STAGE / "trials" / trial["id"])),
        '  NUM_EPOCHS=12\n  EXPECTED_GLOBAL_STEPS=""': '  NUM_EPOCHS=15\n  EXPECTED_GLOBAL_STEPS=""',
        '[[ "${NUM_EPOCHS}" == "12" && "${SEED}" == "11" && "${USE_DECODER}" == "False" ]]': '[[ "${NUM_EPOCHS}" == "15" && "${SEED}" == "11" && "${USE_DECODER}" == "False" ]]',
        "  SIRCL_LOSS_FACTOR=0.1": "  SIRCL_LOSS_FACTOR=" + number(trial["lambda"]),
        "  SIRCL_RADIUS_THRESHOLD=$((NUM_LATENT == 16 ? 6 : 10))": "  SIRCL_RADIUS_THRESHOLD="
        + number(trial["radius"]),
        '  export CODI_TOKENIZED_CACHE_DIR="${STAGE_ROOT%_smoke}/cache/tokenized"': "  export CODI_TOKENIZED_CACHE_DIR="
        + shlex.quote(str(STAGE / "calibration/tokenized")),
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError(f"Ambiguous search recipe transformation: {old}")
        source = source.replace(old, new)
    if trial["seed"] != 11:
        source = source.replace("  SEED=11\n", f"  SEED={trial['seed']}\n")
        source = source.replace(
            '"${SEED}" == "11"', f'"${{SEED}}" == "{trial["seed"]}"'
        )
    if trial["method"] == "simcot":
        source = source.replace("codi_sircl", "simcot_sircl").replace(
            "CODI+SIRCL", "SIM-CoT+SIRCL"
        )
        source = source.replace("USE_DECODER=False", "USE_DECODER=True")
        source = source.replace(
            '"${USE_DECODER}" == "False"', '"${USE_DECODER}" == "True"'
        )
        source = source.replace("--use_decoder False", "--use_decoder True")
        source = source.replace('"use_decoder": false', '"use_decoder": true')
        source = source.replace(
            "--ddp_find_unused_parameters False", "--ddp_find_unused_parameters True"
        )
    return source


def train(trial_id, dry_run):
    plan = json.loads(PLAN.read_text())
    trial = next(t for t in plan["trials"] if t["id"] == trial_id)
    source = render(trial)
    experiment = "A07" if trial["tokens"] == 16 else "A08"
    env = os.environ.copy()
    env["MASTER_PORT"] = str(31000 + trial["index"] * 10)
    arguments = ["--experiment", experiment]
    if dry_run:
        return subprocess.run(
            ["bash", "-s", "--", *arguments, "--dry-run"],
            input=source,
            text=True,
            env=env,
        ).returncode
    directory = STAGE / "trials" / trial_id
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = directory / "launcher.actual.sh"
    with snapshot.open("x") as handle:
        handle.write(source)
    write(
        directory / "protocol.json",
        {
            **trial,
            "rendered_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "base_launcher_sha256": reference.BASE_SHA256,
        },
    )
    return subprocess.run(
        ["bash", str(snapshot), *arguments], env=env, cwd=ROOT
    ).returncode


def devices_idle(devices):
    command = ["nvidia-smi", "--id=" + devices, "--format=csv,noheader,nounits"]
    memory = subprocess.check_output(command + ["--query-gpu=memory.used"], text=True)
    apps = subprocess.check_output(command + ["--query-compute-apps=pid"], text=True)
    values = [int(v) for v in memory.splitlines()]
    return len(values) == 2 and max(values) <= 512 and not apps.strip()


def worker(container, devices):
    tokens = (
        16
        if container == "a800_4_4"
        or (container == "a800_8" and devices in {"0,1", "2,3"})
        else 32
    )
    handle_path = STAGE / "workers" / f"{container}_{devices.replace(',', '-')}.json"
    with locked():
        if handle_path.exists():
            raise FileExistsError(handle_path)
        handle = {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "container": container,
            "devices": devices,
            "tokens": tokens,
            "started_at": now(),
            "status": "waiting",
        }
        write(handle_path, handle)
    while True:
        handle["heartbeat"] = now()
        write(handle_path, handle)
        if not devices_idle(devices):
            time.sleep(20)
            continue
        with locked():
            plan = json.loads(PLAN.read_text())
            pending = [
                t
                for t in plan["trials"]
                if t["tokens"] == tokens
                and state(t)["status"] == "pending"
                and (t["phase"] != "seed" or plan.get("seed_execution_enabled", True))
            ]
            if not pending:
                trial = None
            else:
                trial = pending[0]
                run_state = {
                    "status": "running",
                    "trial": trial["id"],
                    "container": container,
                    "devices": devices,
                    "worker_pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "started_at": now(),
                    "heartbeat": now(),
                }
                write(STAGE / "trial_states" / f"{trial['id']}.json", run_state)
        if trial is None:
            time.sleep(20)
            continue
        handle.update(status="training", current_trial=trial["id"])
        env = os.environ.copy()
        cache = (
            ROOT
            / "CODI_rebuttal_runs/rebuttal_20260325/multimodel_gsm8k_math500_aime_v1"
        )
        env.update(
            CUDA_VISIBLE_DEVICES=devices,
            HF_HOME=str(cache / "hf_home"),
            HF_DATASETS_CACHE=str(cache / "hf_datasets_cache"),
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            HF_HUB_DISABLE_XET="1",
            PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="4",
            CODI_CONTAINER_NAME=container,
        )
        logfile = STAGE / "logs" / f"{trial['id']}.log"
        logfile.parent.mkdir(parents=True, exist_ok=True)
        with logfile.open("x") as output:
            child = subprocess.Popen(
                [sys.executable, str(SCRIPT), "train", "--trial", trial["id"]],
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        run_state["child_pid"] = child.pid
        print(
            f"{now()} started {trial['id']} pid={child.pid} devices={devices}",
            flush=True,
        )
        while child.poll() is None:
            run_state["heartbeat"] = now()
            write(STAGE / "trial_states" / f"{trial['id']}.json", run_state)
            handle["heartbeat"] = now()
            write(handle_path, handle)
            time.sleep(20)
        run_state.update(
            status="completed" if child.returncode == 0 else "failed",
            exit_code=child.returncode,
            ended_at=now(),
            heartbeat=now(),
        )
        if child.returncode == 0:
            experiment = "A07" if tokens == 16 else "A08"
            results = (
                STAGE
                / "trials"
                / trial["id"]
                / "evaluation"
                / experiment
                / "final_epoch/summary/all_results.csv"
            )
            with results.open(newline="") as source:
                rows = list(csv.DictReader(source))
            assert len(rows) == 1 and int(rows[0]["total_samples"]) == 1221
            run_state.update(
                accuracy=float(rows[0]["accuracy"]),
                correct=int(rows[0]["correct"]),
                total=1221,
                result_csv=str(results),
            )
        write(STAGE / "trial_states" / f"{trial['id']}.json", run_state)
        handle.update(status="waiting", current_trial="")
        write(handle_path, handle)


def maybe_add_fine(plan):
    if plan["fine_generated"]:
        return
    fine_arms = plan.setdefault("fine_arms", [])
    for arm in plan["arms"]:
        arm_id = f"{arm['method']}_t{arm['tokens']}"
        if arm_id in fine_arms:
            continue
        coarse = [
            t
            for t in plan["trials"]
            if t["phase"] == "coarse"
            and t["method"] == arm["method"]
            and t["tokens"] == arm["tokens"]
        ]
        if not all(state(t)["status"] in TERMINAL for t in coarse):
            continue
        fine_arms.append(arm_id)
        completed = [
            t
            for t in plan["trials"]
            if t["method"] == arm["method"]
            and t["tokens"] == arm["tokens"]
            and state(t)["status"] == "completed"
        ]
        if not completed:
            continue
        best = sorted(
            completed, key=lambda t: (-state(t)["accuracy"], t["lambda"], t["radius"])
        )[0]
        pairs = [
            (best["lambda"] * 0.5, best["radius"]),
            (best["lambda"] * 1.5, best["radius"]),
            (best["lambda"], max(0.5, round(best["radius"] * 0.8 * 2) / 2)),
            (best["lambda"], max(0.5, round(best["radius"] * 1.2 * 2) / 2)),
        ]
        if best.get("lambda_locked"):
            pairs = pairs[2:]
        for weight, radius in pairs:
            if any(
                t["method"] == arm["method"]
                and t["tokens"] == arm["tokens"]
                and math.isclose(t["lambda"], weight)
                and math.isclose(t["radius"], radius)
                for t in plan["trials"]
            ):
                continue
            if (
                sum(t["phase"] in {"coarse", "fine"} for t in plan["trials"])
                >= plan["max_total_trials"]
            ):
                break
            plan["trials"].append(
                make_trial(
                    arm["method"],
                    arm["tokens"],
                    weight,
                    radius,
                    "fine",
                    len(plan["trials"]),
                )
            )
    plan.update(
        fine_generated=len(fine_arms) == len(plan["arms"]), fine_updated_at=now()
    )
    write(PLAN, plan)


def refill_seeds(plan):
    """Refill pending work after an arm has finished parameter search."""
    if not plan.get("seed_refill_enabled", True):
        return 0
    added = 0
    for tokens in [16, 32]:
        pending = sum(
            t["tokens"] == tokens and state(t)["status"] == "pending"
            for t in plan["trials"]
        )
        eligible = []
        for arm in plan["arms"]:
            if arm["tokens"] != tokens:
                continue
            arm_id = f"{arm['method']}_t{tokens}"
            own = [
                t
                for t in plan["trials"]
                if t["method"] == arm["method"] and t["tokens"] == tokens
            ]
            tuning = [t for t in own if t["phase"] in {"coarse", "fine"}]
            if arm_id not in plan.get("fine_arms", []) or not all(
                state(t)["status"] in TERMINAL for t in tuning
            ):
                continue
            completed = [t for t in tuning if state(t)["status"] == "completed"]
            if completed:
                best = sorted(
                    completed,
                    key=lambda t: (-state(t)["accuracy"], t["lambda"], t["radius"]),
                )[0]
                eligible.append((arm, own, best))
        while pending < 4 and eligible:
            for arm, own, best in eligible:
                if pending >= 4:
                    break
                used = {t["seed"] for t in own if t["phase"] == "seed"}
                candidates = [1, 22] + list(range(33, 1000000, 11))
                seed = next(seed for seed in candidates if seed not in used)
                trial = make_trial(
                    arm["method"],
                    tokens,
                    best["lambda"],
                    best["radius"],
                    "seed",
                    len(plan["trials"]),
                    seed,
                )
                trial["selected_from"] = best["id"]
                plan["trials"].append(trial)
                own.append(trial)
                pending += 1
                added += 1
    if added:
        plan["last_seed_refill"] = now()
        write(PLAN, plan)
    return added


def report(plan):
    rows = []
    for trial in plan["trials"]:
        run_state = state(trial)
        rows.append(
            {
                **{
                    k: trial[k]
                    for k in [
                        "id",
                        "phase",
                        "method",
                        "tokens",
                        "lambda",
                        "radius",
                        "epochs",
                        "seed",
                    ]
                },
                "status": run_state["status"],
                "accuracy": run_state.get("accuracy", ""),
                "correct": run_state.get("correct", ""),
                "total": run_state.get("total", ""),
                "container": run_state.get("container", ""),
                "devices": run_state.get("devices", ""),
                "result_csv": run_state.get("result_csv", ""),
            }
        )
    counts = {
        key: sum(r["status"] == key for r in rows)
        for key in ["pending", "running", "completed", "failed", "cancelled"]
    }
    monitor = STAGE / "monitor"
    monitor.mkdir(parents=True, exist_ok=True)
    temporary = monitor / ".results.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(monitor / "search_results.csv")
    lines = [
        "# CommonsenseQA lambda/radius search",
        "",
        f"Updated: {now()}",
        "",
        f"Counts: {counts}; fine generated: {plan['fine_generated']}",
        "",
        "All trials: 15 epochs; tuning seed 11, replication seeds listed in CSV; final-checkpoint validation on 1221 questions.",
        "",
        "| Method | T | Best accuracy | Lambda | Radius | Trial |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    best_models = []
    for arm in plan["arms"]:
        candidates = [
            r
            for r in rows
            if r["phase"] in {"coarse", "fine"}
            and r["method"] == arm["method"]
            and r["tokens"] == arm["tokens"]
            and r["status"] == "completed"
        ]
        if candidates:
            best = sorted(
                candidates, key=lambda r: (-r["accuracy"], r["lambda"], r["radius"])
            )[0]
            best_models.append(best)
            lines.append(
                f"| {best['method']}+SIRCL | {best['tokens']} | {best['accuracy']:.2%} | {best['lambda']} | {best['radius']} | {best['id']} |"
            )
    lines += ["", "| Trial | State | Accuracy |", "| --- | --- | --- |"]
    for r in rows:
        accuracy = f"{r['accuracy']:.2%}" if r["accuracy"] != "" else ""
        lines.append(f"| {r['id']} | {r['status']} | {accuracy} |")
    temporary = monitor / ".STATUS.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(monitor / "STATUS.md")
    write(monitor / "best_models.json", best_models)
    return counts


def audit_external_runs():
    base = ROOT / "CODI_rebuttal_runs/rebuttal_20260325"
    tags = [
        "length_gap_A_12ep_seed11_2gpu_20261018_v1",
        "length_gap_A_12ep_seed11_4gpu_20261018_v1",
        "commonsense_codi_sircl_lambda0p1_12ep_seed11_20261018_v1",
    ]
    statuses, results, alerts = [], [], []
    for tag in tags:
        directory = base / tag
        for path in sorted((directory / "container_status").glob("*.json")):
            value = json.loads(path.read_text())
            statuses.append({"stage": tag, **value})
            if value.get("status") == "failed":
                alerts.append(
                    {
                        "stage": tag,
                        "experiment": value.get("experiment"),
                        "reason": "training_failed",
                    }
                )
        for path in sorted(
            (directory / "evaluation").glob("*/final_epoch/summary/all_results.csv")
        ):
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    results.append(
                        {"stage": tag, "experiment": path.parents[2].name, **row}
                    )
        for path in sorted((directory / "runs").glob("*/status.txt")):
            record = dict(
                line.split("=", 1)
                for line in path.read_text().splitlines()
                if "=" in line
            )
            if record.get("status") == "completed":
                checkpoint = Path(record["final_checkpoint"])
                if (
                    not (checkpoint / "pytorch_model.bin").is_file()
                    or not (checkpoint / "trainer_state.json").is_file()
                ):
                    alerts.append(
                        {
                            "stage": tag,
                            "experiment": path.parent.name,
                            "reason": "completed_run_missing_checkpoint",
                        }
                    )
    for path in (STAGE / "workers").glob("*.json"):
        value = json.loads(path.read_text())
        statuses.append({"stage": "search_worker", **value})
    queue = subprocess.run(
        ["squeue", "-r", "-u", "yhao481", "-o", "%i|%j|%T|%b|%M|%R"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    monitor = STAGE / "monitor"
    monitor.mkdir(parents=True, exist_ok=True)
    (monitor / "slurm_queue.txt").write_text(queue.stdout + queue.stderr)
    accounting = subprocess.run(
        [
            "sacct",
            "-X",
            "-n",
            "-P",
            "-j",
            "13158897",
            "--format=JobID,State,Elapsed,ExitCode",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    (monitor / "slurm_accounting.txt").write_text(accounting.stdout + accounting.stderr)
    for line in accounting.stdout.splitlines():
        if any(
            word in line for word in ["FAILED", "OUT_OF_MEMORY", "NODE_FAIL", "TIMEOUT"]
        ):
            alerts.append({"stage": "Slurm 13158897", "reason": line})
    write(monitor / "external_status.json", {"checked_at": now(), "statuses": statuses})
    write(monitor / "completed_external_results.json", results)
    write(monitor / "alerts.json", alerts)


def aggregate_completed_results(plan):
    """Preserve completed historical, continuation, and search metrics together."""
    base = ROOT / "CODI_rebuttal_runs/rebuttal_20260325"
    rows = []
    for method, tag, result_dir, enabled in [
        (
            "SIM-CoT",
            "commonsense_llama1b_simcot_latent_budget_v1",
            "results_posthoc_debug",
            False,
        ),
        (
            "SIM-CoT+SIRCL",
            "commonsense_llama1b_simcot_sircl_latent_budget_v1",
            "results",
            True,
        ),
    ]:
        for tokens in [16, 32]:
            path = base / tag / result_dir / f"latent{tokens}/summary/all_results.csv"
            with path.open(newline="") as handle:
                metric = list(csv.DictReader(handle))[0]
            rows.append(
                {
                    "run_id": f"{tag}/latent{tokens}",
                    "dataset": "commonsense",
                    "method": method,
                    "tokens": tokens,
                    "lambda": 0.05 if enabled else "",
                    "radius": (6 if tokens == 16 else 10) if enabled else "",
                    "seed": 11,
                    "epochs": 10,
                    "accuracy": float(metric["accuracy"]),
                    "correct": int(metric["correct"]),
                    "total": int(metric["total_samples"]),
                    "source_csv": str(path),
                }
            )
    external = json.loads(
        (STAGE / "monitor/completed_external_results.json").read_text()
    )
    for metric in external:
        config_path = (
            base
            / metric["stage"]
            / "runs"
            / metric["experiment"]
            / "resolved_config.json"
        )
        config = json.loads(config_path.read_text())
        training = config["training"]
        enabled = training["use_trajectory_consistency"]
        rows.append(
            {
                "run_id": f"{metric['stage']}/{metric['experiment']}/{metric['dataset']}",
                "dataset": metric["dataset"],
                "method": config["method"],
                "tokens": training["num_latent"],
                "lambda": training["trajectory_loss_factor"] if enabled else "",
                "radius": training["trajectory_radius_threshold"] if enabled else "",
                "seed": config["seed"],
                "epochs": training["epochs"],
                "accuracy": float(metric["accuracy"]),
                "correct": int(metric["correct"]),
                "total": int(metric["total_samples"]),
                "source_csv": str(
                    base
                    / metric["stage"]
                    / "evaluation"
                    / metric["experiment"]
                    / "final_epoch/summary/all_results.csv"
                ),
            }
        )
    for trial in plan["trials"]:
        value = state(trial)
        if value["status"] != "completed":
            continue
        rows.append(
            {
                "run_id": trial["id"],
                "dataset": "commonsense",
                "method": (
                    "SIM-CoT+SIRCL" if trial["method"] == "simcot" else "CODI+SIRCL"
                ),
                "tokens": trial["tokens"],
                "lambda": trial["lambda"],
                "radius": trial["radius"],
                "seed": trial["seed"],
                "epochs": trial["epochs"],
                "accuracy": value["accuracy"],
                "correct": value["correct"],
                "total": value["total"],
                "source_csv": value["result_csv"],
            }
        )
    path = STAGE / "monitor/all_completed_results.csv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    lines = [
        "# Completed experiment results",
        "",
        f"Updated: {now()}",
        "",
        "Historical SIM-CoT: 10 epochs; CODI continuation: 12 epochs; new search: 15 epochs.",
        "",
        "| Dataset | Method | T | Lambda | R | Seed | Epoch | Accuracy | Correct | Run |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in sorted(
        rows, key=lambda r: (r["method"], r["tokens"], r["epochs"], -r["accuracy"])
    ):
        lines.append(
            f"| {row['dataset']} | {row['method']} | {row['tokens']} | {row['lambda']} | {row['radius']} | {row['seed']} | {row['epochs']} | {row['accuracy']:.2%} | {row['correct']}/{row['total']} | {row['run_id']} |"
        )
    (STAGE / "monitor/COMPLETED_RESULTS.md").write_text("\n".join(lines) + "\n")
    write_seed_statistics(plan)


def write_seed_statistics(plan):
    rows = summarize_seed_results(
        plan["trials"], {trial["id"]: state(trial) for trial in plan["trials"]}
    )
    monitor = STAGE / "monitor"
    write(monitor / "seed_statistics.json", {"updated_at": now(), "rows": rows})
    if rows:
        with (monitor / "seed_statistics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        **row,
                        "replication_seeds": ";".join(
                            map(str, row["replication_seeds"])
                        ),
                        "excluded_tuning_seeds": ";".join(
                            map(str, row["excluded_tuning_seeds"])
                        ),
                    }
                )
    lines = [
        "# Independent-seed results",
        "",
        f"Updated: {now()}",
        "",
        "Hyperparameters are selected from tuning runs only. Replication means exclude all tuning seeds.",
        "Repeated runs of the same seed are averaged before computing the mean and sample standard deviation.",
        "All rows keep their dataset, method, latent length, epochs, lambda and radius separate.",
        "",
        "| Dataset | Method | T | Epoch | Lambda | R | Tuning seed accuracy | Independent seeds | Replication mean +/- sample std |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        value = row["replication_mean_accuracy"]
        result = "--" if value is None else f"{value:.2%}"
        if row["replication_std_accuracy"] is not None:
            result += f" +/- {100 * row['replication_std_accuracy']:.2f} pp"
        seeds = ",".join(map(str, row["replication_seeds"])) or "--"
        lines.append(
            f"| {row['dataset']} | {row['method']}+SIRCL | {row['tokens']} | {row['epochs']} | "
            f"{number(row['lambda'])} | {number(row['radius'])} | {row['selection_accuracy']:.2%} | {seeds} | {result} |"
        )
    (monitor / "SEED_STATISTICS.md").write_text("\n".join(lines) + "\n")


def watch():
    write(
        STAGE / "monitor/search_monitor_handle.json",
        {"pid": os.getpid(), "hostname": socket.gethostname(), "started_at": now()},
    )
    while True:
        with locked():
            plan = json.loads(PLAN.read_text())
            maybe_add_fine(plan)
            refill_seeds(plan)
            counts = report(plan)
            audit_external_runs()
            aggregate_completed_results(plan)
        print(now(), counts, flush=True)
        subprocess.run(["sleep", "1800"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "train", "worker", "watch"])
    parser.add_argument("--trial")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--container", choices=["a800_4_4", "a800_4_1", "a800_8"])
    parser.add_argument("--devices", choices=["0,1", "2,3", "4,5", "6,7"])
    args = parser.parse_args()
    if args.action == "init":
        init_plan()
        return 0
    if args.action == "train":
        if not args.trial:
            parser.error("--trial is required")
        return train(args.trial, args.dry_run)
    if args.action == "worker":
        if args.container is None or args.devices is None:
            parser.error("--container and --devices are required")
        if args.container != "a800_8" and args.devices not in {"0,1", "2,3"}:
            parser.error("Four-GPU containers only have pairs 0,1 and 2,3")
        return worker(args.container, args.devices)
    return watch()


if __name__ == "__main__":
    raise SystemExit(main())
