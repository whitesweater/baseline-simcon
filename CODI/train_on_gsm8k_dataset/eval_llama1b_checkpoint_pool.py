"""Stream retained checkpoints to idle GPUs and audit accuracy, tokens and time."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import train_codi_t6_hpc3 as runtime


ROOT = Path(os.environ.get("CODI_PROJECT_ROOT", Path.cwd())).resolve()
STAGE = (
    ROOT
    / "CODI_rebuttal_runs/rebuttal_20260325/llama1b_all_checkpoints_hpc2_20261021_v1"
)
sys.path.insert(0, str(STAGE / "launcher"))
from audit_predictions import audit_csv  # noqa: E402


def tasks():
    return json.loads((STAGE / "plan.json").read_text())["tasks"]


def bind():
    runtime.ROOT = ROOT
    runtime.STAGE = STAGE
    runtime.CODE = STAGE / "code/CODI"
    runtime.PLAN = STAGE / "plan.json"
    runtime.verify_source()


def transfer():
    config = Path.home() / ".codex/skills/hpc-login-ssh/references/ssh_config_hpc"
    transport = (
        f"ssh -F {config} -o BatchMode=yes -o ConnectTimeout=15 -o LogLevel=ERROR"
    )

    def copy(task):
        ready = STAGE / "ready" / (task["id"] + ".json")
        if ready.exists():
            return
        incoming = STAGE / "incoming" / task["id"]
        incoming.mkdir(exist_ok=True)
        command = [
            "rsync",
            "-a",
            "--partial",
            "--include=*.bin",
            "--include=*.json",
            "--exclude=*",
            "-e",
            transport,
            "hpc3:" + task["source_checkpoint"] + "/",
            str(incoming) + "/",
        ]
        with (STAGE / "logs" / ("transfer_" + task["id"] + ".log")).open("a") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        assert (incoming / "pytorch_model.bin").stat().st_size == task[
            "checkpoint_bytes"
        ]
        state = json.loads((incoming / "trainer_state.json").read_text())
        assert state["global_step"] == task["checkpoint_step"]
        assert state["epoch"] == task["checkpoint_epoch"]
        destination = Path(task["checkpoint_path"])
        destination.parent.mkdir(exist_ok=True)
        incoming.rename(destination)
        runtime.write(
            ready,
            {
                "task": task["id"],
                "ready_at": runtime.now(),
                "source_checkpoint": task["source_checkpoint"],
                "bytes": task["checkpoint_bytes"],
            },
        )
        print("READY " + task["id"], flush=True)

    runtime.write(
        STAGE / "transfers/status.json",
        {"status": "running", "pid": os.getpid(), "started_at": runtime.now()},
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(copy, tasks()))
        runtime.write(
            STAGE / "transfers/status.json",
            {"status": "completed", "completed_at": runtime.now(), "checkpoints": 48},
        )
    except BaseException as error:
        runtime.write(
            STAGE / "transfers/status.json",
            {"status": "failed", "failed_at": runtime.now(), "error": repr(error)},
        )
        raise


def idle(device):
    query = ["nvidia-smi", "--id=" + device, "--format=csv,noheader,nounits"]
    memory = subprocess.check_output(query + ["--query-gpu=memory.used"], text=True)
    processes = subprocess.check_output(query + ["--query-compute-apps=pid"], text=True)
    return int(memory.strip()) < 512 and not processes.strip()


def evaluate(task, device, hardware):
    directory = STAGE / "results" / task["id"]
    directory.mkdir(parents=True, exist_ok=True)
    command = runtime.eval_command(
        task, task["checkpoint_path"], directory / "evaluation"
    )
    for key, value in {
        "seed": task["seed"],
        "use_decoder": task["use_decoder"],
    }.items():
        command[command.index("--" + key) + 1] = str(value)
    env = runtime.environment()
    env["CUDA_VISIBLE_DEVICES"] = device
    runtime.write(
        directory / "command.json", {"command": command, "hardware": hardware}
    )
    start = time.perf_counter()
    runtime.execute(command, directory / "evaluation.log", env)
    wall_seconds = time.perf_counter() - start
    source = directory / "evaluation/summary/all_results.csv"
    audit = audit_csv(source, runtime.CODE / "test_multi_dataset.py")
    assert {row["dataset"] for row in audit} == set(task["datasets"])
    assert all(row["verified"] for row in audit)
    runtime.write(directory / "raw_audit.json", audit)
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        prediction = next(r for r in audit if r["dataset"] == row["dataset"])
        token_path = Path(prediction["prediction_file"]).with_name("token_stats.json")
        token_data = json.loads(token_path.read_text())
        counts = token_data["output_tokens_per_sample"]
        total = int(row["total_samples"])
        assert len(counts) == total and all(
            isinstance(n, int) and 0 <= n <= 256 for n in counts
        )
        assert math.isclose(
            sum(counts) / total, float(row["avg_output_tokens"]), abs_tol=1e-12
        )
        assert float(row["elapsed_time_sec"]) > 0
        row.update(
            task_id=task["id"],
            training_id=task["training_id"],
            method=task["method"],
            seed=task["seed"],
            epoch=task["checkpoint_epoch"],
            checkpoint_step=task["checkpoint_step"],
            hardware=hardware,
            eval_batch_size=16,
            total_output_tokens=sum(counts),
            answer_tokens_include_eos=True,
            latent_tokens=6,
            checkpoint_wall_time_sec=wall_seconds,
            token_stats_path=str(token_path.relative_to(STAGE)),
        )
    summary = {
        "task": task,
        "completed_at": runtime.now(),
        "hardware": hardware,
        "checkpoint_wall_time_sec": wall_seconds,
        "dataset_time_sum_sec": sum(float(row["elapsed_time_sec"]) for row in rows),
        "results": rows,
        "raw_prediction_and_token_audit_passed": True,
        "timing_definition": "dataset time includes loading, batching, inference and accuracy; checkpoint wall time also includes process/model loading and result saving",
    }
    runtime.write(directory / "summary.json", summary)
    return summary


def worker(name, device, expected_host):
    assert socket.gethostname() == expected_host
    assert "," not in device
    handle_path = STAGE / "workers" / (name + ".json")
    if handle_path.exists():
        raise FileExistsError(handle_path)
    hardware = subprocess.check_output(
        ["nvidia-smi", "--id=" + device, "--query-gpu=name", "--format=csv,noheader"],
        text=True,
    ).strip()
    state = {
        "worker": name,
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "device": device,
        "hardware": hardware,
        "status": "waiting",
        "started_at": runtime.now(),
    }
    while True:
        state.update(heartbeat=runtime.now(), status="waiting", task=None)
        runtime.write(handle_path, state)
        if not idle(device):
            time.sleep(5)
            continue
        with (STAGE / "claims.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            pending = [
                task
                for task in tasks()
                if not (STAGE / "claims" / (task["id"] + ".json")).exists()
            ]
            if not pending:
                state.update(status="finished", ended_at=runtime.now())
                runtime.write(handle_path, state)
                return
            ready = [
                task
                for task in pending
                if (STAGE / "ready" / (task["id"] + ".json")).exists()
            ]
            task = ready[0] if ready else None
            if task:
                runtime.write(
                    STAGE / "claims" / (task["id"] + ".json"),
                    {"worker": name, "device": device, "claimed_at": runtime.now()},
                )
        if task is None:
            time.sleep(5)
            continue
        state.update(status="evaluating", task=task["id"])
        runtime.write(handle_path, state)
        task_status = {
            "task": task,
            "worker": name,
            "device": device,
            "status": "evaluating",
            "started_at": runtime.now(),
        }
        status_path = STAGE / "task_states" / (task["id"] + ".json")
        runtime.write(status_path, task_status)
        try:
            summary = evaluate(task, device, hardware)
            task_status.update(
                status="completed",
                completed_at=runtime.now(),
                checkpoint_wall_time_sec=summary["checkpoint_wall_time_sec"],
            )
            runtime.write(status_path, task_status)
        except BaseException as error:
            task_status.update(
                status="failed", failed_at=runtime.now(), error=repr(error)
            )
            runtime.write(status_path, task_status)
            state.update(status="failed", error=repr(error))
            runtime.write(handle_path, state)
            raise


def snapshot():
    rows, results = [], []
    for task in tasks():
        path = STAGE / "task_states" / (task["id"] + ".json")
        row = (
            json.loads(path.read_text())
            if path.exists()
            else {
                "task": task,
                "status": (
                    "ready"
                    if (STAGE / "ready" / (task["id"] + ".json")).exists()
                    else "awaiting_transfer"
                ),
            }
        )
        rows.append(row)
        path = STAGE / "results" / task["id"] / "summary.json"
        if path.exists():
            results.extend(json.loads(path.read_text())["results"])
    counts = {
        key: sum(row["status"] == key for row in rows)
        for key in ["completed", "evaluating", "ready", "awaiting_transfer", "failed"]
    }
    report = {
        "checked_at": runtime.now(),
        "counts": counts,
        "tasks": rows,
        "dataset_results": results,
        "expected_checkpoint_count": 48,
        "expected_dataset_rows": 192,
    }
    runtime.write(STAGE / "monitor/progress.json", report)
    if results:
        with (STAGE / "results/all_checkpoint_results.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    lines = [
        "# All LLaMA-1B checkpoints",
        "",
        "Checked: " + report["checked_at"],
        "",
        str(counts),
        "",
        "48 checkpoints; four methods; seed456156; epochs1–12; four math datasets.",
        "Answer tokens include EOS and exclude prompt/latent tokens.",
        "Dataset time excludes model loading; checkpoint wall time includes loading and saving.",
        "",
        "| Method | Epoch | State |",
        "| --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['task']['method']} | {row['task']['checkpoint_epoch']} | {row['status']} |"
        )
    (STAGE / "monitor/STATUS.md").write_text("\n".join(lines) + "\n")
    return report


def watch():
    runtime.write(
        STAGE / "monitor/handle.json", {"pid": os.getpid(), "started_at": runtime.now()}
    )
    while True:
        report = snapshot()
        if report["counts"]["completed"] == 48:
            rows = report["dataset_results"]
            assert len(rows) == 192
            summaries = []
            for training_id in sorted({row["training_id"] for row in rows}):
                group = [row for row in rows if row["training_id"] == training_id]
                best = max(
                    (row for row in group if row["dataset"] == "gsm8k"),
                    key=lambda row: (int(row["correct"]), -int(row["epoch"])),
                )
                summaries.append(
                    {
                        "training_id": training_id,
                        "final_epoch": 12,
                        "final_results": [row for row in group if row["epoch"] == 12],
                        "gsm8k_selected_best_epoch": best["epoch"],
                        "selection_tie_break": "earliest_epoch",
                        "best_checkpoint_results": [
                            row for row in group if row["epoch"] == best["epoch"]
                        ],
                    }
                )
            runtime.write(STAGE / "results/best_and_final.json", summaries)
            runtime.write(
                STAGE / "monitor/complete.json",
                {
                    "completed_at": runtime.now(),
                    "checkpoints": 48,
                    "verified_dataset_rows": 192,
                },
            )
            workers = [
                json.loads(p.read_text()) for p in (STAGE / "workers").glob("*.json")
            ]
            if not workers or not all(row["status"] == "finished" for row in workers):
                time.sleep(2)
                continue
            previous = (
                STAGE.parent
                / "llama1b_simcot_quadratic_t6_s22_10ep_hpc2_slurm_20261020_v1"
            )
            if (previous / "monitor/cutover_deferred_for_evaluation.json").exists():
                with (previous / "logs/cutover.log").open("a") as log:
                    process = subprocess.Popen(
                        [sys.executable, str(previous / "monitor/queue_cutover.py")],
                        cwd=ROOT,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                runtime.write(
                    STAGE / "monitor/resumed_cutover.json",
                    {"pid": process.pid, "resumed_at": runtime.now()},
                )
            return
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--transfer", action="store_true")
    mode.add_argument("--worker")
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--snapshot", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--expected-host")
    args = parser.parse_args()
    bind()
    if args.transfer:
        transfer()
    elif args.worker:
        if args.device is None or args.expected_host is None:
            parser.error("--worker requires --device and --expected-host")
        worker(args.worker, args.device, args.expected_host)
    elif args.watch:
        watch()
    else:
        print(json.dumps(snapshot()))


if __name__ == "__main__":
    main()
