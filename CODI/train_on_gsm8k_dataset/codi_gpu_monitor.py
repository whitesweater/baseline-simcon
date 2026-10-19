"""Record the allocated GPUs and flag sustained resource underuse during training."""

from collections import deque
from datetime import datetime, timezone
import json
import os
import re
import statistics
import subprocess
import threading
import time


class GpuMonitor:
    def __init__(self, run_root, devices, interval=5):
        self.root = run_root
        self.devices = ",".join(devices)
        self.interval = interval
        self.stop = threading.Event()
        self.samples = deque(maxlen=120)
        self.peak_mib = 0
        self.error = None
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=15)

    def sample(self):
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=" + self.devices,
                "--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        gpus = [
            list(map(float, line.split(",")))
            for line in raw.splitlines()
            if line.strip()
        ]
        assert len(gpus) == 4, gpus
        path = self.root / "train.log"
        text = ""
        if path.exists():
            with path.open("rb") as handle:
                handle.seek(max(0, path.stat().st_size - 32768))
                text = handle.read().decode(errors="replace")
        matches = re.findall(r"\b(\d+)/(\d+)\s*\[", text)
        step, total = map(int, matches[-1]) if matches else (0, 0)
        return {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "unix_time": time.time(),
            "step": step,
            "total_steps": total,
            "gpus": gpus,
        }

    def summarize(self):
        active = [s for s in self.samples if 10 <= s["step"] < s["total_steps"]]
        span = (
            active[-1]["unix_time"] - active[0]["unix_time"] if len(active) > 1 else 0
        )
        util = [g[3] for s in active for g in s["gpus"]]
        memory = [g[1] / g[2] for s in active for g in s["gpus"]]
        mean_util = statistics.mean(util) if util else None
        mean_memory = statistics.mean(memory) if memory else None
        flags = []
        if span >= 120:
            if mean_util < 50:
                flags.append("Investigate sustained GPU utilization below 50 percent")
            if mean_memory < 0.5:
                flags.append(
                    "Benchmark larger microbatch; memory usage below 50 percent"
                )
        result = {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "devices": self.devices,
            "window_seconds": span,
            "mean_training_gpu_utilization": mean_util,
            "mean_training_memory_fraction": mean_memory,
            "peak_used_mib": self.peak_mib,
            "action_required": flags,
            "last_error": self.error,
            "latest": self.samples[-1] if self.samples else None,
        }
        if span and active[-1]["step"] > active[0]["step"]:
            seconds = span / (active[-1]["step"] - active[0]["step"])
            result.update(
                sustained_seconds_per_step=seconds,
                remaining_training_hours=seconds
                * (active[-1]["total_steps"] - active[-1]["step"])
                / 3600,
            )
        path = self.root / "resource_usage.json"
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(path)

    def loop(self):
        while True:
            try:
                sample = self.sample()
                self.samples.append(sample)
                self.peak_mib = max(self.peak_mib, *(g[1] for g in sample["gpus"]))
                with (self.root / "gpu_samples.jsonl").open("a") as handle:
                    handle.write(json.dumps(sample) + "\n")
                self.error = None
                self.summarize()
            except (
                OSError,
                ValueError,
                AssertionError,
                subprocess.SubprocessError,
            ) as error:
                self.error = repr(error)
            if self.stop.wait(self.interval):
                return
