from pathlib import Path
import sys


HARNESS_DIR = (
    Path(__file__).resolve().parent
    / "experiments"
    / "sircl_failure_analysis"
)
sys.path.insert(0, str(HARNESS_DIR))

import monitor  # noqa: E402


def test_maybe_analyze_runs_only_after_all_evaluations_complete(
    tmp_path,
    monkeypatch,
):
    original_path = tmp_path / "paired_original.json"
    calibrated_path = tmp_path / "paired_calibrated.json"
    monkeypatch.setattr(monitor, "ANALYSIS_PATH", original_path)
    monkeypatch.setattr(
        monitor,
        "CALIBRATED_ANALYSIS_PATH",
        calibrated_path,
    )
    calls = []
    monkeypatch.setattr(
        monitor,
        "run",
        lambda command: calls.append(command),
    )
    jobs = [
        {"stage": "eval", "job_id": "1"},
        {"stage": "eval", "job_id": "2"},
    ]

    monitor.maybe_analyze(
        jobs,
        {
            "1": {"state": "COMPLETED"},
            "2": {"state": "RUNNING"},
        },
    )
    assert calls == []

    monitor.maybe_analyze(
        jobs,
        {
            "1": {"state": "COMPLETED"},
            "2": {"state": "COMPLETED"},
        },
    )
    assert calls == [["bash", str(monitor.SCRIPT_DIR / "run_analysis.sh")]]

    original_path.touch()
    calls.clear()
    monitor.maybe_analyze(
        jobs,
        {
            "1": {"state": "COMPLETED"},
            "2": {"state": "COMPLETED"},
        },
    )
    assert calls, "A partial analysis must be regenerated"

    calibrated_path.touch()
    calls.clear()
    monitor.maybe_analyze(
        jobs,
        {
            "1": {"state": "COMPLETED"},
            "2": {"state": "COMPLETED"},
        },
    )
    assert calls == []
