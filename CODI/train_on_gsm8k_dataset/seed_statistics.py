"""Summarize independent seeds separately from hyperparameter-selection seeds."""

from collections import defaultdict
import math
from statistics import mean, stdev


def summarize_seed_results(trials, states):
    completed = [t for t in trials if states[t["id"]].get("status") == "completed"]

    def arm(trial):
        return (
            trial.get("dataset", "commonsense"),
            trial["method"],
            trial["tokens"],
            trial["epochs"],
        )

    tuning = [t for t in completed if t["phase"] in {"coarse", "fine"}]
    rows = []
    for key in sorted({arm(t) for t in tuning}):
        candidates = [t for t in tuning if arm(t) == key]
        best = min(
            candidates,
            key=lambda t: (-states[t["id"]]["accuracy"], t["lambda"], t["radius"]),
        )
        excluded_seeds = {t["seed"] for t in candidates}
        by_seed = defaultdict(list)
        for trial in completed:
            if (
                trial["phase"] == "seed"
                and arm(trial) == key
                and trial["seed"] not in excluded_seeds
                and math.isclose(trial["lambda"], best["lambda"])
                and math.isclose(trial["radius"], best["radius"])
            ):
                by_seed[trial["seed"]].append(states[trial["id"]]["accuracy"])
        values = [mean(by_seed[seed]) for seed in sorted(by_seed)]
        rows.append(
            {
                "dataset": key[0],
                "method": key[1],
                "tokens": key[2],
                "epochs": key[3],
                "lambda": best["lambda"],
                "radius": best["radius"],
                "selection_trial": best["id"],
                "selection_seed": best["seed"],
                "selection_accuracy": states[best["id"]]["accuracy"],
                "excluded_tuning_seeds": sorted(excluded_seeds),
                "replication_seeds": sorted(by_seed),
                "replication_runs": sum(len(group) for group in by_seed.values()),
                "replication_n": len(values),
                "replication_mean_accuracy": mean(values) if values else None,
                "replication_std_accuracy": stdev(values) if len(values) > 1 else None,
            }
        )
    return rows
