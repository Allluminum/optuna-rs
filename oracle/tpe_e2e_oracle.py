#!/usr/bin/env python3
"""End-to-end validation: run TPE loop in Python Optuna, dump trial history."""
import json
import sys
import optuna
from optuna.samplers import TPESampler

# Same search space as Rust test.
SPACE = {
    "x": {"type": "float", "min": 0.0, "max": 10.0},
    "y": {"type": "categorical", "values": ["a", "b", "c"]},
}

N_TRIALS = 30
N_STARTUP = 5
SEED = 42

def objective(trial):
    x = trial.suggest_float("x", 0.0, 10.0)
    y = trial.suggest_categorical("y", ["a", "b", "c"])
    # Objective: maximize -(x-7)^2 + y_bonus
    y_bonus = {"a": 0.0, "b": 1.0, "c": -1.0}[y]
    return -((x - 7.0) ** 2) + y_bonus

sampler = TPESampler(seed=SEED, constant_liar=True, n_startup_trials=N_STARTUP)
study = optuna.create_study(direction="maximize", sampler=sampler)
study.optimize(objective, n_trials=N_TRIALS)

# Dump trial history.
trials = []
for t in study.trials:
    if t.state == optuna.trial.TrialState.COMPLETE:
        trials.append({
            "number": t.number,
            "params": t.params,
            "value": t.value,
        })

result = {
    "seed": SEED,
    "n_trials": N_TRIALS,
    "n_startup": N_STARTUP,
    "best_value": study.best_value,
    "best_params": dict(study.best_params),
    "trials": trials,
}

print(json.dumps(result, indent=2))
