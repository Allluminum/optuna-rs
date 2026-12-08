#!/usr/bin/env python3
"""Oracle for test_init_parzen_estimator — all 7 distribution types."""
import json
import numpy as np
from optuna import distributions
from optuna.samplers._tpe.parzen_estimator import _ParzenEstimator, _ParzenEstimatorParameters

SEARCH_SPACE = {
    "a": distributions.FloatDistribution(1.0, 100.0),
    "b": distributions.FloatDistribution(1.0, 100.0, log=True),
    "c": distributions.FloatDistribution(1.0, 100.0, step=3.0),
    "d": distributions.IntDistribution(1, 100),
    "e": distributions.IntDistribution(1, 100, log=True),
    "f": distributions.CategoricalDistribution(["x", "y", "z"]),
    "g": distributions.CategoricalDistribution([0.0, float("inf"), float("nan"), None]),
}

SAMPLES = {
    "a": np.array([1.0]),
    "b": np.array([1.0]),
    "c": np.array([1.0]),
    "d": np.array([1]),
    "e": np.array([1]),
    "f": np.array([1]),
    "g": np.array([1]),
}

parameters = _ParzenEstimatorParameters(
    prior_weight=1.0,
    consider_magic_clip=False,
    consider_endpoints=False,
    weights=lambda x: np.arange(x) + 1.0,
    multivariate=True,
    categorical_distance_func={},
)

mpe = _ParzenEstimator(SAMPLES, SEARCH_SPACE, parameters)

result = {
    "weights": mpe._mixture_distribution.weights.tolist(),
    "distributions": [],
}

for name, d in zip(SEARCH_SPACE, mpe._mixture_distribution.distributions):
    entry = {
        "name": name,
        "type": type(d).__name__,
    }
    if hasattr(d, "mu"):
        entry["mu"] = np.asarray(d.mu).tolist()
    if hasattr(d, "sigma"):
        entry["sigma"] = np.asarray(d.sigma).tolist()
    if hasattr(d, "low"):
        entry["low"] = d.low
    if hasattr(d, "high"):
        entry["high"] = d.high
    if hasattr(d, "step"):
        entry["step"] = d.step
    if hasattr(d, "weights"):
        entry["weights"] = np.asarray(d.weights).tolist()
    result["distributions"].append(entry)

print(json.dumps(result, indent=2, default=str))
