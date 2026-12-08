#!/usr/bin/env python3
"""Oracle for test_calculate — sigma computation with different flags."""
import json
import numpy as np
from optuna import distributions
from optuna.samplers._tpe.parzen_estimator import _ParzenEstimator, _ParzenEstimatorParameters
from optuna.samplers._tpe.sampler import default_weights

test_cases = [
    # (mus, magic_clip, endpoints, label)
    ([], False, True, "empty_endpoints"),
    ([0.4], False, True, "single_04_endpoints"),
    ([-0.4], False, True, "single_m04_endpoints"),
    ([-0.3, 0.3], False, True, "two_endpoints"),
    ([-0.3, 0.3], False, False, "two_no_endpoints"),
    ([-0.4, 0.4, 0.41, 0.42], False, True, "four_endpoints"),
    ([-0.4, 0.4, 0.41, 0.42], True, True, "four_magic_endpoints"),
]

results = []
for mus, magic_clip, endpoints, label in test_cases:
    parameters = _ParzenEstimatorParameters(
        prior_weight=1.0,
        consider_magic_clip=magic_clip,
        consider_endpoints=endpoints,
        weights=default_weights,
        multivariate=True,
        categorical_distance_func={},
    )
    mpe = _ParzenEstimator(
        {"a": np.asarray(mus)},
        {"a": distributions.FloatDistribution(-1.0, 1.0)},
        parameters,
    )
    d = mpe._mixture_distribution
    results.append({
        "label": label,
        "mus_input": mus,
        "magic_clip": magic_clip,
        "endpoints": endpoints,
        "weights": d.weights.tolist(),
        "mu": np.asarray(d.distributions[0].mu).tolist(),
        "sigma": np.asarray(d.distributions[0].sigma).tolist(),
    })

print(json.dumps(results, indent=2))
