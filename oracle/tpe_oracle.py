#!/usr/bin/env python3
"""Golden test oracle: dump ParzenEstimator internals for Rust comparison."""
import numpy as np
from optuna import distributions
from optuna.samplers._tpe.parzen_estimator import _ParzenEstimator, _ParzenEstimatorParameters
from optuna.samplers._tpe.sampler import default_weights

# Test case: 4 float observations in [0, 10]
SEARCH_SPACE = {
    "x": distributions.FloatDistribution(0.0, 10.0),
}
SAMPLES = {
    "x": np.array([1.0, 2.0, 3.0, 4.0]),
}

parameters = _ParzenEstimatorParameters(
    prior_weight=1.0,
    consider_magic_clip=True,
    consider_endpoints=False,
    weights=default_weights,
    multivariate=False,
    categorical_distance_func={},
)

mpe = _ParzenEstimator(SAMPLES, SEARCH_SPACE, parameters)

print("=== Mixture weights ===")
print(repr(mpe._mixture_distribution.weights))

print("\n=== Per-param distributions ===")
for i, (name, d) in enumerate(zip(SEARCH_SPACE, mpe._mixture_distribution.distributions)):
    print(f"\n--- param {i}: {name} ({type(d).__name__}) ---")
    print(f"  mu:    {repr(np.asarray(d.mu))}")
    print(f"  sigma: {repr(np.asarray(d.sigma))}")
    if hasattr(d, 'low'):
        print(f"  low:   {d.low}")
    if hasattr(d, 'high'):
        print(f"  high:  {d.high}")
    if hasattr(d, 'step'):
        print(f"  step:  {d.step}")

print("\n=== Samples (seed=42, n=10) ===")
rng = np.random.RandomState(42)
samples = mpe.sample(rng, 10)
print(repr(samples["x"]))

print("\n=== log_pdf of samples ===")
lp = mpe.log_pdf(samples)
print(repr(lp))
