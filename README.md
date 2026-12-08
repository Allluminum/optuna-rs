# optuna-rs

Pure-Rust port of [Optuna](https://github.com/optuna/optuna)'s samplers with an ask/tell API.
No Python, no IPC — a sampler call is a function call.

> Unofficial. Not affiliated with or endorsed by the Optuna project / Preferred Networks.

## What is inside

| Sampler | Module | Status |
|---|---|---|
| TPE (independent and multivariate), constant liar, prior, magic clip, endpoints | `sampler`, `parzen_estimator`, `distributions`, `truncnorm` | Internals checked against Python Optuna 4.9 (see below) |
| CMA-ES | `cmaes` | Follows Hansen (2016) / Optuna's CmaEsSampler; unit-tested, not cross-checked |
| Gaussian process (Matérn 5/2, EI) | `gp` | Follows Optuna's GPSampler; unit-tested, not cross-checked |
| NSGA-II, MOTPE (multi-objective, Pareto front) | `multi_objective` | Unit-tested, not cross-checked |

Distributions: float (optional `log`, `step`), int (optional `log`, `step`), categorical.

## Quick start

```toml
[dependencies]
optuna-rs = "0.1"
serde_json = "1"
```

```rust
use optuna_rs::adapter::RustTpeOptimizer;

let space = serde_json::json!({
    "x":    {"type": "float", "min": -10.0, "max": 10.0},
    "n":    {"type": "int", "min": 1, "max": 20},
    "kind": {"type": "categorical", "values": ["a", "b", "c"]},
});
// 200 trials, first 20 random, sampler "tpe" | "tpe_mv" | "cmaes" | "gp", no warm start, seed 42.
let mut opt = RustTpeOptimizer::new(&space, 200, 20, "tpe", &[], 42)?;
while let Some((params, trial)) = opt.ask()? {
    let x = params["x"].as_f64().unwrap();
    let value = -(x - 3.0).powi(2);          // the optimizer MAXIMISES
    opt.tell(trial, value)?;
}
let (best_params, best_value) = opt.best_params().unwrap();
```

Full example: `cargo run --release --example quickstart`.

Lower-level API: `study::Study` (ask/tell over `ParamSpec`s with a `TpeSamplerConfig`,
`Direction::Minimize | Maximize`, warm start, `tell_fail`) and
`multi_objective::MultiObjectiveStudy` (`tell(trial, &[values])`, `pareto_front()`).

### Notes on the high-level optimizer

- `RustTpeOptimizer` always maximises and enables `constant_liar`.
- TPE uses `n_ei_candidates = 12` by default (Optuna: 24); override with the `TPE_N_EI` env var.
- Warm start (`WarmStartEntry { params, value }`) seeds the model with known trials.
- `TPE_PROFILE=1` prints per-call timings to stderr.

## Verification against Optuna

`src/optuna_compat_tests.rs` ports Optuna's `test_parzen_estimator.py` / `test_sampler.py`;
`src/golden_tests.rs` compares Parzen estimator weights, means, sigmas and log-densities.
Expected values come from the scripts in `oracle/`, run with Python Optuna 4.9.0:

```sh
pip install optuna==4.9.0 numpy
python oracle/tpe_init_oracle.py      # 7 distribution types
python oracle/tpe_calculate_oracle.py # sigma rules (magic clip / endpoints)
python oracle/tpe_oracle.py           # golden ParzenEstimator internals
python oracle/tpe_e2e_oracle.py       # end-to-end TPE loop reference
```

The random number generator differs from NumPy's, so sampled trial sequences are not
bit-identical to Python Optuna; the deterministic parts (estimator construction,
densities, acquisition) are.

## Origin

Extracted from a production walk-forward optimisation engine, where it replaced a Python
Optuna sidecar process.

## License

MIT. Contains code ported from Optuna (MIT, Copyright (c) 2018 Preferred Networks, Inc.) —
see [LICENSE](LICENSE).
