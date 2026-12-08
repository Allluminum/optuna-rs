# optuna-rs

[![crates.io](https://img.shields.io/crates/v/optuna-rs.svg)](https://crates.io/crates/optuna-rs)
[![docs.rs](https://img.shields.io/docsrs/optuna-rs)](https://docs.rs/optuna-rs)
[![CI](https://github.com/Allluminum/optuna-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/Allluminum/optuna-rs/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> **Unofficial.** A community port, not affiliated with or endorsed by the Optuna project
> or Preferred Networks.

Pure-Rust port of [Optuna](https://github.com/optuna/optuna)'s samplers with an ask/tell API.
No Python, no IPC — a sampler call is a function call.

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
anyhow = "1"
```

```rust
use optuna_rs::{Direction, Optimizer, OptimizerConfig, SamplerKind};

let space = serde_json::json!({
    "x":    {"type": "float", "min": -10.0, "max": 10.0},           // optional "log", "step"
    "n":    {"type": "int", "min": 1, "max": 20},                    // optional "log", "step"
    "kind": {"type": "categorical", "values": ["a", "b", "c"]},
});
let config = OptimizerConfig {
    n_trials: 200,
    n_startup_trials: 20,
    sampler: SamplerKind::Tpe,          // Tpe | TpeMultivariate | CmaEs | Gp
    direction: Direction::Minimize,     // default: Maximize
    seed: 42,
    ..Default::default()
};
let mut opt = Optimizer::new(&space, config)?;
while let Some((params, trial)) = opt.ask()? {
    let x = params["x"].as_f64().unwrap();
    opt.tell(trial, (x - 3.0).powi(2))?;
}
let (best_params, best_value) = opt.best_params().unwrap();
```

Full example: `cargo run --release --example quickstart`. Minimum supported Rust: 1.71.

### `OptimizerConfig`

| Field | Default | |
|---|---|---|
| `n_trials` | 100 | `ask` returns `None` after this many trials |
| `n_startup_trials` | 10 | random trials before the model is used |
| `sampler` | `Tpe` | also parses from `"tpe"`, `"tpe_mv"`, `"cmaes"`, `"gp"` |
| `direction` | `Maximize` | |
| `seed` | 0 | |
| `n_ei_candidates` | 24 | TPE candidates per ask (as in Optuna) |
| `n_max_above` | 100 | TPE: cap on "bad" trials kept in the model |
| `constant_liar` | `true` | running trials count as worst — for parallel asks |

`opt.warm_start(&[WarmStartEntry { params, value }])` seeds TPE with already evaluated trials
(CMA-ES and GP return an error).

Lower-level API: `study::Study` (ask/tell over `ParamSpec`s with a `TpeSamplerConfig`,
warm start, `tell_fail`) and `multi_objective::MultiObjectiveStudy`
(`tell(trial, &[values])`, `pareto_front()`).

Build with `--features profile` to print per-call sampler timings to stderr.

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
