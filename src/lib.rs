//! # optuna_rs
//!
//! Pure-Rust port of [Optuna](https://github.com/optuna/optuna)'s samplers with an
//! ask/tell API. Unofficial — not affiliated with the Optuna project.
//!
//! ## Modules
//! - [`truncnorm`] — truncated normal math (erf, ndtr, log_ndtr, ndtri_exp, ppf, logpdf)
//! - [`distributions`] — batched distributions and the mixture used by the Parzen estimator
//! - [`parzen_estimator`] — KDE construction from observations (port of `_ParzenEstimator`)
//! - [`sampler`] — `TpeSampler`: good/bad split, Parzen estimators, EI acquisition
//! - [`study`] — `Study`: ask/tell, random start-up trials, constant liar, warm start
//! - [`cmaes`] — CMA-ES sampler
//! - [`gp`] — Gaussian-process sampler (Matérn 5/2, expected improvement)
//! - [`multi_objective`] — NSGA-II and MOTPE with a Pareto front
//! - [`optimizer`] — [`Optimizer`]: JSON search space in, named params out
//!
//! The TPE components are tested against values produced by Python Optuna 4.9
//! (`oracle/` scripts). The other samplers follow Optuna's algorithms but are
//! not numerically cross-checked against it.
//!
//! Build with the `profile` feature to print per-call timings to stderr.
//!
//! ```
//! use optuna_rs::{Optimizer, OptimizerConfig, SamplerKind};
//!
//! let space = serde_json::json!({"x": {"type": "float", "min": -10.0, "max": 10.0}});
//! let config = OptimizerConfig { n_trials: 50, sampler: SamplerKind::Tpe, seed: 1, ..Default::default() };
//! let mut opt = Optimizer::new(&space, config).unwrap();
//! while let Some((params, trial)) = opt.ask().unwrap() {
//!     let x = params["x"].as_f64().unwrap();
//!     opt.tell(trial, -(x - 3.0).powi(2)).unwrap(); // maximised by default
//! }
//! let (best, value) = opt.best_params().unwrap();
//! assert!(value > -1.0, "{best:?}");
//! ```


pub mod optimizer;
pub mod cmaes;
pub mod distributions;
pub mod gp;
pub mod multi_objective;
pub mod parzen_estimator;
pub mod sampler;
pub mod study;
pub mod truncnorm;

#[cfg(test)]
mod e2e_tests;
#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod optuna_compat_tests;

/// True when built with the `profile` feature.
#[inline(always)]
pub(crate) fn tpe_profile_enabled() -> bool {
    cfg!(feature = "profile")
}

pub use optimizer::{Optimizer, OptimizerConfig, Params, SamplerKind, WarmStartEntry};
pub use study::Direction;
