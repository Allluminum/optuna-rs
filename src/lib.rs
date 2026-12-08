//! # optuna-rs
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
//! - [`adapter`] — `RustTpeOptimizer`: JSON search space in, named params out
//!
//! The TPE components are tested against values produced by Python Optuna 4.9
//! (`oracle/` scripts). The other samplers follow Optuna's algorithms but are
//! not numerically cross-checked against it.
//!
//! Set `TPE_PROFILE=1` to print per-call timings to stderr.

use std::sync::OnceLock;

pub mod adapter;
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

/// Returns true when `TPE_PROFILE=1` is set in the environment.
/// Cached on first call for near-zero overhead on subsequent checks.
pub fn tpe_profile_enabled() -> bool {
    static TPE_PROFILE: OnceLock<bool> = OnceLock::new();
    *TPE_PROFILE.get_or_init(|| std::env::var("TPE_PROFILE").is_ok())
}
