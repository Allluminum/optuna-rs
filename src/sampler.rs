//! TPE sampler — port of `sampler.py` (single-objective subset).
//!
//! Splits trials into "below" (good) and "above" (bad), builds Parzen estimators
//! for each, samples candidates from "below", and picks the one with the best
//! acquisition function value (log l(x) - log g(x)).

use crate::parzen_estimator::{
    default_weights, Distribution, ParzenEstimator, ParzenEstimatorParameters,
};
use crate::tpe_profile_enabled;
use rand::Rng;

/// Default gamma function: min(ceil(0.1 * n), 25).
pub fn default_gamma(x: usize) -> usize {
    ((0.1 * x as f64).ceil() as usize).min(25)
}

/// Hyperopt gamma function: min(ceil(0.25 * sqrt(n)), 25).
pub fn hyperopt_default_gamma(x: usize) -> usize {
    ((0.25 * (x as f64).sqrt()).ceil() as usize).min(25)
}

/// Trial state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrialState {
    Running,
    Complete,
    Pruned,
    Fail,
}

/// A single trial in the study.
#[derive(Clone, Debug)]
pub struct Trial {
    pub number: usize,
    pub state: TrialState,
    /// Objective value (None if not complete).
    pub value: Option<f64>,
    /// Parameter values in internal representation (categorical = index, numerical = value).
    pub params: Vec<f64>,
}

impl Trial {
    pub fn new(number: usize, n_params: usize) -> Self {
        Self {
            number,
            state: TrialState::Running,
            value: None,
            params: vec![0.0; n_params],
        }
    }
}

/// TPE sampler configuration.
#[derive(Clone)]
pub struct TpeSamplerConfig {
    pub n_startup_trials: usize,
    pub n_ei_candidates: usize,
    /// Cap the number of "above" trials used to build the upper Parzen estimator.
    /// Keeps ask time bounded for long runs without losing much signal, because
    /// the most informative above-trials are those just above the split.
    pub n_max_above: usize,
    pub gamma: fn(usize) -> usize,
    pub prior_weight: f64,
    pub consider_magic_clip: bool,
    pub consider_endpoints: bool,
    pub multivariate: bool,
    pub constant_liar: bool,
    /// Seed for the RNG.
    pub seed: u64,
}

impl Default for TpeSamplerConfig {
    fn default() -> Self {
        Self {
            n_startup_trials: 10,
            n_ei_candidates: 24,
            n_max_above: 100,
            gamma: default_gamma,
            prior_weight: 1.0,
            consider_magic_clip: true,
            consider_endpoints: false,
            multivariate: false,
            constant_liar: false,
            seed: 0,
        }
    }
}

/// TPE sampler for single-objective optimization.
pub struct TpeSampler {
    config: TpeSamplerConfig,
    params: ParzenEstimatorParameters,
}

impl TpeSampler {
    pub fn new(config: TpeSamplerConfig) -> Self {
        let params = ParzenEstimatorParameters {
            prior_weight: config.prior_weight,
            consider_magic_clip: config.consider_magic_clip,
            consider_endpoints: config.consider_endpoints,
            multivariate: config.multivariate,
            weights: default_weights,
        };
        Self { config, params }
    }

    /// Sample the next set of parameters given completed trials.
    ///
    /// `trials` = all trials (complete + running if constant_liar).
    /// `search_space` = distribution for each parameter.
    /// Returns the sampled parameter vector (internal representation).
    pub fn sample(
        &self,
        trials: &[Trial],
        search_space: &[Distribution],
        param_names: &[String],
        rng: &mut impl Rng,
    ) -> Vec<f64> {
        let t_total = std::time::Instant::now();

        // Filter to relevant trials (complete + pruned, or + running if constant_liar).
        let t_filter = std::time::Instant::now();
        let relevant: Vec<&Trial> = trials
            .iter()
            .filter(|t| {
                t.state == TrialState::Complete
                    || t.state == TrialState::Pruned
                    || (self.config.constant_liar && t.state == TrialState::Running)
            })
            .collect();
        let filter_us = t_filter.elapsed().as_micros();

        // If not enough trials, return empty (caller does random sampling).
        let n_non_running = relevant.iter().filter(|t| t.state != TrialState::Running).count();
        if n_non_running < self.config.n_startup_trials {
            return vec![];
        }

        // Split into below (good) and above (bad).
        let t_split = std::time::Instant::now();
        let n = n_non_running;
        let n_below = (self.config.gamma)(n);
        let (below, above) = self.split_trials(&relevant, n_below, self.config.n_max_above);
        let split_us = t_split.elapsed().as_micros();

        // Build Parzen estimators.
        let t_build = std::time::Instant::now();
        let mpe_below = self.build_parzen_estimator(&below, search_space, param_names);
        let build_below_us = t_build.elapsed().as_micros();

        let t_build2 = std::time::Instant::now();
        let mpe_above = self.build_parzen_estimator(&above, search_space, param_names);
        let build_above_us = t_build2.elapsed().as_micros();

        // Sample n_ei_candidates from below estimator.
        let t_sample = std::time::Instant::now();
        let samples = mpe_below.sample(rng, self.config.n_ei_candidates);
        let sample_us = t_sample.elapsed().as_micros();

        // Compute acquisition function: log l(x) - log g(x).
        let t_logpdf = std::time::Instant::now();
        let log_l = mpe_below.log_pdf(&samples);
        let log_g = mpe_above.log_pdf(&samples);
        let logpdf_us = t_logpdf.elapsed().as_micros();

        // Pick the best candidate.
        let t_select = std::time::Instant::now();
        let mut best_idx = 0;
        let mut best_acq = f64::NEG_INFINITY;
        for i in 0..samples.len() {
            let acq = log_l[i] - log_g[i];
            if acq > best_acq {
                best_acq = acq;
                best_idx = i;
            }
        }
        let select_us = t_select.elapsed().as_micros();
        let total_us = t_total.elapsed().as_micros();

        let tpe_prof = tpe_profile_enabled();
        if tpe_prof {
            eprintln!(
                "[tpe-profile] sample total={}μs filter={} split={} build_below={} build_above={} sample={} logpdf={} select={} n={} below={} above={} cand={}",
                total_us, filter_us, split_us, build_below_us, build_above_us, sample_us, logpdf_us, select_us,
                relevant.len(), below.len(), above.len(), samples.len()
            );
        } else if std::env::var("TPE_TIMING").is_ok() && relevant.len() % 50 == 0 {
            eprintln!("[tpe] n={} below={} above={} build={}μs sample={}μs logpdf={}μs",
                relevant.len(), below.len(), above.len(), build_below_us + build_above_us, sample_us, logpdf_us);
        }

        samples[best_idx].clone()
    }

    /// Split trials into "below" (good) and "above" (bad) based on objective value.
    ///
    /// For single-objective minimization: below = trials with lowest values.
    /// For maximization: below = trials with highest values.
    /// `n_max_above` caps the number of completed above trials kept; this keeps
    /// the upper Parzen estimator small for long runs. Running trials are always
    /// appended on top of the cap.
    pub fn split_trials<'a>(
        &self,
        trials: &[&'a Trial],
        n_below: usize,
        n_max_above: usize,
    ) -> (Vec<&'a Trial>, Vec<&'a Trial>) {
        // Separate running trials (always go to "above").
        let mut running: Vec<&Trial> = Vec::new();
        let mut complete: Vec<&Trial> = Vec::new();

        for &t in trials {
            if t.state == TrialState::Running {
                running.push(t);
            } else {
                complete.push(t);
            }
        }

        // Sort complete trials by value (ascending = minimization).
        // TODO: support maximization via config.
        complete.sort_by(|a, b| {
            a.value
                .partial_cmp(&b.value)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let n_below = n_below.min(complete.len());
        let n_above_end = n_below.saturating_add(n_max_above).min(complete.len());
        let below: Vec<&Trial> = complete[..n_below].to_vec();
        let mut above: Vec<&Trial> = complete[n_below..n_above_end].to_vec();
        above.extend(running);

        (below, above)
    }

    /// Build a Parzen estimator from a set of trials.
    fn build_parzen_estimator(
        &self,
        trials: &[&Trial],
        search_space: &[Distribution],
        param_names: &[String],
    ) -> ParzenEstimator {
        // Extract observations: observations[param_idx] = vec of values.
        let n_params = search_space.len();
        let mut observations: Vec<Vec<f64>> = vec![Vec::new(); n_params];

        for t in trials {
            for (i, &val) in t.params.iter().enumerate() {
                observations[i].push(val);
            }
        }

        ParzenEstimator::new(&observations, search_space, param_names, &self.params, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn make_trial(number: usize, value: f64, n_params: usize) -> Trial {
        Trial {
            number,
            state: TrialState::Complete,
            value: Some(value),
            params: vec![value; n_params],
        }
    }

    #[test]
    fn test_gamma_functions() {
        assert_eq!(default_gamma(0), 0);
        assert_eq!(default_gamma(10), 1);
        assert_eq!(default_gamma(100), 10);
        assert_eq!(default_gamma(300), 25); // capped
        assert_eq!(hyperopt_default_gamma(100), 3);
        assert_eq!(hyperopt_default_gamma(10000), 25); // capped
    }

    #[test]
    fn test_startup_returns_empty() {
        let sampler = TpeSampler::new(TpeSamplerConfig {
            n_startup_trials: 5,
            ..Default::default()
        });
        let trials: Vec<Trial> = (0..4)
            .map(|i| make_trial(i, i as f64, 1))
            .collect();
        let search_space = vec![Distribution::Float { low: 0.0, high: 10.0, log: false }];
        let param_names = vec!["x".to_string()];
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let result = sampler.sample(&trials, &search_space, &param_names, &mut rng);
        assert!(result.is_empty(), "should return empty during startup");
    }

    #[test]
    fn test_sample_after_startup() {
        let sampler = TpeSampler::new(TpeSamplerConfig {
            n_startup_trials: 5,
            n_ei_candidates: 24,
            ..Default::default()
        });
        let trials: Vec<Trial> = (0..10)
            .map(|i| make_trial(i, i as f64, 1))
            .collect();
        let search_space = vec![Distribution::Float { low: 0.0, high: 10.0, log: false }];
        let param_names = vec!["x".to_string()];
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        let result = sampler.sample(&trials, &search_space, &param_names, &mut rng);
        assert_eq!(result.len(), 1);
        assert!(result[0] >= 0.0 && result[0] <= 10.0, "sample out of bounds: {}", result[0]);
    }

    #[test]
    fn test_split_trials_minimization() {
        let sampler = TpeSampler::new(TpeSamplerConfig::default());
        let trials: Vec<Trial> = vec![
            make_trial(0, 5.0, 1),
            make_trial(1, 1.0, 1),
            make_trial(2, 3.0, 1),
            make_trial(3, 2.0, 1),
            make_trial(4, 4.0, 1),
        ];
        let refs: Vec<&Trial> = trials.iter().collect();
        let (below, above) = sampler.split_trials(&refs, 2, usize::MAX);

        // Below should be the 2 lowest values: 1.0 and 2.0
        assert_eq!(below.len(), 2);
        assert_eq!(below[0].value, Some(1.0));
        assert_eq!(below[1].value, Some(2.0));
        // Above should be the rest: 3.0, 4.0, 5.0
        assert_eq!(above.len(), 3);
    }

    #[test]
    fn test_constant_liar_running_in_above() {
        let sampler = TpeSampler::new(TpeSamplerConfig {
            constant_liar: true,
            n_startup_trials: 2,
            ..Default::default()
        });
        let mut trials: Vec<Trial> = vec![
            make_trial(0, 1.0, 1),
            make_trial(1, 2.0, 1),
            make_trial(2, 3.0, 1),
        ];
        // Make trial 2 running.
        trials[2].state = TrialState::Running;
        trials[2].value = None;

        let refs: Vec<&Trial> = trials.iter().collect();
        let (below, above) = sampler.split_trials(&refs, 1, usize::MAX);

        // Below = 1 trial with lowest value (1.0)
        assert_eq!(below.len(), 1);
        assert_eq!(below[0].value, Some(1.0));
        // Above = 1 complete (2.0) + 1 running
        assert_eq!(above.len(), 2);
        assert!(above.iter().any(|t| t.state == TrialState::Running));
    }

    #[test]
    fn test_deterministic_with_seed() {
        let config = TpeSamplerConfig {
            n_startup_trials: 3,
            ..Default::default()
        };
        let sampler = TpeSampler::new(config);
        let trials: Vec<Trial> = (0..10)
            .map(|i| make_trial(i, (i as f64) * 0.5, 1))
            .collect();
        let search_space = vec![Distribution::Float { low: 0.0, high: 10.0, log: false }];
        let param_names = vec!["x".to_string()];

        let mut rng1 = rand::rngs::StdRng::seed_from_u64(123);
        let mut rng2 = rand::rngs::StdRng::seed_from_u64(123);

        let r1 = sampler.sample(&trials, &search_space, &param_names, &mut rng1);
        let r2 = sampler.sample(&trials, &search_space, &param_names, &mut rng2);

        assert_eq!(r1, r2, "same seed should produce same result");
    }
}
