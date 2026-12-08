//! Parzen estimator (KDE) — port of `parzen_estimator.py`.
//!
//! Builds a mixture of product distributions from observations, splitting
//! each parameter into the appropriate distribution type (categorical,
//! truncated normal, discrete, log-scale).

use crate::distributions::{BatchedDistribution, MixtureOfProductDistribution};

const EPS: f64 = 1e-12;

/// Search space distribution type for a single parameter.
#[derive(Clone, Debug)]
pub enum Distribution {
    /// Continuous float in [low, high].
    Float { low: f64, high: f64, log: bool },
    /// Integer in [low, high] with optional step.
    Int { low: f64, high: f64, step: f64, log: bool },
    /// Categorical with `n_choices` options.
    Categorical { n_choices: usize },
}

impl Distribution {
    /// Convert an external parameter value to internal representation.
    /// Categorical: string → index. Numerical: value as-is.
    pub fn to_internal(&self, external: &serde_json::Value) -> f64 {
        match self {
            Distribution::Float { .. } | Distribution::Int { .. } => {
                external.as_f64().unwrap_or(0.0)
            }
            Distribution::Categorical { n_choices } => {
                // External is a string; we expect the index to be encoded as a number
                // or we map the string. For simplicity, we expect numeric index here.
                // The study wrapper handles string→index mapping.
                external.as_f64().unwrap_or(0.0)
            }
        }
    }

    /// Convert internal representation back to external.
    pub fn to_external(&self, internal: f64) -> serde_json::Value {
        match self {
            Distribution::Float { .. } => serde_json::Value::from(internal),
            Distribution::Int { .. } => serde_json::Value::from(internal as i64),
            Distribution::Categorical { .. } => serde_json::Value::from(internal as i64),
        }
    }
}

/// Parameters controlling the Parzen estimator construction.
#[derive(Clone, Debug)]
pub struct ParzenEstimatorParameters {
    pub prior_weight: f64,
    pub consider_magic_clip: bool,
    pub consider_endpoints: bool,
    pub multivariate: bool,
    /// Weights function: given n observations, return weight for each.
    /// We use a boxed function matching Optuna's `default_weights`.
    pub weights: WeightFunc,
}

/// Weight function type.
pub type WeightFunc = fn(usize) -> Vec<f64>;

/// Default weights function from Optuna.
pub fn default_weights(x: usize) -> Vec<f64> {
    if x == 0 {
        return vec![];
    }
    if x < 25 {
        return vec![1.0; x];
    }
    // ramp = linspace(1/x, 1, x-25), flat = ones(25)
    let ramp_len = x - 25;
    let mut result = Vec::with_capacity(x);
    for i in 0..ramp_len {
        // ramp_len == 1: linspace over a single point returns the start (1/x);
        // naive i/(ramp_len-1) would be 0/0 = NaN and poison the weights.
        let t = if ramp_len == 1 {
            0.0
        } else {
            i as f64 / (ramp_len - 1) as f64
        };
        result.push(1.0 / x as f64 + (1.0 - 1.0 / x as f64) * t);
    }
    for _ in 0..25 {
        result.push(1.0);
    }
    result
}

/// Parzen estimator: a mixture of product distributions built from observations.
pub struct ParzenEstimator {
    pub mixture: MixtureOfProductDistribution,
    pub search_space: Vec<Distribution>,
    pub param_names: Vec<String>,
}

impl ParzenEstimator {
    /// Build a Parzen estimator from observations.
    ///
    /// `observations[param_idx]` = vector of internal representation values for that param.
    /// `search_space[param_idx]` = distribution for that param.
    /// `param_names[param_idx]` = name of that param.
    /// `predetermined_weights` = optional weights for each observation (used for multi-objective,
    ///   not used in our single-objective case).
    pub fn new(
        observations: &[Vec<f64>],
        search_space: &[Distribution],
        param_names: &[String],
        parameters: &ParzenEstimatorParameters,
        predetermined_weights: Option<&[f64]>,
    ) -> Self {
        let n_obs = observations.first().map(|v| v.len()).unwrap_or(0);

        // Compute weights.
        let mut weights = match predetermined_weights {
            Some(w) => w.to_vec(),
            None => (parameters.weights)(n_obs),
        };

        // Add prior weight.
        if n_obs == 0 {
            weights = vec![1.0];
        } else {
            weights.push(parameters.prior_weight);
        }

        // Normalize.
        let total: f64 = weights.iter().sum();
        for w in weights.iter_mut() {
            *w /= total;
        }

        // Build per-parameter distributions.
        let distributions: Vec<BatchedDistribution> = search_space
            .iter()
            .enumerate()
            .map(|(i, dist)| {
                Self::calculate_distributions(
                    &observations[i],
                    dist,
                    parameters,
                    search_space.len(),
                )
            })
            .collect();

        let mixture = MixtureOfProductDistribution { weights, distributions };

        Self {
            mixture,
            search_space: search_space.to_vec(),
            param_names: param_names.to_vec(),
        }
    }

    /// Sample from the Parzen estimator.
    /// Returns a vector of `batch_size` samples, each a vector of param values.
    pub fn sample(&self, rng: &mut impl rand::Rng, batch_size: usize) -> Vec<Vec<f64>> {
        self.mixture.sample(rng, batch_size)
    }

    /// Compute log-pdf of samples under this estimator.
    pub fn log_pdf(&self, samples: &[Vec<f64>]) -> Vec<f64> {
        self.mixture.log_pdf(samples)
    }

    fn calculate_distributions(
        observations: &[f64],
        dist: &Distribution,
        parameters: &ParzenEstimatorParameters,
        n_params: usize,
    ) -> BatchedDistribution {
        match dist {
            Distribution::Categorical { n_choices } => {
                Self::calculate_categorical(observations, *n_choices, parameters)
            }
            Distribution::Float { low, high, log } => {
                Self::calculate_numerical(observations, *low, *high, 0.0, *log, parameters, n_params)
            }
            Distribution::Int { low, high, step, log } => {
                Self::calculate_numerical(observations, *low, *high, *step, *log, parameters, n_params)
            }
        }
    }

    fn calculate_categorical(
        observations: &[f64],
        n_choices: usize,
        parameters: &ParzenEstimatorParameters,
    ) -> BatchedDistribution {
        if observations.is_empty() {
            return BatchedDistribution::Categorical {
                weights: vec![vec![1.0 / n_choices as f64; n_choices]],
            };
        }

        let n_kernels = observations.len() + 1; // +1 for prior
        let mut weights = vec![vec![parameters.prior_weight / n_kernels as f64; n_choices]; n_kernels];

        for (i, &obs) in observations.iter().enumerate() {
            let idx = obs as usize;
            if idx < n_choices {
                weights[i][idx] += 1.0;
            }
        }

        // Normalize each row.
        for row in weights.iter_mut() {
            let sum: f64 = row.iter().sum();
            if sum > 0.0 {
                for w in row.iter_mut() {
                    *w /= sum;
                }
            }
        }

        BatchedDistribution::Categorical { weights }
    }

    fn calculate_numerical(
        observations: &[f64],
        low: f64,
        high: f64,
        step: f64,
        log: bool,
        parameters: &ParzenEstimatorParameters,
        n_params: usize,
    ) -> BatchedDistribution {
        // Adjust bounds for stepped distributions.
        let (mut eff_low, mut eff_high) = (low, high);
        if step > 0.0 {
            eff_low -= step / 2.0;
            eff_high += step / 2.0;
        }

        // Transform observations for log scale.
        let mus: Vec<f64> = if log {
            observations.iter().map(|&x| x.ln()).collect()
        } else {
            observations.to_vec()
        };

        let (log_low, log_high) = if log {
            (eff_low.ln(), eff_high.ln())
        } else {
            (eff_low, eff_high)
        };

        // Compute sigmas.
        let sigmas = Self::compute_sigmas(&mus, log_low, log_high, parameters, n_params);

        // Append prior: mu = (low+high)/2, sigma = (high-low).
        let mut all_mus = mus.clone();
        all_mus.push(0.5 * (log_low + log_high));
        let mut all_sigmas = sigmas;
        all_sigmas.push(log_high - log_low);

        // Build the appropriate distribution type.
        if step == 0.0 {
            if log {
                BatchedDistribution::TruncLogNorm {
                    mus: all_mus,
                    sigmas: all_sigmas,
                    low,
                    high,
                }
            } else {
                BatchedDistribution::TruncNorm {
                    mus: all_mus,
                    sigmas: all_sigmas,
                    low,
                    high,
                }
            }
        } else {
            if log {
                BatchedDistribution::DiscreteTruncLogNorm {
                    mus: all_mus,
                    sigmas: all_sigmas,
                    low,
                    high,
                    step,
                }
            } else {
                BatchedDistribution::DiscreteTruncNorm {
                    mus: all_mus,
                    sigmas: all_sigmas,
                    low,
                    high,
                    step,
                }
            }
        }
    }

    fn compute_sigmas(
        mus: &[f64],
        low: f64,
        high: f64,
        parameters: &ParzenEstimatorParameters,
        n_params: usize,
    ) -> Vec<f64> {
        if parameters.multivariate {
            // Multivariate: single sigma for all observations.
            let n = mus.len().max(1) as f64;
            let mut sigma = 0.2 * n.powf(-1.0 / (n_params as f64 + 4.0)) * (high - low);

            // Apply magic_clip (min/max sigma clamp) even in multivariate mode.
            let maxsigma = high - low;
            let minsigma = if parameters.consider_magic_clip {
                let n_kernels = mus.len() + 1;
                (high - low) / (100.0_f64).min(1.0 + n_kernels as f64)
            } else {
                EPS
            };
            sigma = sigma.clamp(minsigma, maxsigma);

            return vec![sigma; mus.len()];
        }

        // Non-multivariate: per-observation sigma based on neighbor distances.
        if mus.is_empty() {
            return vec![];
        }

        // Sort mus and compute sigma from neighbor distances.
        let mut sorted_indices: Vec<usize> = (0..mus.len()).collect();
        sorted_indices.sort_by(|&a, &b| mus[a].partial_cmp(&mus[b]).unwrap());

        let sorted_mus: Vec<f64> = sorted_indices.iter().map(|&i| mus[i]).collect();

        // sorted_mus_with_endpoints = [low, sorted_mus..., high]
        let mut with_endpoints = Vec::with_capacity(mus.len() + 2);
        with_endpoints.push(low);
        with_endpoints.extend(sorted_mus.iter());
        with_endpoints.push(high);

        // sorted_sigmas[i] = max(with_endpoints[i+1] - with_endpoints[i],
        //                         with_endpoints[i+2] - with_endpoints[i+1])
        let mut sorted_sigmas = Vec::with_capacity(mus.len());
        for i in 0..mus.len() {
            let left = with_endpoints[i + 1] - with_endpoints[i];
            let right = with_endpoints[i + 2] - with_endpoints[i + 1];
            sorted_sigmas.push(left.max(right));
        }

        // Adjust endpoints if not consider_endpoints.
        if !parameters.consider_endpoints && with_endpoints.len() >= 4 {
            sorted_sigmas[0] = with_endpoints[2] - with_endpoints[1];
            let n = sorted_sigmas.len();
            sorted_sigmas[n - 1] = with_endpoints[n] - with_endpoints[n - 1];
        }

        // Unsort sigmas back to original order.
        let mut sigmas = vec![0.0; mus.len()];
        for (sorted_pos, &orig_idx) in sorted_indices.iter().enumerate() {
            sigmas[orig_idx] = sorted_sigmas[sorted_pos];
        }

        // Clip sigmas.
        let maxsigma = high - low;
        let minsigma = if parameters.consider_magic_clip {
            let n_kernels = mus.len() + 1;
            (high - low) / (100.0_f64).min(1.0 + n_kernels as f64)
        } else {
            EPS
        };

        for s in sigmas.iter_mut() {
            *s = s.clamp(minsigma, maxsigma);
        }

        sigmas
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn default_params() -> ParzenEstimatorParameters {
        ParzenEstimatorParameters {
            prior_weight: 1.0,
            consider_magic_clip: true,
            consider_endpoints: false,
            multivariate: false,
            weights: default_weights,
        }
    }

    #[test]
    fn test_empty_observations() {
        let params = default_params();
        let observations = vec![vec![]];
        let search_space = vec![Distribution::Float { low: -5.0, high: 5.0, log: false }];
        let param_names = vec!["x".to_string()];

        let pe = ParzenEstimator::new(&observations, &search_space, &param_names, &params, None);

        // With no observations, should have 1 kernel (prior only).
        assert_eq!(pe.mixture.weights.len(), 1);
        // Sampling should produce values in [-5, 5].
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let samples = pe.sample(&mut rng, 100);
        for s in &samples {
            assert!(s[0] >= -5.0 && s[0] <= 5.0, "sample out of bounds: {}", s[0]);
        }
    }

    #[test]
    fn test_categorical_estimator() {
        let params = default_params();
        let observations = vec![vec![0.0, 1.0, 0.0, 2.0]]; // 4 observations
        let search_space = vec![Distribution::Categorical { n_choices: 3 }];
        let param_names = vec!["cat".to_string()];

        let pe = ParzenEstimator::new(&observations, &search_space, &param_names, &params, None);

        // 4 observations + 1 prior = 5 kernels.
        assert_eq!(pe.mixture.weights.len(), 5);

        // Sample should always produce valid category indices.
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let samples = pe.sample(&mut rng, 1000);
        for s in &samples {
            let idx = s[0] as usize;
            assert!(idx < 3, "category index {} out of range", idx);
        }
    }

    #[test]
    fn test_numerical_estimator_with_observations() {
        let params = default_params();
        let observations = vec![vec![1.0, 2.0, 3.0, 4.0]];
        let search_space = vec![Distribution::Float { low: 0.0, high: 10.0, log: false }];
        let param_names = vec!["x".to_string()];

        let pe = ParzenEstimator::new(&observations, &search_space, &param_names, &params, None);

        // 4 observations + 1 prior = 5 kernels.
        assert_eq!(pe.mixture.weights.len(), 5);

        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let samples = pe.sample(&mut rng, 1000);
        for s in &samples {
            assert!(s[0] >= 0.0 && s[0] <= 10.0, "sample out of bounds: {}", s[0]);
        }
    }

    #[test]
    fn test_default_weights() {
        assert_eq!(default_weights(0), vec![] as Vec<f64>);
        assert_eq!(default_weights(10), vec![1.0; 10]);
        let w = default_weights(30);
        assert_eq!(w.len(), 30);
        // First 5 should be ramp (increasing), last 25 should be 1.0.
        assert!(w[0] < w[4]);
        assert_eq!(w[5..], vec![1.0; 25]);
    }

    #[test]
    fn test_int_distribution() {
        let params = default_params();
        let observations = vec![vec![2.0, 4.0, 6.0]];
        let search_space = vec![Distribution::Int {
            low: 1.0,
            high: 10.0,
            step: 1.0,
            log: false,
        }];
        let param_names = vec!["n".to_string()];

        let pe = ParzenEstimator::new(&observations, &search_space, &param_names, &params, None);

        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let samples = pe.sample(&mut rng, 100);
        for s in &samples {
            assert!(s[0] >= 1.0 && s[0] <= 10.0, "int sample out of bounds: {}", s[0]);
        }
    }
}
