//! Batched probability distributions for TPE — port of `probability_distributions.py`.
//!
//! Each distribution type holds the parameters for a batch of kernels (one per
//! observation + prior). The `MixtureOfProductDistribution` combines per-parameter
//! distributions into a joint distribution that can be sampled and evaluated.

use crate::tpe_profile_enabled;
use crate::truncnorm;

/// Distribution type for a single parameter.
#[derive(Clone, Debug)]
pub enum BatchedDistribution {
    /// Categorical: weights[k][c] = probability of choice c under kernel k.
    Categorical { weights: Vec<Vec<f64>> },
    /// Truncated normal (continuous, linear scale).
    TruncNorm { mus: Vec<f64>, sigmas: Vec<f64>, low: f64, high: f64 },
    /// Truncated log-normal (continuous, log scale).
    TruncLogNorm { mus: Vec<f64>, sigmas: Vec<f64>, low: f64, high: f64 },
    /// Discrete truncated normal (stepped, linear scale).
    DiscreteTruncNorm { mus: Vec<f64>, sigmas: Vec<f64>, low: f64, high: f64, step: f64 },
    /// Discrete truncated log-normal (stepped, log scale).
    DiscreteTruncLogNorm { mus: Vec<f64>, sigmas: Vec<f64>, low: f64, high: f64, step: f64 },
}

impl BatchedDistribution {
    /// Number of kernels in this distribution.
    pub fn n_kernels(&self) -> usize {
        match self {
            BatchedDistribution::Categorical { weights } => weights.len(),
            BatchedDistribution::TruncNorm { mus, .. }
            | BatchedDistribution::TruncLogNorm { mus, .. }
            | BatchedDistribution::DiscreteTruncNorm { mus, .. }
            | BatchedDistribution::DiscreteTruncLogNorm { mus, .. } => mus.len(),
        }
    }

    /// Short tag for logging.
    pub fn kind(&self) -> &'static str {
        match self {
            BatchedDistribution::Categorical { .. } => "cat",
            BatchedDistribution::TruncNorm { .. } => "tn",
            BatchedDistribution::TruncLogNorm { .. } => "tln",
            BatchedDistribution::DiscreteTruncNorm { .. } => "dtn",
            BatchedDistribution::DiscreteTruncLogNorm { .. } => "dtln",
        }
    }
}

/// Mixture of product distributions — the core TPE model.
///
/// `weights[i]` is the mixture weight for kernel `i`.
/// `distributions[j]` is the per-parameter distribution for parameter `j`.
/// To sample: pick a kernel according to `weights`, then sample each parameter
/// from its distribution under that kernel.
#[derive(Clone, Debug)]
pub struct MixtureOfProductDistribution {
    pub weights: Vec<f64>,
    pub distributions: Vec<BatchedDistribution>,
}

impl MixtureOfProductDistribution {
    /// Sample `batch_size` points from the mixture.
    ///
    /// Returns a matrix of shape `(batch_size, n_params)` where each row is a
    /// sampled point in internal representation (categorical = index, numerical = value).
    pub fn sample(&self, rng: &mut impl rand::Rng, batch_size: usize) -> Vec<Vec<f64>> {
        let t_total = std::time::Instant::now();
        let n_params = self.distributions.len();
        let mut ret = vec![vec![0.0_f64; n_params]; batch_size];

        // Sample active kernel indices according to mixture weights.
        let active_indices = sample_categorical_weights(&self.weights, batch_size, rng);

        // Process each parameter distribution.
        // Collect numerical params for batch truncnorm sampling.
        let mut numerical_params: Vec<usize> = Vec::new();
        let mut log_params: Vec<usize> = Vec::new();
        let mut discrete_params: Vec<usize> = Vec::new();

        for (i, d) in self.distributions.iter().enumerate() {
            let t_param = std::time::Instant::now();
            match d {
                BatchedDistribution::Categorical { weights } => {
                    for (row, &kidx) in active_indices.iter().enumerate() {
                        let rnd_quantile: f64 = rng.gen();
                        let kernel_weights = &weights[kidx];
                        let cum = cumsum(kernel_weights);
                        // Find first index where cum >= rnd_quantile.
                        let mut idx = kernel_weights.len() - 1;
                        for (j, &c) in cum.iter().enumerate() {
                            if rnd_quantile < c {
                                idx = j;
                                break;
                            }
                        }
                        ret[row][i] = idx as f64;
                    }
                }
                BatchedDistribution::TruncNorm { .. } => {
                    numerical_params.push(i);
                }
                BatchedDistribution::TruncLogNorm { .. } => {
                    numerical_params.push(i);
                    log_params.push(i);
                }
                BatchedDistribution::DiscreteTruncNorm { .. } => {
                    numerical_params.push(i);
                    discrete_params.push(i);
                }
                BatchedDistribution::DiscreteTruncLogNorm { .. } => {
                    numerical_params.push(i);
                    log_params.push(i);
                    discrete_params.push(i);
                }
            }
            if tpe_profile_enabled() {
                eprintln!(
                    "[tpe-profile] mix.sample param i={} kind={} kernels={} batch={} us={}",
                    i, d.kind(), d.n_kernels(), batch_size, t_param.elapsed().as_micros()
                );
            }
        }

        // Sample numerical parameters.
        for &param_idx in &numerical_params {
            let t_param = std::time::Instant::now();
            let d = &self.distributions[param_idx];
            let (mus, sigmas, low, high, step, is_log) = match d {
                BatchedDistribution::TruncNorm { mus, sigmas, low, high } => {
                    (mus, sigmas, *low, *high, 0.0, false)
                }
                BatchedDistribution::TruncLogNorm { mus, sigmas, low, high } => {
                    (mus, sigmas, *low, *high, 0.0, true)
                }
                BatchedDistribution::DiscreteTruncNorm { mus, sigmas, low, high, step } => {
                    (mus, sigmas, *low, *high, *step, false)
                }
                BatchedDistribution::DiscreteTruncLogNorm { mus, sigmas, low, high, step } => {
                    (mus, sigmas, *low, *high, *step, true)
                }
                _ => unreachable!(),
            };

            // Determine the effective bounds for truncnorm sampling.
            let (eff_low, eff_high) = if step > 0.0 {
                if is_log {
                    ((low - step / 2.0).ln(), (high + step / 2.0).ln())
                } else {
                    (low - step / 2.0, high + step / 2.0)
                }
            } else if is_log {
                (low.ln(), high.ln())
            } else {
                (low, high)
            };

            for (row, &kidx) in active_indices.iter().enumerate() {
                // mus are already in log space for log distributions (transformed in parzen_estimator).
                let mu = mus[kidx];
                let sigma = sigmas[kidx];
                let a = (eff_low - mu) / sigma;
                let b = (eff_high - mu) / sigma;
                let mut val = truncnorm::rvs(a, b, mu, sigma, rng);
                if is_log {
                    val = val.exp();
                }
                if step > 0.0 {
                    // Quantize to grid.
                    let lo = if is_log { low } else { low };
                    let hi = if is_log { high } else { high };
                    val = lo + ((val - lo) / step).round() * step;
                    if val < lo {
                        val = lo;
                    }
                    if val > hi {
                        val = hi;
                    }
                }
                ret[row][param_idx] = val;
            }
            if tpe_profile_enabled() {
                eprintln!(
                    "[tpe-profile] mix.sample numeric param_idx={} kind={} kernels={} batch={} us={}",
                    param_idx, d.kind(), d.n_kernels(), batch_size, t_param.elapsed().as_micros()
                );
            }
        }

        let total_us = t_total.elapsed().as_micros();
        if tpe_profile_enabled() {
            eprintln!(
                "[tpe-profile] mix.sample total={}μs n_params={} batch={}",
                total_us, n_params, batch_size
            );
        }

        ret
    }

    /// Compute log-pdf of a batch of samples under this mixture.
    ///
    /// `x` is a matrix of shape `(batch_size, n_params)`.
    /// Returns a vector of length `batch_size` with the log probability of each sample.
    pub fn log_pdf(&self, x: &[Vec<f64>]) -> Vec<f64> {
        let t_total = std::time::Instant::now();
        let batch_size = x.len();
        let n_kernels = self.weights.len();
        // weighted_log_pdf[row][kernel] = sum over params of log_pdf(param | kernel)
        let mut weighted_log_pdf = vec![vec![0.0_f64; n_kernels]; batch_size];

        for (i, d) in self.distributions.iter().enumerate() {
            let t_param = std::time::Instant::now();
            match d {
                BatchedDistribution::Categorical { weights } => {
                    for (row, sample) in x.iter().enumerate() {
                        let cat_idx = sample[i] as usize;
                        for k in 0..n_kernels {
                            let w = weights[k][cat_idx];
                            if w <= 0.0 {
                                weighted_log_pdf[row][k] = f64::NEG_INFINITY;
                            } else {
                                weighted_log_pdf[row][k] += w.ln();
                            }
                        }
                    }
                }
                BatchedDistribution::TruncNorm { mus, sigmas, low, high } => {
                    let n = mus.len();
                    let mut a = Vec::with_capacity(n);
                    let mut b = Vec::with_capacity(n);
                    let mut log_mass = Vec::with_capacity(n);
                    let mut log_sigma = Vec::with_capacity(n);
                    let mut inv_sigma = Vec::with_capacity(n);
                    let mut mu_over_sigma = Vec::with_capacity(n);
                    for k in 0..n {
                        let inv = 1.0 / sigmas[k];
                        a.push((low - mus[k]) * inv);
                        b.push((high - mus[k]) * inv);
                        log_mass.push(truncnorm::log_gauss_mass(a[k], b[k]));
                        log_sigma.push(sigmas[k].ln());
                        inv_sigma.push(inv);
                        mu_over_sigma.push(mus[k] * inv);
                    }
                    for (row, sample) in x.iter().enumerate() {
                        let val = sample[i];
                        for k in 0..n_kernels {
                            let lp = truncnorm::logpdf_precomp(
                                val,
                                a[k],
                                b[k],
                                log_mass[k],
                                log_sigma[k],
                                inv_sigma[k],
                                mu_over_sigma[k],
                            );
                            weighted_log_pdf[row][k] += lp;
                        }
                    }
                }
                BatchedDistribution::TruncLogNorm { mus, sigmas, low, high } => {
                    let n = mus.len();
                    let log_low = low.ln();
                    let log_high = high.ln();
                    let mut a = Vec::with_capacity(n);
                    let mut b = Vec::with_capacity(n);
                    let mut log_mass = Vec::with_capacity(n);
                    let mut log_sigma = Vec::with_capacity(n);
                    let mut inv_sigma = Vec::with_capacity(n);
                    let mut mu_over_sigma = Vec::with_capacity(n);
                    for k in 0..n {
                        let inv = 1.0 / sigmas[k];
                        a.push((log_low - mus[k]) * inv);
                        b.push((log_high - mus[k]) * inv);
                        log_mass.push(truncnorm::log_gauss_mass(a[k], b[k]));
                        log_sigma.push(sigmas[k].ln());
                        inv_sigma.push(inv);
                        mu_over_sigma.push(mus[k] * inv);
                    }
                    for (row, sample) in x.iter().enumerate() {
                        let val = sample[i];
                        if val <= 0.0 {
                            for k in 0..n_kernels {
                                weighted_log_pdf[row][k] = f64::NEG_INFINITY;
                            }
                            continue;
                        }
                        let log_val = val.ln();
                        for k in 0..n_kernels {
                            let lp = truncnorm::logpdf_precomp(
                                log_val,
                                a[k],
                                b[k],
                                log_mass[k],
                                log_sigma[k],
                                inv_sigma[k],
                                mu_over_sigma[k],
                            );
                            // Jacobian: log(val) transform adds -log(val)
                            weighted_log_pdf[row][k] += lp - log_val;
                        }
                    }
                }
                BatchedDistribution::DiscreteTruncNorm { mus, sigmas, low, high, step } => {
                    let n = mus.len();
                    let bound_low = low - step / 2.0;
                    let bound_high = high + step / 2.0;
                    let mut log_total_mass = Vec::with_capacity(n);
                    let mut inv_sigma = Vec::with_capacity(n);
                    let mut mu_over_sigma = Vec::with_capacity(n);
                    let mut half_step_inv_sigma = Vec::with_capacity(n);
                    for k in 0..n {
                        let inv = 1.0 / sigmas[k];
                        let a_bound = (bound_low - mus[k]) * inv;
                        let b_bound = (bound_high - mus[k]) * inv;
                        log_total_mass.push(truncnorm::log_gauss_mass(a_bound, b_bound));
                        inv_sigma.push(inv);
                        mu_over_sigma.push(mus[k] * inv);
                        half_step_inv_sigma.push((step / 2.0) * inv);
                    }
                    for (row, sample) in x.iter().enumerate() {
                        let val = sample[i];
                        for k in 0..n_kernels {
                            let lp = discrete_log_pdf_precomp(
                                val,
                                log_total_mass[k],
                                inv_sigma[k],
                                mu_over_sigma[k],
                                half_step_inv_sigma[k],
                                false,
                            );
                            weighted_log_pdf[row][k] += lp;
                        }
                    }
                }
                BatchedDistribution::DiscreteTruncLogNorm { mus, sigmas, low, high, step } => {
                    let n = mus.len();
                    let bound_low = (low - step / 2.0).ln();
                    let bound_high = (high + step / 2.0).ln();
                    let mut log_total_mass = Vec::with_capacity(n);
                    let mut inv_sigma = Vec::with_capacity(n);
                    let mut mu_over_sigma = Vec::with_capacity(n);
                    let mut half_step_inv_sigma = Vec::with_capacity(n);
                    for k in 0..n {
                        let inv = 1.0 / sigmas[k];
                        let a_bound = (bound_low - mus[k]) * inv;
                        let b_bound = (bound_high - mus[k]) * inv;
                        log_total_mass.push(truncnorm::log_gauss_mass(a_bound, b_bound));
                        inv_sigma.push(inv);
                        mu_over_sigma.push(mus[k] * inv);
                        half_step_inv_sigma.push((step / 2.0) * inv);
                    }
                    for (row, sample) in x.iter().enumerate() {
                        let val = sample[i];
                        for k in 0..n_kernels {
                            let lp = discrete_log_pdf_precomp(
                                val,
                                log_total_mass[k],
                                inv_sigma[k],
                                mu_over_sigma[k],
                                half_step_inv_sigma[k],
                                true,
                            );
                            weighted_log_pdf[row][k] += lp;
                        }
                    }
                }
            }
            if tpe_profile_enabled() {
                eprintln!(
                    "[tpe-profile] mix.log_pdf param i={} kind={} kernels={} batch={} us={}",
                    i, d.kind(), d.n_kernels(), batch_size, t_param.elapsed().as_micros()
                );
            }
        }

        // Add log(weights) and compute logsumexp across kernels.
        let mut result = vec![f64::NEG_INFINITY; batch_size];
        for row in 0..batch_size {
            let mut terms: Vec<f64> = Vec::with_capacity(n_kernels);
            for k in 0..n_kernels {
                let lw = if self.weights[k] > 0.0 {
                    self.weights[k].ln()
                } else {
                    f64::NEG_INFINITY
                };
                terms.push(weighted_log_pdf[row][k] + lw);
            }
            result[row] = logsumexp(&terms);
        }

        let total_us = t_total.elapsed().as_micros();
        if tpe_profile_enabled() {
            eprintln!(
                "[tpe-profile] mix.log_pdf total={}μs n_params={} kernels={} batch={}",
                total_us, self.distributions.len(), n_kernels, batch_size
            );
        }

        result
    }
}

/// Compute log-pdf for a discrete (stepped) distribution.
///
/// For discrete distributions, the probability mass at each grid point is
/// the integral of the underlying normal/log-normal over the cell centered
/// at that point, normalized by the total mass over [low, high].
fn discrete_log_pdf(
    x: f64,
    low: f64,
    high: f64,
    step: f64,
    mu: f64,
    sigma: f64,
    is_log: bool,
) -> f64 {
    let (cell_low, cell_high, bound_low, bound_high) = if is_log {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let lx = x.ln();
        (
            (lx - step / 2.0),
            (lx + step / 2.0),
            (low - step / 2.0).ln(),
            (high + step / 2.0).ln(),
        )
    } else {
        (x - step / 2.0, x + step / 2.0, low - step / 2.0, high + step / 2.0)
    };

    let a_cell = (cell_low - mu) / sigma;
    let b_cell = (cell_high - mu) / sigma;
    let a_bound = (bound_low - mu) / sigma;
    let b_bound = (bound_high - mu) / sigma;

    let cell_mass = truncnorm::log_gauss_mass(a_cell, b_cell);
    let total_mass = truncnorm::log_gauss_mass(a_bound, b_bound);

    // Extreme bounds can make both masses -inf → difference NaN; a NaN log-pdf
    // silently drops the candidate from EI ranking. Treat as "no density".
    let diff = cell_mass - total_mass;
    if diff.is_nan() {
        return f64::NEG_INFINITY;
    }
    if is_log {
        // Jacobian for log transform
        diff - x.ln()
    } else {
        diff
    }
}

/// Fast discrete log-pdf with precomputed per-kernel constants.
///
/// `log_total_mass = log_gauss_mass(a_bound, b_bound)` is precomputed.
/// `half_step_inv_sigma = (step / 2) * (1 / sigma)` and `mu_over_sigma` let us
/// compute the cell bounds without the per-call divisions.
#[inline]
fn discrete_log_pdf_precomp(
    x: f64,
    log_total_mass: f64,
    inv_sigma: f64,
    mu_over_sigma: f64,
    half_step_inv_sigma: f64,
    is_log: bool,
) -> f64 {
    let c = if is_log {
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        x.ln()
    } else {
        x
    };
    let c_inv = c * inv_sigma;
    let a_cell = c_inv - half_step_inv_sigma - mu_over_sigma;
    let b_cell = c_inv + half_step_inv_sigma - mu_over_sigma;

    let cell_mass = truncnorm::log_gauss_mass(a_cell, b_cell);
    let diff = cell_mass - log_total_mass;
    if diff.is_nan() {
        return f64::NEG_INFINITY;
    }
    if is_log {
        diff - x.ln()
    } else {
        diff
    }
}

/// Sample `n` indices from a categorical distribution defined by `weights`.
/// Returns a vector of length `n` with kernel indices.
fn sample_categorical_weights(weights: &[f64], n: usize, rng: &mut impl rand::Rng) -> Vec<usize> {
    let cum = cumsum(weights);
    let total = cum.last().copied().unwrap_or(0.0);
    let mut result = Vec::with_capacity(n);
    for _ in 0..n {
        let r: f64 = rng.gen::<f64>() * total;
        let mut idx = weights.len() - 1;
        for (j, &c) in cum.iter().enumerate() {
            if r < c {
                idx = j;
                break;
            }
        }
        result.push(idx);
    }
    result
}

/// Cumulative sum of a slice.
fn cumsum(v: &[f64]) -> Vec<f64> {
    let mut result = Vec::with_capacity(v.len());
    let mut acc = 0.0;
    for &x in v {
        acc += x;
        result.push(acc);
    }
    result
}

/// Numerically stable logsumexp: log(sum(exp(x_i))).
fn logsumexp(terms: &[f64]) -> f64 {
    if terms.is_empty() {
        return f64::NEG_INFINITY;
    }
    let max_val = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max_val == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let mut sum = 0.0;
    for &t in terms {
        sum += (t - max_val).exp();
    }
    max_val + sum.ln()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn test_categorical_sample_distribution() {
        let weights = vec![vec![0.1, 0.7, 0.2]];
        let mixture = MixtureOfProductDistribution {
            weights: vec![1.0],
            distributions: vec![BatchedDistribution::Categorical { weights }],
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let samples = mixture.sample(&mut rng, 10000);

        // Check empirical distribution matches weights.
        let mut counts = [0usize; 3];
        for s in &samples {
            counts[s[0] as usize] += 1;
        }
        let total = samples.len() as f64;
        let freqs: Vec<f64> = counts.iter().map(|&c| c as f64 / total).collect();
        assert!((freqs[0] - 0.1).abs() < 0.02, "freq[0] = {}", freqs[0]);
        assert!((freqs[1] - 0.7).abs() < 0.02, "freq[1] = {}", freqs[1]);
        assert!((freqs[2] - 0.2).abs() < 0.02, "freq[2] = {}", freqs[2]);
    }

    #[test]
    fn test_truncnorm_sample_within_bounds() {
        let mixture = MixtureOfProductDistribution {
            weights: vec![1.0],
            distributions: vec![BatchedDistribution::TruncNorm {
                mus: vec![0.0],
                sigmas: vec![1.0],
                low: -2.0,
                high: 2.0,
            }],
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let samples = mixture.sample(&mut rng, 1000);
        for s in &samples {
            assert!(s[0] >= -2.0 && s[0] <= 2.0, "sample out of bounds: {}", s[0]);
        }
    }

    #[test]
    fn test_log_pdf_categorical() {
        let weights = vec![vec![0.1, 0.7, 0.2]];
        let mixture = MixtureOfProductDistribution {
            weights: vec![1.0],
            distributions: vec![BatchedDistribution::Categorical { weights }],
        };
        // log_pdf of choosing index 1 = log(0.7)
        let x = vec![vec![1.0]];
        let lp = mixture.log_pdf(&x);
        assert!((lp[0] - 0.7_f64.ln()).abs() < 1e-10, "log_pdf = {}, expected {}", lp[0], 0.7_f64.ln());
    }

    #[test]
    fn test_log_pdf_mixture_weights() {
        // Two kernels with different weights.
        let weights = vec![0.3, 0.7];
        let distributions = vec![BatchedDistribution::Categorical {
            weights: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        }];
        let mixture = MixtureOfProductDistribution { weights, distributions };

        // Sample index 0: only kernel 0 can produce it (weight 0.3, prob 1.0)
        let x = vec![vec![0.0]];
        let lp = mixture.log_pdf(&x);
        // log(0.3 * 1.0 + 0.7 * 0.0) = log(0.3)
        assert!((lp[0] - 0.3_f64.ln()).abs() < 1e-10, "log_pdf = {}, expected {}", lp[0], 0.3_f64.ln());

        // Sample index 1: only kernel 1 can produce it (weight 0.7, prob 1.0)
        let x = vec![vec![1.0]];
        let lp = mixture.log_pdf(&x);
        assert!((lp[0] - 0.7_f64.ln()).abs() < 1e-10, "log_pdf = {}, expected {}", lp[0], 0.7_f64.ln());
    }

    #[test]
    fn test_logsumexp() {
        // logsumexp([0, 0]) = log(e^0 + e^0) = log(2)
        assert!((logsumexp(&[0.0, 0.0]) - 2.0_f64.ln()).abs() < 1e-10);
        // logsumexp([1, 1, 1]) = log(3*e) = log(3) + 1
        assert!((logsumexp(&[1.0, 1.0, 1.0]) - (3.0_f64.ln() + 1.0)).abs() < 1e-10);
        assert_eq!(logsumexp(&[f64::NEG_INFINITY]), f64::NEG_INFINITY);
        assert!((logsumexp(&[0.0, f64::NEG_INFINITY]) - 0.0).abs() < 1e-10);
    }
}
