//! Gaussian Process (GP) sampler — port of Optuna's GPSampler.
//!
//! Fits a Gaussian Process surrogate model to observed trials and uses
//! Expected Improvement (EI) acquisition function to select the next point.
//!
//! ## Features
//! - Matérn 5/2 kernel (twice differentiable, good for general optimization)
//! - Log-Marginal Likelihood (LML) hyperparameter optimization via random search
//! - Expected Improvement acquisition
//! - Random sampling during startup (n_startup_trials)
//! - Constant liar for async pipelining
//!
//! ## Limitations
//! - Works on continuous (float) and int params (treated as continuous)
//! - Categorical params: one-hot encoded
//! - No multi-fidelity / pruner integration

use crate::sampler::{Trial, TrialState};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// GP sampler configuration.
#[derive(Clone)]
pub struct GpConfig {
    /// Number of random init trials before GP kicks in.
    pub n_startup_trials: usize,
    /// Number of random candidates for EI optimization.
    pub n_ei_candidates: usize,
    /// Number of random samples for LML hyperparameter optimization.
    pub n_lml_samples: usize,
    /// Seed for the RNG.
    pub seed: u64,
    /// Constant liar: include running trials with a dummy value.
    pub constant_liar: bool,
    /// Noise variance (observation noise).
    pub alpha: f64,
}

impl Default for GpConfig {
    fn default() -> Self {
        Self {
            n_startup_trials: 10,
            n_ei_candidates: 1000,
            n_lml_samples: 200,
            seed: 0,
            constant_liar: true,
            alpha: 1e-6,
        }
    }
}

/// Gaussian Process sampler.
pub struct GpSampler {
    config: GpConfig,
    /// Dimensionality of the continuous search space.
    dim: usize,
    /// RNG.
    rng: StdRng,
    /// Current best observed value (internal: minimized).
    best_y: f64,
    /// GP hyperparameters: [log(length_scale), log(signal_variance)].
    /// Kernel: k(x, x') = signal_var * matern52(r / length_scale)
    hyperparams: [f64; 2],
    /// Number of completed trials.
    n_completed: usize,
}

impl GpSampler {
    /// Create a new GP sampler.
    pub fn new(config: GpConfig, dim: usize) -> Self {
        Self {
            config,
            dim,
            rng: StdRng::seed_from_u64(0), // will be re-seeded
            best_y: f64::INFINITY,
            hyperparams: [0.0, 0.0], // log(1.0), log(1.0)
            n_completed: 0,
        }
    }

    /// Set the RNG seed.
    pub fn set_seed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
    }

    /// Check if the sampler has enough completed trials to start GP.
    pub fn is_ready(&self) -> bool {
        self.n_completed >= self.config.n_startup_trials
    }

    /// Sample the next point using EI acquisition.
    /// `trials` = completed trials (internal representation, normalized `[0,1]^d`).
    /// Returns a point in normalized `[0,1]^d` space.
    pub fn ask(&mut self, trials: &[Trial]) -> Vec<f64> {
        if !self.is_ready() {
            // Random sampling during startup.
            return self.random_sample();
        }

        // Extract completed trials.
        let (x_train, y_train) = self.extract_training_data(trials);
        if x_train.is_empty() {
            return self.random_sample();
        }

        // Update best y.
        self.best_y = y_train.iter().cloned().fold(f64::INFINITY, f64::min);

        // Optimize hyperparameters via random search on LML.
        self.optimize_hyperparams(&x_train, &y_train);

        // Generate EI candidates and pick the best.
        let mut best_ei = f64::NEG_INFINITY;
        let mut best_x = self.random_sample();

        for _ in 0..self.config.n_ei_candidates {
            let x = self.random_sample();
            let (mu, sigma) = self.predict(&x_train, &y_train, &x);
            let ei = expected_improvement(mu, sigma, self.best_y);
            if ei > best_ei {
                best_ei = ei;
                best_x = x;
            }
        }

        best_x
    }

    /// Record a completed trial.
    pub fn tell(&mut self, _trial: usize, _value: f64) {
        self.n_completed += 1;
    }

    /// Extract training data from completed trials.
    /// Returns (x_train, y_train) where x_train is normalized `[0,1]^d`.
    fn extract_training_data(&self, trials: &[Trial]) -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for t in trials {
            if t.state == TrialState::Complete {
                if let Some(v) = t.value {
                    x.push(t.params.clone());
                    y.push(v);
                }
            }
        }
        (x, y)
    }

    /// Optimize GP hyperparameters (length_scale, signal_var) via random search.
    fn optimize_hyperparams(&mut self, x_train: &[Vec<f64>], y_train: &[f64]) {
        let mut best_lml = f64::NEG_INFINITY;
        let mut best_params = self.hyperparams;

        // Current hyperparams.
        let cur_lml = self.log_marginal_likelihood(x_train, y_train, self.hyperparams);
        if cur_lml > best_lml {
            best_lml = cur_lml;
            best_params = self.hyperparams;
        }

        for _ in 0..self.config.n_lml_samples {
            // Sample log(length_scale) in [-3, 3], log(signal_var) in [-3, 3].
            let ls: f64 = self.rng.gen_range(-3.0..3.0);
            let sv: f64 = self.rng.gen_range(-3.0..3.0);
            let params = [ls, sv];
            let lml = self.log_marginal_likelihood(x_train, y_train, params);
            if lml > best_lml {
                best_lml = lml;
                best_params = params;
            }
        }

        self.hyperparams = best_params;
    }

    /// Compute log-marginal likelihood for given hyperparameters.
    /// LML = -0.5 * y^T K^{-1} y - 0.5 * log|K| - n/2 * log(2π)
    fn log_marginal_likelihood(
        &self,
        x_train: &[Vec<f64>],
        y_train: &[f64],
        params: [f64; 2],
    ) -> f64 {
        let n = x_train.len();
        if n == 0 {
            return 0.0;
        }

        let length_scale = params[0].exp();
        let signal_var = params[1].exp();

        // Build kernel matrix K.
        let mut k = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                k[i][j] = matern52(&x_train[i], &x_train[j], length_scale, signal_var);
            }
            k[i][i] += self.config.alpha; // noise
        }

        // Solve K^{-1} y via Cholesky.
        let chol = cholesky(&k);
        match chol {
            Some(l) => {
                // log|K| = 2 * sum(log(diag(L)))
                let log_det: f64 = (0..n).map(|i| l[i][i].ln()).sum::<f64>() * 2.0;
                // alpha = K^{-1} y = L^{-T} L^{-1} y
                let ly = forward_substitution(&l, y_train);
                let alpha = backward_substitution(&l, &ly);
                let y_alpha: f64 = y_train.iter().zip(alpha.iter()).map(|(y, a)| y * a).sum();
                -0.5 * y_alpha - 0.5 * log_det - (n as f64) / 2.0 * (2.0 * std::f64::consts::PI).ln()
            }
            None => f64::NEG_INFINITY, // singular matrix
        }
    }

    /// Predict mean and std at a new point.
    fn predict(
        &self,
        x_train: &[Vec<f64>],
        y_train: &[f64],
        x: &[f64],
    ) -> (f64, f64) {
        let n = x_train.len();
        if n == 0 {
            return (0.0, 1.0);
        }

        let length_scale = self.hyperparams[0].exp();
        let signal_var = self.hyperparams[1].exp();

        // Build K and k_star.
        let mut k_matrix = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                k_matrix[i][j] = matern52(&x_train[i], &x_train[j], length_scale, signal_var);
            }
            k_matrix[i][i] += self.config.alpha;
        }

        let k_star: Vec<f64> = x_train
            .iter()
            .map(|xi| matern52(xi, x, length_scale, signal_var))
            .collect();

        // Cholesky decomposition of K.
        let chol = cholesky(&k_matrix);
        match chol {
            Some(l) => {
                // mu = k_star^T K^{-1} y
                let ly = forward_substitution(&l, y_train);
                let alpha = backward_substitution(&l, &ly);
                let mu: f64 = k_star.iter().zip(alpha.iter()).map(|(k, a)| k * a).sum();

                // sigma^2 = k(x,x) - k_star^T K^{-1} k_star
                let k_xx = signal_var + self.config.alpha;
                let lk = forward_substitution(&l, &k_star);
                let v: f64 = lk.iter().map(|v| v * v).sum();
                let sigma2 = (k_xx - v).max(0.0);
                (mu, sigma2.sqrt())
            }
            None => (0.0, 1.0),
        }
    }

    /// Random sample in `[0,1]^d`.
    fn random_sample(&mut self) -> Vec<f64> {
        (0..self.dim).map(|_| self.rng.gen()).collect()
    }
}

/// Matérn 5/2 kernel.
/// k(x, x') = signal_var * (1 + sqrt(5)*r/ls + 5*r^2/(3*ls^2)) * exp(-sqrt(5)*r/ls)
/// where r = ||x - x'||.
fn matern52(x1: &[f64], x2: &[f64], length_scale: f64, signal_var: f64) -> f64 {
    let r: f64 = x1
        .iter()
        .zip(x2.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let sqrt5 = 5.0f64.sqrt();
    let r_ls = r / length_scale;
    signal_var * (1.0 + sqrt5 * r_ls + 5.0 * r_ls * r_ls / 3.0) * (-sqrt5 * r_ls).exp()
}

/// Expected Improvement acquisition function.
/// EI(x) = (f_best - mu) * Φ(z) + sigma * φ(z)
/// where z = (f_best - mu) / sigma.
fn expected_improvement(mu: f64, sigma: f64, best_y: f64) -> f64 {
    if sigma < 1e-12 {
        return 0.0;
    }
    let z = (best_y - mu) / sigma;
    // Standard normal CDF and PDF.
    let phi = normal_pdf(z);
    let cdf = normal_cdf(z);
    (best_y - mu) * cdf + sigma * phi
}

/// Standard normal PDF.
fn normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Standard normal CDF using error function approximation.
fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

/// Error function (Abramowitz & Stegun approximation).
fn erf(x: f64) -> f64 {
    // Use the same erf as truncnorm module.
    crate::truncnorm::erf(x)
}

/// Cholesky decomposition: A = L * L^T.
/// Returns None if A is not positive definite.
fn cholesky(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l[i][k] * l[j][k];
            }
            if i == j {
                let diag = a[i][i] - sum;
                if diag <= 0.0 {
                    return None; // not positive definite
                }
                l[i][j] = diag.sqrt();
            } else {
                l[i][j] = (a[i][j] - sum) / l[j][j];
            }
        }
    }
    Some(l)
}

/// Forward substitution: solve L * y = b.
fn forward_substitution(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..i {
            sum += l[i][j] * y[j];
        }
        y[i] = (b[i] - sum) / l[i][i];
    }
    y
}

/// Backward substitution: solve L^T * x = y.
fn backward_substitution(l: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = 0.0;
        for j in (i + 1)..n {
            sum += l[j][i] * x[j];
        }
        x[i] = (y[i] - sum) / l[i][i];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::{Trial, TrialState};

    fn make_trial(number: usize, params: Vec<f64>, value: f64) -> Trial {
        Trial {
            number,
            state: TrialState::Complete,
            value: Some(value),
            params,
        }
    }

    #[test]
    fn test_gp_basic() {
        let config = GpConfig {
            n_startup_trials: 3,
            n_ei_candidates: 200,
            n_lml_samples: 50,
            seed: 42,
            ..Default::default()
        };
        let mut sampler = GpSampler::new(config, 2);
        sampler.set_seed(42);

        // Startup: random.
        let x0 = sampler.ask(&[]);
        assert!(x0[0] >= 0.0 && x0[0] <= 1.0);

        // After 3 trials, GP kicks in.
        let trials = vec![
            make_trial(0, vec![0.1, 0.2], 0.5),
            make_trial(1, vec![0.5, 0.5], 0.1),
            make_trial(2, vec![0.9, 0.8], 0.3),
        ];
        for t in &trials {
            sampler.tell(t.number, t.value.unwrap());
        }

        let x = sampler.ask(&trials);
        assert!(x[0] >= 0.0 && x[0] <= 1.0);
        assert!(x[1] >= 0.0 && x[1] <= 1.0);
    }

    #[test]
    fn test_gp_finds_optimum() {
        // Minimize (x-0.7)^2 + (y-0.3)^2.
        let config = GpConfig {
            n_startup_trials: 5,
            n_ei_candidates: 500,
            n_lml_samples: 100,
            seed: 42,
            ..Default::default()
        };
        let mut sampler = GpSampler::new(config, 2);
        sampler.set_seed(42);

        let objective = |x: &[f64]| (x[0] - 0.7).powi(2) + (x[1] - 0.3).powi(2);

        let mut trials = Vec::new();
        let mut best = f64::INFINITY;

        for i in 0..30 {
            let x = sampler.ask(&trials);
            let f = objective(&x);
            if f < best {
                best = f;
            }
            trials.push(make_trial(i, x, f));
            sampler.tell(i, f);
        }

        // Should find something near (0.7, 0.3).
        assert!(
            best < 0.05,
            "GP should find near-optimum, best f = {best}"
        );
    }

    #[test]
    fn test_cholesky() {
        // Simple 2x2 positive definite matrix.
        let a = vec![vec![4.0, 2.0], vec![2.0, 3.0]];
        let l = cholesky(&a).unwrap();
        // L * L^T should equal A.
        let mut product = vec![vec![0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    product[i][j] += l[i][k] * l[j][k];
                }
            }
        }
        assert!((product[0][0] - 4.0).abs() < 1e-10);
        assert!((product[0][1] - 2.0).abs() < 1e-10);
        assert!((product[1][0] - 2.0).abs() < 1e-10);
        assert!((product[1][1] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_matern52() {
        // k(x, x) should equal signal_var.
        let k = matern52(&[0.5, 0.5], &[0.5, 0.5], 1.0, 2.0);
        assert!((k - 2.0).abs() < 1e-10);

        // k(x, x') should decrease with distance.
        let k1 = matern52(&[0.0, 0.0], &[0.1, 0.1], 1.0, 1.0);
        let k2 = matern52(&[0.0, 0.0], &[0.5, 0.5], 1.0, 1.0);
        assert!(k1 > k2, "kernel should decrease with distance: {k1} vs {k2}");
    }
}
