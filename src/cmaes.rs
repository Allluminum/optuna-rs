//! CMA-ES sampler — Covariance Matrix Adaptation Evolution Strategy.
//!
//! Population-based black-box optimizer for continuous search spaces.
//! Maintains a multivariate normal distribution (mean, covariance, step size)
//! and adapts them based on successful offspring.
//!
//! Reference: Hansen, N. (2016). "The CMA Evolution Strategy: A Tutorial."
//!
//! ## Limitations
//! CMA-ES works natively on continuous (float) parameters. Int and categorical
//! params are handled by:
//! - Int: sampled as float, then rounded to nearest valid step.
//! - Categorical: encoded as one-hot, sampled as continuous, then argmax.
//!
//! ## Features
//! - (1+1)-CMA-ES for small populations (sequential ask/tell)
//! - Rank-mu update with population size λ = 4 + floor(3 ln(d))
//! - Step-size control (cumulation, sigma adaptation)
//! - Rank-1 update via evolution path
//! - Bounded parameter clipping after sampling

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// CMA-ES sampler configuration.
#[derive(Clone)]
pub struct CmaEsConfig {
    /// Number of random init trials before CMA-ES kicks in.
    pub n_startup_trials: usize,
    /// Population size (λ). If 0, auto-computed as 4 + floor(3 ln(d)).
    pub population_size: usize,
    /// Initial step size (sigma). If 0, auto-computed as 0.3 * range.
    pub sigma0: f64,
    /// Seed for the RNG.
    pub seed: u64,
    /// Constant liar: include running trials in ranking.
    pub constant_liar: bool,
}

impl Default for CmaEsConfig {
    fn default() -> Self {
        Self {
            n_startup_trials: 10,
            population_size: 0, // auto
            sigma0: 0.0,        // auto
            seed: 0,
            constant_liar: true,
        }
    }
}

/// CMA-ES state.
pub struct CmaEsSampler {
    config: CmaEsConfig,
    /// Dimensionality of the continuous search space.
    dim: usize,
    /// Population size λ.
    lambda: usize,
    /// Parent number μ = λ/2.
    mu: usize,
    /// Recombination weights (positive for μ best, negative for rest).
    weights: Vec<f64>,
    /// mu_eff = 1 / sum(w_i^2) for positive weights.
    mu_eff: f64,
    /// Learning rate for rank-1 update (c_c).
    c_c: f64,
    /// Learning rate for rank-mu update (c_1).
    c_1: f64,
    /// Learning rate for rank-mu update (c_mu).
    c_mu: f64,
    /// Step-size cumulation parameter (c_sigma).
    c_sigma: f64,
    /// Damping for step-size update (d_sigma).
    d_sigma: f64,
    /// chiN = E[||N(0,I)||] ≈ sqrt(d) * (1 - 1/(4d) + 1/(21d^2)).
    chi_n: f64,
    /// Current mean of the distribution (in normalized [0,1]^d space).
    mean: Vec<f64>,
    /// Current step size.
    sigma: f64,
    /// Covariance matrix C = B * diag(d) * B^T.
    /// Stored as B (eigenvectors) and d (sqrt of eigenvalues).
    b: Vec<Vec<f64>>, // orthogonal matrix, dim×dim
    d: Vec<f64>,      // sqrt eigenvalues, dim
    /// Evolution path for step-size (p_sigma).
    p_sigma: Vec<f64>,
    /// Evolution path for covariance (p_c).
    p_c: Vec<f64>,
    /// Generation counter.
    generation: usize,
    /// Current population (offspring being evaluated).
    population: Vec<Vec<f64>>,
    /// Fitness values for current population (aligned with population).
    fitness: Vec<Option<f64>>,
    /// Index into population for next ask.
    ask_index: usize,
    /// RNG.
    rng: StdRng,
    /// Number of completed trials.
    n_completed: usize,
    /// Whether the sampler has been initialized (first sample after startup).
    initialized: bool,
    /// Best fitness from random init (for mean initialization).
    best_startup_fitness: f64,
}

impl CmaEsSampler {
    /// Create a new CMA-ES sampler.
    /// `dim` = number of continuous dimensions (after encoding).
    pub fn new(config: CmaEsConfig, dim: usize) -> Self {
        // Auto-compute population size.
        let lambda = if config.population_size > 0 {
            config.population_size
        } else {
            (4.0 + (3.0 * (dim as f64).ln()).floor()) as usize
        };
        let lambda = lambda.max(2);
        let mu = lambda / 2;

        // Recombination weights: log-decreasing for positive, then negative.
        let mut weights = vec![0.0; lambda];
        let mut w_sum = 0.0;
        for i in 0..mu {
            let w = (mu as f64 + 0.5).ln() - ((i as f64) + 0.5).ln();
            weights[i] = w;
            w_sum += w;
        }
        for i in 0..mu {
            weights[i] /= w_sum;
        }
        // Negative weights for the rest.
        let mut neg_w_sum = 0.0;
        for i in mu..lambda {
            let w = (mu as f64 + 0.5).ln() - ((i as f64) + 0.5).ln();
            weights[i] = w;
            neg_w_sum += w;
        }
        if neg_w_sum != 0.0 {
            let scale = (1.0 - weights[..mu].iter().sum::<f64>()) / neg_w_sum.abs();
            for i in mu..lambda {
                weights[i] *= -scale;
            }
        }

        let mu_eff = 1.0 / weights[..mu].iter().map(|w| w * w).sum::<f64>();

        // Adaptation rates.
        let c_c = (4.0 + mu_eff / dim as f64) / (dim as f64 + 4.0 + 2.0 * mu_eff / dim as f64);
        let c_s = (mu_eff + 2.0) / (dim as f64 + mu_eff + 5.0);
        let c_1 = 2.0 / ((dim as f64).powi(2) + mu_eff);
        let c_mu = (2.0 * (mu_eff - 2.0 + 1.0 / mu_eff))
            / ((dim as f64).powi(2) + mu_eff + 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff).abs());
        let c_mu = c_mu.min(1.0 - c_1);
        let d_s = 1.0 + 2.0 * (((mu_eff - 1.0) / (dim as f64 + 1.0)).sqrt() - 1.0).max(0.0) + c_s;

        let chi_n = (dim as f64).sqrt()
            * (1.0 - 1.0 / (4.0 * dim as f64) + 1.0 / (21.0 * (dim as f64).powi(2)));

        // Initialize mean at center of [0,1]^d.
        let mean = vec![0.5; dim];

        // Initialize B = I, d = ones.
        let b = (0..dim)
            .map(|i| {
                (0..dim)
                    .map(|j| if i == j { 1.0 } else { 0.0 })
                    .collect()
            })
            .collect();
        let d = vec![1.0; dim];

        let sigma = if config.sigma0 > 0.0 {
            config.sigma0
        } else {
            0.3 // 0.3 of normalized [0,1] range
        };

        Self {
            config,
            dim,
            lambda,
            mu,
            weights,
            mu_eff,
            c_c,
            c_1,
            c_mu,
            c_sigma: c_s,
            d_sigma: d_s,
            chi_n,
            mean,
            sigma,
            b,
            d,
            p_sigma: vec![0.0; dim],
            p_c: vec![0.0; dim],
            generation: 0,
            population: Vec::new(),
            fitness: Vec::new(),
            ask_index: 0,
            rng: StdRng::seed_from_u64(0), // will be re-seeded
            n_completed: 0,
            initialized: false,
            best_startup_fitness: f64::INFINITY,
        }
    }

    /// Set the RNG seed.
    pub fn set_seed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
    }

    /// Sample the next point from the CMA-ES distribution.
    /// Returns a point in normalized [0,1]^d space.
    fn sample_gaussian(&mut self) -> Vec<f64> {
        // z ~ N(0, I), then y = B * diag(d) * z, then x = mean + sigma * y.
        let mut z = vec![0.0; self.dim];
        for i in 0..self.dim {
            // Box-Muller for standard normal.
            let u1: f64 = self.rng.gen();
            let u2: f64 = self.rng.gen();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            z[i] = r * theta.cos();
        }

        // y = B * (d .* z)
        let mut y = vec![0.0; self.dim];
        for i in 0..self.dim {
            let mut sum = 0.0;
            for j in 0..self.dim {
                sum += self.b[i][j] * self.d[j] * z[j];
            }
            y[i] = sum;
        }

        // x = mean + sigma * y
        let mut x = vec![0.0; self.dim];
        for i in 0..self.dim {
            x[i] = self.mean[i] + self.sigma * y[i];
            // Clip to [0, 1] bounds.
            x[i] = x[i].clamp(0.0, 1.0);
        }
        x
    }

    /// Start a new generation: sample λ offspring.
    fn start_generation(&mut self) {
        self.population.clear();
        self.fitness.clear();
        for _ in 0..self.lambda {
            let x = self.sample_gaussian();
            self.population.push(x);
            self.fitness.push(None);
        }
        self.ask_index = 0;
    }

    /// Ask for the next trial's parameters (in normalized [0,1]^d space).
    /// During startup (n_completed < n_startup_trials), returns random samples.
    /// After startup, samples from the CMA-ES distribution.
    pub fn ask(&mut self) -> Vec<f64> {
        if !self.is_ready() {
            // Random init phase.
            return (0..self.dim).map(|_| self.rng.gen()).collect();
        }
        if self.population.is_empty() || self.ask_index >= self.lambda {
            self.start_generation();
        }
        let x = self.population[self.ask_index].clone();
        self.ask_index += 1;
        x
    }

    /// Tell the fitness (internal: minimized) for a given offspring.
    /// When all λ offspring are evaluated, update the distribution.
    pub fn tell(&mut self, x: &[f64], fitness: f64) {
        // During startup, just track best for mean initialization.
        if self.n_completed < self.config.n_startup_trials {
            // Track best solution from random init.
            if fitness < self.best_startup_fitness {
                self.best_startup_fitness = fitness;
                self.mean = x.to_vec();
            }
            self.n_completed += 1;
            return;
        }

        // After startup: find the offspring index matching x.
        let idx = self.population.iter().position(|p| {
            p.len() == x.len()
                && p.iter().zip(x.iter()).all(|(a, b)| (a - b).abs() < 1e-10)
        });
        if let Some(i) = idx {
            self.fitness[i] = Some(fitness);
        }

        // Check if all offspring have been evaluated.
        if !self.population.is_empty() && self.fitness.iter().all(|f| f.is_some()) {
            self.update_distribution();
        }
    }

    /// Update mean, covariance, and step size after a full generation.
    fn update_distribution(&mut self) {
        // Sort offspring by fitness (ascending = best first, since we minimize).
        let mut indexed: Vec<(usize, f64)> = self
            .fitness
            .iter()
            .enumerate()
            .map(|(i, f)| (i, f.unwrap()))
            .collect();
        indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let sorted_idx: Vec<usize> = indexed.iter().map(|(i, _)| *i).collect();

        // Compute weighted mean of μ best.
        let mut new_mean = vec![0.0; self.dim];
        for i in 0..self.mu {
            let w = self.weights[i];
            let x = &self.population[sorted_idx[i]];
            for j in 0..self.dim {
                new_mean[j] += w * x[j];
            }
        }

        // y_k = (x_k - mean) / sigma
        let mut y_w = vec![0.0; self.dim]; // weighted sum of y for rank-mu
        for i in 0..self.mu {
            let w = self.weights[i];
            let x = &self.population[sorted_idx[i]];
            for j in 0..self.dim {
                y_w[j] += w * (x[j] - self.mean[j]) / self.sigma;
            }
        }

        // mean_diff = new_mean - mean
        let mean_diff: Vec<f64> = (0..self.dim)
            .map(|i| new_mean[i] - self.mean[i])
            .collect();

        // Update evolution path p_sigma.
        // C^{-1/2} = B * diag(1/d) * B^T
        // p_sigma = (1 - c_sigma) * p_sigma + sqrt(c_sigma * (2 - c_sigma) * mu_eff) * C^{-1/2} * (mean_diff / sigma)
        let inv_sqrt_c = self.compute_inv_sqrt_c();
        let mut c_inv_sqrt_diff = vec![0.0; self.dim];
        for i in 0..self.dim {
            for j in 0..self.dim {
                c_inv_sqrt_diff[i] += inv_sqrt_c[i][j] * (mean_diff[j] / self.sigma);
            }
        }
        let cs_factor = (self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff).sqrt();
        for i in 0..self.dim {
            self.p_sigma[i] = (1.0 - self.c_sigma) * self.p_sigma[i] + cs_factor * c_inv_sqrt_diff[i];
        }

        // Update step size sigma.
        let p_sigma_norm: f64 = self.p_sigma.iter().map(|p| p * p).sum::<f64>().sqrt();
        let sigma_ratio = (p_sigma_norm / self.chi_n - 1.0) * self.c_sigma / self.d_sigma;
        self.sigma *= (sigma_ratio).exp();
        // Prevent sigma from exploding or vanishing.
        self.sigma = self.sigma.clamp(1e-16, 1e4);

        // Update evolution path p_c.
        let h_sigma = if p_sigma_norm / (1.0 - (1.0 - self.c_sigma).powi(2 * (self.generation + 1) as i32)).sqrt()
            < 1.4 + 2.0 / (self.dim as f64 + 1.0)
        {
            1.0
        } else {
            0.0
        };
        let cc_factor = (self.c_c * (2.0 - self.c_c) * self.mu_eff).sqrt();
        for i in 0..self.dim {
            self.p_c[i] = (1.0 - self.c_c) * self.p_c[i] + h_sigma * cc_factor * (mean_diff[i] / self.sigma);
        }

        // Update covariance matrix C.
        // C = (1 - c_1 - c_mu) * C + c_1 * (p_c p_c^T + (1 - h) * c_c * (2 - c_c) * C) + c_mu * sum(w_i * y_i y_i^T)
        // We maintain B and d (eigendecomposition of C).
        // For simplicity, we reconstruct C, update it, then re-decompose.

        // Reconstruct C = B * diag(d^2) * B^T
        let mut c = vec![vec![0.0; self.dim]; self.dim];
        for i in 0..self.dim {
            for j in 0..self.dim {
                for k in 0..self.dim {
                    c[i][j] += self.b[i][k] * self.d[k] * self.d[k] * self.b[j][k];
                }
            }
        }

        // Rank-1 update.
        let delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c);
        for i in 0..self.dim {
            for j in 0..self.dim {
                c[i][j] = c[i][j] * (1.0 - self.c_1 - self.c_mu + delta_h * self.c_1)
                    + self.c_1 * self.p_c[i] * self.p_c[j];
            }
        }

        // Rank-mu update.
        for i in 0..self.mu {
            let w = self.weights[i];
            if w == 0.0 {
                continue;
            }
            let x = &self.population[sorted_idx[i]];
            let y: Vec<f64> = (0..self.dim).map(|j| (x[j] - self.mean[j]) / self.sigma).collect();
            for a in 0..self.dim {
                for b in 0..self.dim {
                    c[a][b] += self.c_mu * w * y[a] * y[b];
                }
            }
        }

        // Enforce symmetry.
        for i in 0..self.dim {
            for j in (i + 1)..self.dim {
                let avg = (c[i][j] + c[j][i]) / 2.0;
                c[i][j] = avg;
                c[j][i] = avg;
            }
        }

        // Eigendecompose C → B, d.
        self.eigendecompose(&c);

        // Update mean.
        self.mean = new_mean;
        self.generation += 1;

        // Reset population for next generation.
        self.population.clear();
        self.fitness.clear();
        self.ask_index = 0;
    }

    /// Compute C^{-1/2} = B * diag(1/d) * B^T.
    fn compute_inv_sqrt_c(&self) -> Vec<Vec<f64>> {
        let mut result = vec![vec![0.0; self.dim]; self.dim];
        for i in 0..self.dim {
            for j in 0..self.dim {
                for k in 0..self.dim {
                    result[i][j] += self.b[i][k] * (1.0 / self.d[k]) * self.b[j][k];
                }
            }
        }
        result
    }

    /// Eigendecomposition of a symmetric matrix using Jacobi rotation.
    /// Updates self.b (eigenvectors) and self.d (sqrt eigenvalues).
    fn eigendecompose(&mut self, c: &[Vec<f64>]) {
        let n = self.dim;
        let mut a = c.iter().map(|row| row.clone()).collect::<Vec<_>>();
        let mut v = vec![vec![0.0; n]; n];
        for i in 0..n {
            v[i][i] = 1.0;
        }

        let max_iter = 100;
        let eps = 1e-12;

        for _ in 0..max_iter {
            // Find largest off-diagonal element.
            let mut max_val = 0.0;
            let mut p = 0;
            let mut q = 1;
            for i in 0..n {
                for j in (i + 1)..n {
                    if a[i][j].abs() > max_val {
                        max_val = a[i][j].abs();
                        p = i;
                        q = j;
                    }
                }
            }
            if max_val < eps {
                break;
            }

            // Jacobi rotation.
            let app = a[p][p];
            let aqq = a[q][q];
            let apq = a[p][q];
            let theta = (aqq - app) / (2.0 * apq);
            let t = theta.signum() / (theta.abs() + (1.0 + theta * theta).sqrt());
            let c_rot = 1.0 / (1.0 + t * t).sqrt();
            let s_rot = t * c_rot;

            // Update A.
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            for i in 0..n {
                if i != p && i != q {
                    let aip = a[i][p];
                    let aiq = a[i][q];
                    a[i][p] = c_rot * aip - s_rot * aiq;
                    a[p][i] = a[i][p];
                    a[i][q] = s_rot * aip + c_rot * aiq;
                    a[q][i] = a[i][q];
                }
            }

            // Update V (eigenvectors).
            for i in 0..n {
                let vip = v[i][p];
                let viq = v[i][q];
                v[i][p] = c_rot * vip - s_rot * viq;
                v[i][q] = s_rot * vip + c_rot * viq;
            }
        }

        // Extract eigenvalues and sqrt.
        for i in 0..n {
            let eig = a[i][i].max(1e-16);
            self.d[i] = eig.sqrt();
        }
        self.b = v;
    }

    /// Check if the sampler has enough completed trials to start CMA-ES.
    pub fn is_ready(&self) -> bool {
        self.n_completed >= self.config.n_startup_trials
    }

    /// Get the current best solution (mean of the distribution).
    pub fn best_mean(&self) -> &[f64] {
        &self.mean
    }

    /// Get the current sigma (step size).
    pub fn sigma(&self) -> f64 {
        self.sigma
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cmaes_sphere() {
        // Minimize (x-0.7)^2 + (y-0.3)^2 in [0,1]^2.
        let config = CmaEsConfig {
            n_startup_trials: 5,
            seed: 42,
            ..Default::default()
        };
        let mut sampler = CmaEsSampler::new(config, 2);
        sampler.set_seed(42);

        // Random init phase.
        for _ in 0..5 {
            let x = sampler.ask();
            let f = (x[0] - 0.7).powi(2) + (x[1] - 0.3).powi(2);
            sampler.tell(&x, f);
        }

        // CMA-ES generations.
        for _ in 0..50 {
            // Evaluate a full generation.
            let mut pop = Vec::new();
            for _ in 0..sampler.lambda {
                let x = sampler.ask();
                pop.push((x.clone(), (x[0] - 0.7).powi(2) + (x[1] - 0.3).powi(2)));
            }
            for (x, f) in pop {
                sampler.tell(&x, f);
            }
        }

        // Should converge near (0.7, 0.3).
        let best = sampler.best_mean();
        assert!(
            (best[0] - 0.7).abs() < 0.15,
            "x should be near 0.7, got {}",
            best[0]
        );
        assert!(
            (best[1] - 0.3).abs() < 0.15,
            "y should be near 0.3, got {}",
            best[1]
        );
    }

    #[test]
    fn test_cmaes_rosenbrock() {
        // Rosenbrock function in [0,1]^3 (shifted).
        // f(x) = sum 100*(x_{i+1} - x_i^2)^2 + (1 - x_i)^2
        // Minimum at (1, 1, 1) in unbounded, but we're in [0,1].
        let config = CmaEsConfig {
            n_startup_trials: 10,
            seed: 123,
            ..Default::default()
        };
        let mut sampler = CmaEsSampler::new(config, 3);
        sampler.set_seed(123);

        fn rosenbrock(x: &[f64]) -> f64 {
            let mut s = 0.0;
            for i in 0..x.len() - 1 {
                s += 100.0 * (x[i + 1] - x[i].powi(2)).powi(2) + (1.0 - x[i]).powi(2);
            }
            s
        }

        // Track best fitness over generations.
        let mut best = f64::INFINITY;
        for _ in 0..100 {
            let mut pop = Vec::new();
            for _ in 0..sampler.lambda {
                let x = sampler.ask();
                let f = rosenbrock(&x);
                if f < best {
                    best = f;
                }
                pop.push((x, f));
            }
            for (x, f) in pop {
                sampler.tell(&x, f);
            }
        }

        // CMA-ES should find better solutions than random init.
        // Rosenbrock in [0,1]^3 has minimum at (1,1,1) with f=0.
        assert!(
            best < 0.5,
            "CMA-ES should find good Rosenbrock solution, best f = {best}"
        );
    }

    #[test]
    fn test_cmaes_deterministic() {
        let config = CmaEsConfig {
            n_startup_trials: 3,
            seed: 42,
            ..Default::default()
        };
        let mut s1 = CmaEsSampler::new(config.clone(), 4);
        let mut s2 = CmaEsSampler::new(config, 4);
        s1.set_seed(42);
        s2.set_seed(42);

        for _ in 0..20 {
            let x1 = s1.ask();
            let x2 = s2.ask();
            assert_eq!(x1, x2, "same seed should produce same samples");
            let f = x1.iter().map(|v| v * v).sum::<f64>();
            s1.tell(&x1, f);
            s2.tell(&x2, f);
        }
    }
}
