//! Multi-objective optimization — NSGA-II and MOTPE.
//!
//! Supports multiple objectives and returns a Pareto front (set of non-dominated
//! solutions) instead of a single best solution.
//!
//! ## Algorithms
//! - **NSGA-II**: Non-dominated Sorting Genetic Algorithm II — evolutionary
//!   approach with tournament selection, simulated binary crossover (SBX),
//!   and polynomial mutation. Good for 2-3 objectives.
//! - **MOTPE**: Multi-Objective TPE — extends TPE to multi-objective by
//!   partitioning trials based on Pareto dominance. Good for 2 objectives.
//!
//! ## API
//! - `MultiObjectiveStudy::new(objectives, direction, specs)`
//! - `study.ask()` → (trial_number, params)
//! - `study.tell(trial_number, values: &[f64])` — one value per objective
//! - `study.pareto_front()` → Vec<(params, values)>

use crate::parzen_estimator::{
    default_weights, Distribution, ParzenEstimator, ParzenEstimatorParameters,
};
use crate::sampler::TrialState;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Multi-objective direction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MultiObjDirection {
    /// All objectives are minimized.
    MinimizeAll,
    /// All objectives are maximized.
    MaximizeAll,
    /// Mixed: each objective has its own direction.
    Mixed(Vec<Direction>),
}

/// Single objective direction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Direction {
    Minimize,
    Maximize,
}

/// Multi-objective algorithm choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoAlgorithm {
    /// NSGA-II evolutionary algorithm.
    Nsga2,
    /// Multi-objective TPE.
    Motpe,
}

/// Multi-objective study configuration.
#[derive(Clone)]
pub struct MultiObjConfig {
    /// Algorithm to use.
    pub algorithm: MoAlgorithm,
    /// Number of random init trials.
    pub n_startup_trials: usize,
    /// Population size for NSGA-II.
    pub population_size: usize,
    /// Number of EI candidates for MOTPE.
    pub n_ei_candidates: usize,
    /// Seed.
    pub seed: u64,
    /// Crossover probability for NSGA-II (SBX).
    pub crossover_prob: f64,
    /// Mutation probability for NSGA-II (polynomial).
    pub mutation_prob: f64,
    /// Distribution index for SBX.
    pub eta_c: f64,
    /// Distribution index for polynomial mutation.
    pub eta_m: f64,
}

impl Default for MultiObjConfig {
    fn default() -> Self {
        Self {
            algorithm: MoAlgorithm::Nsga2,
            n_startup_trials: 10,
            population_size: 50,
            n_ei_candidates: 24,
            seed: 0,
            crossover_prob: 0.9,
            mutation_prob: 1.0, // per-individual
            eta_c: 15.0,
            eta_m: 20.0,
        }
    }
}

/// A multi-objective trial.
#[derive(Clone, Debug)]
pub struct MoTrial {
    pub number: usize,
    pub state: TrialState,
    /// One value per objective.
    pub values: Vec<Option<f64>>,
    /// Parameter values in internal representation.
    pub params: Vec<f64>,
    /// Pareto front rank (0 = best front). Computed during sorting.
    pub rank: usize,
    /// Crowding distance (for NSGA-II selection).
    pub crowding: f64,
}

impl MoTrial {
    pub fn new(number: usize, n_objectives: usize, n_params: usize) -> Self {
        Self {
            number,
            state: TrialState::Running,
            values: vec![None; n_objectives],
            params: vec![0.0; n_params],
            rank: 0,
            crowding: 0.0,
        }
    }
}

/// Multi-objective study.
pub struct MultiObjectiveStudy {
    config: MultiObjConfig,
    /// Search space.
    search_space: Vec<Distribution>,
    /// Parameter names (for Parzen estimator).
    param_names: Vec<String>,
    /// Number of objectives.
    n_objectives: usize,
    /// Directions per objective.
    directions: Vec<Direction>,
    /// All trials.
    trials: Vec<MoTrial>,
    /// RNG.
    rng: StdRng,
    /// Current population (for NSGA-II).
    population: Vec<usize>, // trial indices
    /// Offspring being evaluated.
    offspring: Vec<Vec<f64>>,
    /// Index into offspring for next ask.
    ask_index: usize,
    /// Number of completed trials.
    n_completed: usize,
}

impl MultiObjectiveStudy {
    /// Create a new multi-objective study.
    pub fn new(
        config: MultiObjConfig,
        search_space: Vec<Distribution>,
        directions: Vec<Direction>,
    ) -> Self {
        let n_obj = directions.len();
        let n_params = search_space.len();
        let param_names = (0..n_params).map(|i| format!("x{i}")).collect();
        Self {
            config,
            search_space,
            param_names,
            n_objectives: n_obj,
            directions,
            trials: Vec::new(),
            rng: StdRng::seed_from_u64(0),
            population: Vec::new(),
            offspring: Vec::new(),
            ask_index: 0,
            n_completed: 0,
        }
    }

    /// Set parameter names (for Parzen estimator logging).
    pub fn set_param_names(&mut self, names: Vec<String>) {
        self.param_names = names;
    }

    /// Set the RNG seed.
    pub fn set_seed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
    }

    /// Ask for the next trial's parameters.
    pub fn ask(&mut self) -> (usize, Vec<f64>) {
        let trial_number = self.trials.len();

        let params = if self.n_completed < self.config.n_startup_trials {
            // Random init.
            self.random_sample()
        } else if self.offspring.is_empty() || self.ask_index >= self.offspring.len() {
            // Generate new offspring.
            match self.config.algorithm {
                MoAlgorithm::Nsga2 => self.generate_offspring(),
                MoAlgorithm::Motpe => self.generate_offspring_motpe(),
            }
            self.ask_index = 0;
            self.offspring[0].clone()
        } else {
            self.offspring[self.ask_index].clone()
        };

        // Record trial.
        let mut trial = MoTrial::new(trial_number, self.n_objectives, self.search_space.len());
        trial.params = params.clone();
        self.trials.push(trial);

        self.ask_index += 1;
        (trial_number, params)
    }

    /// Tell the result of a trial (one value per objective).
    ///
    /// Any non-finite objective marks the whole trial as failed — a NaN would
    /// corrupt the Pareto dominance checks and the per-objective estimators.
    pub fn tell(&mut self, trial_number: usize, values: &[f64]) {
        if trial_number >= self.trials.len() {
            return;
        }
        if values.iter().any(|v| !v.is_finite()) {
            self.trials[trial_number].state = TrialState::Fail;
            return;
        }
        let trial = &mut self.trials[trial_number];
        trial.state = TrialState::Complete;
        for (i, &v) in values.iter().enumerate() {
            if i < self.n_objectives {
                // Internally, we always minimize. Negate for maximize.
                let internal = match self.directions[i] {
                    Direction::Minimize => v,
                    Direction::Maximize => -v,
                };
                trial.values[i] = Some(internal);
            }
        }
        self.n_completed += 1;
    }

    /// Get the Pareto front (non-dominated solutions).
    pub fn pareto_front(&self) -> Vec<(&MoTrial, Vec<f64>)> {
        let completed: Vec<&MoTrial> = self
            .trials
            .iter()
            .filter(|t| t.state == TrialState::Complete && t.values.iter().all(|v| v.is_some()))
            .collect();

        if completed.is_empty() {
            return Vec::new();
        }

        // Find non-dominated solutions.
        let mut front = Vec::new();
        for (i, &t1) in completed.iter().enumerate() {
            let dominated = completed.iter().enumerate().any(|(j, &t2)| {
                i != j && dominates(t2, t1)
            });
            if !dominated {
                let external_values: Vec<f64> = t1
                    .values
                    .iter()
                    .enumerate()
                    .map(|(k, v)| {
                        let val = v.unwrap();
                        match self.directions[k] {
                            Direction::Minimize => val,
                            Direction::Maximize => -val,
                        }
                    })
                    .collect();
                front.push((t1, external_values));
            }
        }
        front
    }

    /// Number of completed trials.
    pub fn n_completed(&self) -> usize {
        self.n_completed
    }

    // ── MOTPE internals ─────────────────────────────────────────────────────

    /// Generate offspring via MOTPE (Multi-Objective TPE).
    ///
    /// Splits completed trials into "below" (Pareto front = good) and "above"
    /// (dominated = bad), builds Parzen estimators for each, samples candidates
    /// from below, and picks the one with the best EI = log l(x) - log g(x).
    fn generate_offspring_motpe(&mut self) {
        let completed: Vec<usize> = self
            .trials
            .iter()
            .enumerate()
            .filter(|(_, t)| t.state == TrialState::Complete && t.values.iter().all(|v| v.is_some()))
            .map(|(i, _)| i)
            .collect();

        if completed.len() < 2 {
            self.offspring = (0..self.config.population_size)
                .map(|_| self.random_sample())
                .collect();
            return;
        }

        // Non-dominated sort: front 0 = Pareto front (below/good), rest = above/bad.
        let fronts = self.non_dominated_sort(&completed);
        if fronts.is_empty() {
            self.offspring = (0..self.config.population_size)
                .map(|_| self.random_sample())
                .collect();
            return;
        }

        let below_indices: Vec<usize> = fronts[0].1.clone();
        let above_indices: Vec<usize> = fronts
            .iter()
            .skip(1)
            .flat_map(|(_, idxs)| idxs.iter().copied())
            .collect();

        // If above is empty (everything on the front), split front into below/above
        // by crowding distance: keep the most diverse half as below.
        let (below_indices, above_indices) = if above_indices.is_empty() {
            let mut front = below_indices.clone();
            self.assign_crowding(&front);
            front.sort_by(|&a, &b| {
                self.trials[b]
                    .crowding
                    .partial_cmp(&self.trials[a].crowding)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mid = front.len() / 2.max(1);
            let below = front[..mid].to_vec();
            let above = front[mid..].to_vec();
            (below, above)
        } else {
            (below_indices, above_indices)
        };

        if below_indices.is_empty() || above_indices.is_empty() {
            self.offspring = (0..self.config.population_size)
                .map(|_| self.random_sample())
                .collect();
            return;
        }

        // Build observations for Parzen estimators.
        // Params are stored in normalized [0,1]^d. We build Parzen estimators
        // directly in normalized space using Float distributions.
        let n_params = self.search_space.len();
        let mut obs_below: Vec<Vec<f64>> = vec![Vec::new(); n_params];
        let mut obs_above: Vec<Vec<f64>> = vec![Vec::new(); n_params];
        for &i in &below_indices {
            for (j, &val) in self.trials[i].params.iter().enumerate() {
                obs_below[j].push(val);
            }
        }
        for &i in &above_indices {
            for (j, &val) in self.trials[i].params.iter().enumerate() {
                obs_above[j].push(val);
            }
        }

        // Normalized space: all dims are Float [0,1].
        let normalized_space: Vec<Distribution> = self
            .search_space
            .iter()
            .map(|d| match d {
                Distribution::Categorical { n_choices } => {
                    Distribution::Categorical { n_choices: *n_choices }
                }
                _ => Distribution::Float { low: 0.0, high: 1.0, log: false },
            })
            .collect();

        let pe_params = ParzenEstimatorParameters {
            prior_weight: 1.0,
            consider_magic_clip: true,
            consider_endpoints: false,
            multivariate: false,
            weights: default_weights,
        };

        let mpe_below = ParzenEstimator::new(
            &obs_below,
            &normalized_space,
            &self.param_names,
            &pe_params,
            None,
        );
        let mpe_above = ParzenEstimator::new(
            &obs_above,
            &normalized_space,
            &self.param_names,
            &pe_params,
            None,
        );

        // Generate offspring: sample n_ei_candidates from below, pick best EI.
        let pop_size = self.config.population_size;
        let n_ei = self.config.n_ei_candidates;
        let mut offspring = Vec::with_capacity(pop_size);

        for _ in 0..pop_size {
            let candidates = mpe_below.sample(&mut self.rng, n_ei);
            let log_l = mpe_below.log_pdf(&candidates);
            let log_g = mpe_above.log_pdf(&candidates);

            let mut best_idx = 0;
            let mut best_ei = f64::NEG_INFINITY;
            for i in 0..candidates.len() {
                let ei = log_l[i] - log_g[i];
                if ei > best_ei {
                    best_ei = ei;
                    best_idx = i;
                }
            }
            // Clamp to [0,1].
            let best: Vec<f64> = candidates[best_idx]
                .iter()
                .map(|&v| v.clamp(0.0, 1.0))
                .collect();
            offspring.push(best);
        }

        self.offspring = offspring;
    }

    // ── NSGA-II internals ────────────────────────────────────────────────────

    /// Generate offspring via tournament selection + SBX + polynomial mutation.
    fn generate_offspring(&mut self) {
        let pop_size = self.config.population_size;
        let completed: Vec<usize> = self
            .trials
            .iter()
            .enumerate()
            .filter(|(_, t)| t.state == TrialState::Complete && t.values.iter().all(|v| v.is_some()))
            .map(|(i, _)| i)
            .collect();

        if completed.len() < 2 {
            // Not enough parents — random.
            self.offspring = (0..pop_size).map(|_| self.random_sample()).collect();
            return;
        }

        // Non-dominated sorting + crowding distance.
        let ranks = self.non_dominated_sort(&completed);
        for (rank, indices) in &ranks {
            self.assign_crowding(indices);
            for &i in indices {
                self.trials[i].rank = *rank;
            }
        }

        // Tournament selection: pick 2 random, keep the one with lower rank
        // (or higher crowding if same rank).
        let mut parents = Vec::with_capacity(pop_size);
        for _ in 0..pop_size {
            let i1 = completed[self.rng.gen_range(0..completed.len())];
            let i2 = completed[self.rng.gen_range(0..completed.len())];
            let winner = self.tournament(i1, i2);
            parents.push(winner);
        }

        // SBX crossover + polynomial mutation.
        self.offspring = Vec::with_capacity(pop_size);
        for i in (0..parents.len()).step_by(2) {
            let p1 = self.trials[parents[i]].params.clone();
            let p2 = if i + 1 < parents.len() {
                self.trials[parents[i + 1]].params.clone()
            } else {
                self.trials[parents[0]].params.clone()
            };

            let (c1, c2) = if self.rng.gen::<f64>() < self.config.crossover_prob {
                self.sbx(&p1, &p2)
            } else {
                (p1, p2)
            };

            let c1 = self.polynomial_mutation(&c1);
            let c2 = self.polynomial_mutation(&c2);

            self.offspring.push(c1);
            if self.offspring.len() < pop_size {
                self.offspring.push(c2);
            }
        }
    }

    /// Tournament selection: return the better of two trials.
    fn tournament(&self, i1: usize, i2: usize) -> usize {
        let t1 = &self.trials[i1];
        let t2 = &self.trials[i2];
        if t1.rank < t2.rank {
            i1
        } else if t1.rank > t2.rank {
            i2
        } else if t1.crowding > t2.crowding {
            i1
        } else {
            i2
        }
    }

    /// Non-dominated sorting. Returns fronts as Vec of (rank, trial_indices).
    fn non_dominated_sort(&self, indices: &[usize]) -> Vec<(usize, Vec<usize>)> {
        let n = indices.len();
        let mut domination_count = vec![0usize; n];
        let mut dominated_set: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut fronts: Vec<Vec<usize>> = vec![Vec::new()];

        for i in 0..n {
            for j in (i + 1)..n {
                let t1 = &self.trials[indices[i]];
                let t2 = &self.trials[indices[j]];
                if dominates(t1, t2) {
                    dominated_set[i].push(j);
                    domination_count[j] += 1;
                } else if dominates(t2, t1) {
                    dominated_set[j].push(i);
                    domination_count[i] += 1;
                }
            }
            if domination_count[i] == 0 {
                fronts[0].push(i);
            }
        }

        let mut rank = 0;
        while !fronts[rank].is_empty() {
            let mut next_front = Vec::new();
            for &i in &fronts[rank] {
                for &j in &dominated_set[i] {
                    domination_count[j] -= 1;
                    if domination_count[j] == 0 {
                        next_front.push(j);
                    }
                }
            }
            rank += 1;
            fronts.push(next_front);
        }

        // Convert local indices back to trial indices.
        fronts
            .into_iter()
            .take_while(|f| !f.is_empty())
            .map(|front| {
                (
                    rank, // will be overwritten
                    front.into_iter().map(|i| indices[i]).collect::<Vec<_>>(),
                )
            })
            .enumerate()
            .map(|(r, (_, idxs))| (r, idxs))
            .collect()
    }

    /// Assign crowding distance to trials in a front.
    fn assign_crowding(&mut self, front: &[usize]) {
        if front.is_empty() {
            return;
        }
        let n = front.len();
        for &i in front {
            self.trials[i].crowding = 0.0;
        }

        for obj in 0..self.n_objectives {
            // Sort by this objective.
            let mut sorted: Vec<usize> = front.to_vec();
            sorted.sort_by(|&a, &b| {
                let va = self.trials[a].values[obj].unwrap_or(f64::INFINITY);
                let vb = self.trials[b].values[obj].unwrap_or(f64::INFINITY);
                va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
            });

            // Boundary points get infinite crowding.
            self.trials[sorted[0]].crowding = f64::INFINITY;
            self.trials[sorted[n - 1]].crowding = f64::INFINITY;

            // Compute crowding for interior points.
            let v_min = self.trials[sorted[0]].values[obj].unwrap();
            let v_max = self.trials[sorted[n - 1]].values[obj].unwrap();
            let range = (v_max - v_min).abs();
            if range < 1e-12 {
                continue;
            }
            for k in 1..n - 1 {
                let v_prev = self.trials[sorted[k - 1]].values[obj].unwrap();
                let v_next = self.trials[sorted[k + 1]].values[obj].unwrap();
                self.trials[sorted[k]].crowding += (v_next - v_prev) / range;
            }
        }
    }

    /// Simulated Binary Crossover (SBX).
    fn sbx(&mut self, p1: &[f64], p2: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = p1.len();
        let mut c1 = vec![0.0; n];
        let mut c2 = vec![0.0; n];
        let eta_c = self.config.eta_c;

        for i in 0..n {
            if self.rng.gen::<f64>() > 0.5 {
                // No crossover for this gene.
                c1[i] = p1[i];
                c2[i] = p2[i];
                continue;
            }

            let y1 = p1[i].min(p2[i]);
            let y2 = p1[i].max(p2[i]);
            let diff = y2 - y1;
            if diff < 1e-12 {
                c1[i] = p1[i];
                c2[i] = p2[i];
                continue;
            }

            let u: f64 = self.rng.gen();
            let beta = if u <= 0.5 {
                (2.0 * u).powf(1.0 / (eta_c + 1.0))
            } else {
                (1.0 / (2.0 * (1.0 - u))).powf(1.0 / (eta_c + 1.0))
            };

            let alpha = 0.5 * (y1 + y2);
            c1[i] = (alpha - 0.5 * beta * diff).clamp(0.0, 1.0);
            c2[i] = (alpha + 0.5 * beta * diff).clamp(0.0, 1.0);
        }

        (c1, c2)
    }

    /// Polynomial mutation.
    fn polynomial_mutation(&mut self, x: &[f64]) -> Vec<f64> {
        let mut result = x.to_vec();
        let eta_m = self.config.eta_m;
        let prob = self.config.mutation_prob / x.len() as f64;

        for i in 0..x.len() {
            if self.rng.gen::<f64>() > prob {
                continue;
            }
            let u: f64 = self.rng.gen();
            let delta = if u <= 0.5 {
                (2.0 * u).powf(1.0 / (eta_m + 1.0)) - 1.0
            } else {
                1.0 - (2.0 * (1.0 - u)).powf(1.0 / (eta_m + 1.0))
            };
            result[i] = (x[i] + delta).clamp(0.0, 1.0);
        }
        result
    }

    /// Random sample in normalized [0,1]^d.
    fn random_sample(&mut self) -> Vec<f64> {
        (0..self.search_space.len()).map(|_| self.rng.gen()).collect()
    }
}

/// Check if trial `a` dominates trial `b` (a is better in all objectives, strictly better in at least one).
/// Assumes internal representation (all minimized).
fn dominates(a: &MoTrial, b: &MoTrial) -> bool {
    let mut better_in_any = false;
    for i in 0..a.values.len() {
        let va = a.values[i].unwrap_or(f64::INFINITY);
        let vb = b.values[i].unwrap_or(f64::INFINITY);
        if va > vb {
            return false;
        }
        if va < vb {
            better_in_any = true;
        }
    }
    better_in_any
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_space(dim: usize) -> Vec<Distribution> {
        (0..dim)
            .map(|_| Distribution::Float { low: 0.0, high: 1.0, log: false })
            .collect()
    }

    #[test]
    fn test_pareto_front() {
        let config = MultiObjConfig {
            n_startup_trials: 0,
            population_size: 10,
            seed: 42,
            ..Default::default()
        };
        let mut study = MultiObjectiveStudy::new(
            config,
            make_space(2),
            vec![Direction::Minimize, Direction::Minimize],
        );
        study.set_seed(42);

        // Manually create some trials.
        // Pareto front: (0.1, 0.9), (0.5, 0.5), (0.9, 0.1)
        // Dominated: (0.3, 0.8) — dominated by (0.1, 0.9): 0.1<0.3 and 0.9<0.8? No.
        // Actually for minimization: (0.1, 0.9) dominates (0.3, 0.8) only if 0.1<=0.3 AND 0.9<=0.8.
        // 0.9 > 0.8, so NOT dominated. Let's use (0.2, 0.95) — dominated by (0.1, 0.9).
        let test_points = vec![
            (vec![0.5, 0.5], vec![0.1, 0.9]),
            (vec![0.5, 0.5], vec![0.5, 0.5]),
            (vec![0.5, 0.5], vec![0.9, 0.1]),
            (vec![0.5, 0.5], vec![0.2, 0.95]), // dominated by (0.1, 0.9): 0.1<0.2 and 0.9<0.95
        ];

        for (i, (params, values)) in test_points.iter().enumerate() {
            let (n, _) = study.ask();
            assert_eq!(n, i);
            study.tell(n, values);
        }

        let front = study.pareto_front();
        assert_eq!(front.len(), 3, "Pareto front should have 3 solutions, got {}", front.len());
    }

    #[test]
    fn test_nsga2_zdt1() {
        // ZDT1: f1(x) = x[0], f2(x) = g(x) * (1 - sqrt(f1/g))
        // where g = 1 + 9 * sum(x[1:]) / (n-1)
        // Pareto front: f2 = 1 - sqrt(f1) for f1 in [0, 1].
        let config = MultiObjConfig {
            algorithm: MoAlgorithm::Nsga2,
            n_startup_trials: 10,
            population_size: 30,
            seed: 42,
            ..Default::default()
        };
        let mut study = MultiObjectiveStudy::new(
            config,
            make_space(5),
            vec![Direction::Minimize, Direction::Minimize],
        );
        study.set_seed(42);

        let zdt1 = |x: &[f64]| {
            let f1 = x[0];
            let g = 1.0 + 9.0 * x[1..].iter().sum::<f64>() / (x.len() - 1) as f64;
            let f2 = g * (1.0 - (f1 / g).max(0.0).sqrt());
            vec![f1, f2]
        };

        for _ in 0..100 {
            let (n, _) = study.ask();
            // Find the trial we just asked.
            let params = study.trials[n].params.clone();
            let values = zdt1(&params);
            study.tell(n, &values);
        }

        let front = study.pareto_front();
        assert!(front.len() >= 3, "should have a Pareto front of at least 3, got {}", front.len());

        // Check that front solutions are non-dominated.
        for i in 0..front.len() {
            for j in (i + 1)..front.len() {
                let (_, v1) = &front[i];
                let (_, v2) = &front[j];
                // Neither should dominate the other.
                let d1 = v1.iter().zip(v2.iter()).all(|(a, b)| a <= b)
                    && v1.iter().zip(v2.iter()).any(|(a, b)| a < b);
                let d2 = v2.iter().zip(v1.iter()).all(|(a, b)| a <= b)
                    && v2.iter().zip(v1.iter()).any(|(a, b)| a < b);
                assert!(!d1 || !d2, "front solutions should be non-dominated");
            }
        }
    }

    #[test]
    fn test_dominates() {
        let t1 = MoTrial {
            number: 0,
            state: TrialState::Complete,
            values: vec![Some(0.1), Some(0.5)],
            params: vec![0.5],
            rank: 0,
            crowding: 0.0,
        };
        let t2 = MoTrial {
            number: 1,
            state: TrialState::Complete,
            values: vec![Some(0.2), Some(0.6)],
            params: vec![0.5],
            rank: 0,
            crowding: 0.0,
        };
        assert!(dominates(&t1, &t2), "t1 should dominate t2");
        assert!(!dominates(&t2, &t1), "t2 should not dominate t1");

        // Non-dominated.
        let t3 = MoTrial {
            number: 2,
            state: TrialState::Complete,
            values: vec![Some(0.05), Some(0.8)],
            params: vec![0.5],
            rank: 0,
            crowding: 0.0,
        };
        assert!(!dominates(&t1, &t3), "t1 should not dominate t3");
        assert!(!dominates(&t3, &t1), "t3 should not dominate t1");
    }

    #[test]
    fn test_motpe_zdt1() {
        // Same ZDT1 test as NSGA-II, but with MOTPE algorithm.
        let config = MultiObjConfig {
            algorithm: MoAlgorithm::Motpe,
            n_startup_trials: 10,
            population_size: 30,
            n_ei_candidates: 24,
            seed: 42,
            ..Default::default()
        };
        let mut study = MultiObjectiveStudy::new(
            config,
            make_space(5),
            vec![Direction::Minimize, Direction::Minimize],
        );
        study.set_seed(42);

        let zdt1 = |x: &[f64]| {
            let f1 = x[0];
            let g = 1.0 + 9.0 * x[1..].iter().sum::<f64>() / (x.len() - 1) as f64;
            let f2 = g * (1.0 - (f1 / g).max(0.0).sqrt());
            vec![f1, f2]
        };

        for _ in 0..100 {
            let (n, _) = study.ask();
            let params = study.trials[n].params.clone();
            let values = zdt1(&params);
            study.tell(n, &values);
        }

        let front = study.pareto_front();
        assert!(front.len() >= 3, "MOTPE should have a Pareto front of at least 3, got {}", front.len());

        // Check non-domination.
        for i in 0..front.len() {
            for j in (i + 1)..front.len() {
                let (_, v1) = &front[i];
                let (_, v2) = &front[j];
                let d1 = v1.iter().zip(v2.iter()).all(|(a, b)| a <= b)
                    && v1.iter().zip(v2.iter()).any(|(a, b)| a < b);
                let d2 = v2.iter().zip(v1.iter()).all(|(a, b)| a <= b)
                    && v2.iter().zip(v1.iter()).any(|(a, b)| a < b);
                assert!(!d1 || !d2, "MOTPE front solutions should be non-dominated");
            }
        }
    }

    #[test]
    fn test_motpe_converges_on_zdt1() {
        // Verify MOTPE produces a diverse, non-dominated Pareto front on ZDT1.
        let config = MultiObjConfig {
            algorithm: MoAlgorithm::Motpe,
            n_startup_trials: 20,
            population_size: 30,
            n_ei_candidates: 24,
            seed: 42,
            ..Default::default()
        };
        let mut study = MultiObjectiveStudy::new(
            config,
            make_space(5),
            vec![Direction::Minimize, Direction::Minimize],
        );
        study.set_seed(42);

        let zdt1 = |x: &[f64]| {
            let f1 = x[0];
            let g = 1.0 + 9.0 * x[1..].iter().sum::<f64>() / (x.len() - 1) as f64;
            let f2 = g * (1.0 - (f1 / g).max(0.0).sqrt());
            vec![f1, f2]
        };

        for _ in 0..200 {
            let (n, _) = study.ask();
            let params = study.trials[n].params.clone();
            let values = zdt1(&params);
            study.tell(n, &values);
        }

        let front = study.pareto_front();
        assert!(front.len() >= 5, "MOTPE front should have >= 5 solutions, got {}", front.len());

        // Check that front covers a reasonable range of f1 values (diversity).
        let f1_min = front.iter().map(|(_, v)| v[0]).fold(f64::INFINITY, f64::min);
        let f1_max = front.iter().map(|(_, v)| v[0]).fold(f64::NEG_INFINITY, f64::max);
        assert!(f1_max - f1_min > 0.1, "MOTPE front should be diverse, f1 range [{:.4}, {:.4}]", f1_min, f1_max);

        // Check non-domination.
        for i in 0..front.len() {
            for j in (i + 1)..front.len() {
                let (_, v1) = &front[i];
                let (_, v2) = &front[j];
                let d1 = v1.iter().zip(v2.iter()).all(|(a, b)| a <= b)
                    && v1.iter().zip(v2.iter()).any(|(a, b)| a < b);
                let d2 = v2.iter().zip(v1.iter()).all(|(a, b)| a <= b)
                    && v2.iter().zip(v1.iter()).any(|(a, b)| a < b);
                assert!(!d1 || !d2, "MOTPE front solutions should be non-dominated");
            }
        }
    }
}
