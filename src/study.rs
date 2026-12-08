//! Study wrapper with ask/tell API — replaces Optuna's Study + Trial management.
//!
//! Provides a simple ask/tell interface:
//!   1. `study.ask()` → returns parameter values for the next trial
//!   2. User evaluates the objective function
//!   3. `study.tell(trial_number, value)` → records the result
//!
//! Supports:
//! - Random sampling during startup (first n_startup_trials)
//! - Categorical parameters with string choices (string ↔ index mapping)
//! - Warm-start from previous trial history
//! - constant_liar for async pipelining (running trials included in "above")
//! - Direction: minimize or maximize

use crate::parzen_estimator::Distribution;
use crate::sampler::{Trial, TrialState, TpeSampler, TpeSamplerConfig};
use crate::tpe_profile_enabled;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Optimization direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Minimize,
    Maximize,
}

/// Search space specification: parameter name → distribution + optional choices.
#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub name: String,
    pub distribution: Distribution,
    /// For categorical: the string choices (index → string).
    pub choices: Option<Vec<String>>,
}

/// Study: manages trial history and suggests new parameters.
pub struct Study {
    sampler: TpeSampler,
    search_space: Vec<Distribution>,
    param_names: Vec<String>,
    param_specs: Vec<ParamSpec>,
    direction: Direction,
    rng: StdRng,
    trials: Vec<Trial>,
    /// Maps categorical param index → list of choice strings.
    categorical_maps: Vec<Option<Vec<String>>>,
    /// Pending trial numbers that have been asked but not told.
    pending: Vec<usize>,
}

impl Study {
    /// Create a new study.
    pub fn new(config: TpeSamplerConfig, param_specs: Vec<ParamSpec>, direction: Direction) -> Self {
        let search_space: Vec<Distribution> = param_specs.iter().map(|p| p.distribution.clone()).collect();
        let param_names: Vec<String> = param_specs.iter().map(|p| p.name.clone()).collect();
        let categorical_maps: Vec<Option<Vec<String>>> = param_specs
            .iter()
            .map(|p| p.choices.clone())
            .collect();

        let rng = StdRng::seed_from_u64(config.seed);

        Self {
            sampler: TpeSampler::new(config),
            search_space,
            param_names,
            param_specs,
            direction,
            rng,
            trials: Vec::new(),
            categorical_maps,
            pending: Vec::new(),
        }
    }

    /// Ask for the next trial's parameters.
    ///
    /// Returns (trial_number, params) where params is a map of param_name → value.
    /// For categorical params, the value is the string choice.
    /// For numerical params, the value is f64.
    pub fn ask(&mut self) -> (usize, Vec<ParamValue>) {
        let t_total = std::time::Instant::now();
        let trial_number = self.trials.len();

        // Try TPE sampling.
        let t_sample = std::time::Instant::now();
        let sampled = self.sampler.sample(
            &self.trials,
            &self.search_space,
            &self.param_names,
            &mut self.rng,
        );
        let sample_us = t_sample.elapsed().as_micros();

        let t_random = std::time::Instant::now();
        let params: Vec<f64> = if sampled.is_empty() {
            // Startup: random sampling.
            self.random_sample()
        } else {
            sampled
        };
        let random_us = t_random.elapsed().as_micros();

        // Create trial record.
        let t_record = std::time::Instant::now();
        let trial = Trial {
            number: trial_number,
            state: TrialState::Running,
            value: None,
            params: params.clone(),
        };
        self.trials.push(trial);
        self.pending.push(trial_number);
        let record_us = t_record.elapsed().as_micros();

        // Convert to external representation.
        let t_ext = std::time::Instant::now();
        let external: Vec<ParamValue> = self.to_external(&params);
        let ext_us = t_ext.elapsed().as_micros();
        let total_us = t_total.elapsed().as_micros();

        if tpe_profile_enabled() {
            eprintln!(
                "[tpe-profile] study.ask total={}μs sample={} random/clone={} record={} to_external={} trial={}",
                total_us, sample_us, random_us, record_us, ext_us, trial_number
            );
        }

        (trial_number, external)
    }

    /// Tell the result of a trial.
    ///
    /// Non-finite values (NaN/±inf) are rejected and the trial is marked as
    /// failed — a NaN value would land in the `above` split with maximum
    /// weight and poison every subsequent `ask`.
    pub fn tell(&mut self, trial_number: usize, value: f64) {
        if trial_number >= self.trials.len() {
            return;
        }
        if !value.is_finite() {
            self.trials[trial_number].state = TrialState::Fail;
            self.pending.retain(|&n| n != trial_number);
            return;
        }
        self.trials[trial_number].state = TrialState::Complete;
        // For maximization, negate the value internally (we minimize).
        let internal_value = match self.direction {
            Direction::Minimize => value,
            Direction::Maximize => -value,
        };
        self.trials[trial_number].value = Some(internal_value);
        self.pending.retain(|&n| n != trial_number);
    }

    /// Tell a trial as failed (no value).
    pub fn tell_fail(&mut self, trial_number: usize) {
        if trial_number >= self.trials.len() {
            return;
        }
        self.trials[trial_number].state = TrialState::Fail;
        self.pending.retain(|&n| n != trial_number);
    }

    /// Get the best trial so far (lowest internal value = best).
    pub fn best_trial(&self) -> Option<&Trial> {
        self.trials
            .iter()
            .filter(|t| t.state == TrialState::Complete && t.value.is_some())
            .min_by(|a, b| a.value.partial_cmp(&b.value).unwrap_or(std::cmp::Ordering::Equal))
    }

    /// Get the best trial's external value (un-negated for maximize).
    pub fn best_value(&self) -> Option<f64> {
        self.best_trial().map(|t| {
            let v = t.value.unwrap();
            match self.direction {
                Direction::Minimize => v,
                Direction::Maximize => -v,
            }
        })
    }

    /// Get the best trial's external params.
    pub fn best_params(&self) -> Option<Vec<ParamValue>> {
        self.best_trial().map(|t| self.to_external(&t.params))
    }

    /// Number of completed trials.
    pub fn n_completed(&self) -> usize {
        self.trials
            .iter()
            .filter(|t| t.state == TrialState::Complete)
            .count()
    }

    /// Number of total trials (including running/failed).
    pub fn n_trials(&self) -> usize {
        self.trials.len()
    }

    /// Load warm-start trials from external history.
    ///
    /// `history` = list of (params, value) pairs from previous runs.
    /// Params use external representation (strings for categorical).
    pub fn warm_start(&mut self, history: &[(Vec<ParamValue>, f64)]) {
        for (params, value) in history {
            if !value.is_finite() {
                continue;
            }
            let internal = self.to_internal(params);
            let trial_number = self.trials.len();
            let internal_value = match self.direction {
                Direction::Minimize => *value,
                Direction::Maximize => -*value,
            };
            self.trials.push(Trial {
                number: trial_number,
                state: TrialState::Complete,
                value: Some(internal_value),
                params: internal,
            });
        }
    }

    /// Generate random parameters within the search space.
    fn random_sample(&mut self) -> Vec<f64> {
        self.search_space
            .iter()
            .map(|dist| match dist {
                Distribution::Float { low, high, log } => {
                    if *log {
                        let log_low = low.ln();
                        let log_high = high.ln();
                        let r: f64 = self.rng.gen();
                        (log_low + r * (log_high - log_low)).exp()
                    } else {
                        let r: f64 = self.rng.gen();
                        low + r * (high - low)
                    }
                }
                Distribution::Int { low, high, step, log } => {
                    if *log {
                        let log_low = low.ln();
                        let log_high = high.ln();
                        let r: f64 = self.rng.gen();
                        let val = (log_low + r * (log_high - log_low)).exp();
                        // Quantize to step.
                        let val = low + ((val - low) / step).round() * step;
                        val.clamp(*low, *high)
                    } else {
                        let n_steps = ((high - low) / step).round() as usize + 1;
                        let idx: usize = self.rng.gen_range(0..n_steps);
                        low + idx as f64 * step
                    }
                }
                Distribution::Categorical { n_choices } => {
                    let idx: usize = self.rng.gen_range(0..*n_choices);
                    idx as f64
                }
            })
            .collect()
    }

    /// Convert internal representation to external (strings for categorical).
    fn to_external(&self, internal: &[f64]) -> Vec<ParamValue> {
        internal
            .iter()
            .enumerate()
            .map(|(i, &val)| {
                let name = &self.param_names[i];
                if let Some(Some(choices)) = self.categorical_maps.get(i) {
                    let idx = val as usize;
                    let choice = choices.get(idx).cloned().unwrap_or_default();
                    ParamValue {
                        name: name.clone(),
                        value: ParamValueEnum::Categorical(choice),
                    }
                } else {
                    match &self.param_specs[i].distribution {
                        // Non-integer low/step (e.g. positionFraction 0.10-0.60 step 0.05)
                        // must stay Float, otherwise `val as i64` truncates to 0.
                        Distribution::Int { low, step, .. } => {
                            if low.fract() != 0.0 || step.fract() != 0.0 {
                                ParamValue {
                                    name: name.clone(),
                                    value: ParamValueEnum::Float(val),
                                }
                            } else {
                                ParamValue {
                                    name: name.clone(),
                                    value: ParamValueEnum::Int(val as i64),
                                }
                            }
                        }
                        _ => ParamValue {
                            name: name.clone(),
                            value: ParamValueEnum::Float(val),
                        },
                    }
                }
            })
            .collect()
    }

    /// Convert external representation to internal (indices for categorical).
    ///
    /// Params are matched **by name**, not by position: warm-start history
    /// arrives as a `Vec<ParamValue>` built from a HashMap, so its order is
    /// arbitrary and positional mapping would put values on the wrong axes.
    /// Axes missing from the entry get a deterministic midpoint default.
    fn to_internal(&self, external: &[ParamValue]) -> Vec<f64> {
        self.param_specs
            .iter()
            .enumerate()
            .map(|(i, spec)| {
                let pv = match external.iter().find(|pv| pv.name == spec.name) {
                    Some(pv) => pv,
                    None => {
                        return match &spec.distribution {
                            Distribution::Float { low, high, .. } => (low + high) / 2.0,
                            Distribution::Int { low, high, step, .. } => {
                                let mid = (low + high) / 2.0;
                                low + ((mid - low) / step).round() * step
                            }
                            Distribution::Categorical { .. } => 0.0,
                        };
                    }
                };
                if let Some(Some(choices)) = self.categorical_maps.get(i) {
                    match &pv.value {
                        ParamValueEnum::Categorical(s) => {
                            choices.iter().position(|c| c == s).map(|p| p as f64).unwrap_or(0.0)
                        }
                        ParamValueEnum::Float(f) => *f,
                        ParamValueEnum::Int(n) => *n as f64,
                    }
                } else {
                    match &pv.value {
                        ParamValueEnum::Float(f) => *f,
                        ParamValueEnum::Int(n) => *n as f64,
                        ParamValueEnum::Categorical(_) => 0.0,
                    }
                }
            })
            .collect()
    }
}

/// A parameter value in external representation.
#[derive(Clone, Debug)]
pub struct ParamValue {
    pub name: String,
    pub value: ParamValueEnum,
}

/// Parameter value type.
#[derive(Clone, Debug)]
pub enum ParamValueEnum {
    Float(f64),
    Int(i64),
    Categorical(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    

    fn make_float_spec(name: &str, low: f64, high: f64) -> ParamSpec {
        ParamSpec {
            name: name.to_string(),
            distribution: Distribution::Float { low, high, log: false },
            choices: None,
        }
    }

    fn make_categorical_spec(name: &str, choices: &[&str]) -> ParamSpec {
        ParamSpec {
            name: name.to_string(),
            distribution: Distribution::Categorical { n_choices: choices.len() },
            choices: Some(choices.iter().map(|s| s.to_string()).collect()),
        }
    }

    #[test]
    fn test_ask_tell_basic() {
        let config = TpeSamplerConfig {
            n_startup_trials: 3,
            seed: 42,
            ..Default::default()
        };
        let specs = vec![make_float_spec("x", 0.0, 10.0)];
        let mut study = Study::new(config, specs, Direction::Minimize);

        // First 3 trials should be random (startup).
        for i in 0..3 {
            let (n, params) = study.ask();
            assert_eq!(n, i);
            assert_eq!(params.len(), 1);
            study.tell(n, (n as f64) * 2.0);
        }

        // 4th trial should use TPE.
        let (n, params) = study.ask();
        assert_eq!(n, 3);
        assert!(params[0].as_float().unwrap() >= 0.0);
        assert!(params[0].as_float().unwrap() <= 10.0);
    }

    #[test]
    fn test_categorical_mapping() {
        let config = TpeSamplerConfig {
            n_startup_trials: 2,
            seed: 42,
            ..Default::default()
        };
        let specs = vec![make_categorical_spec("strategy", &["conservative", "aggressive", "balanced"])];
        let mut study = Study::new(config, specs, Direction::Minimize);

        let (n, params) = study.ask();
        assert_eq!(params[0].name, "strategy");
        let choice = params[0].as_categorical().unwrap();
        assert!(
            ["conservative", "aggressive", "balanced"].contains(&choice.as_str()),
            "invalid choice: {choice}"
        );
        study.tell(n, 1.0);
    }

    #[test]
    fn test_best_trial_minimize() {
        let config = TpeSamplerConfig {
            n_startup_trials: 1,
            seed: 42,
            ..Default::default()
        };
        let specs = vec![make_float_spec("x", 0.0, 10.0)];
        let mut study = Study::new(config, specs, Direction::Minimize);

        for i in 0..5 {
            let (n, _) = study.ask();
            study.tell(n, (i as f64) * 2.0); // values: 0, 2, 4, 6, 8
        }

        let best = study.best_value().unwrap();
        assert!((best - 0.0).abs() < 1e-10, "best should be 0, got {best}");
    }

    #[test]
    fn test_best_trial_maximize() {
        let config = TpeSamplerConfig {
            n_startup_trials: 1,
            seed: 42,
            ..Default::default()
        };
        let specs = vec![make_float_spec("x", 0.0, 10.0)];
        let mut study = Study::new(config, specs, Direction::Maximize);

        for i in 0..5 {
            let (n, _) = study.ask();
            study.tell(n, (i as f64) * 2.0); // values: 0, 2, 4, 6, 8
        }

        let best = study.best_value().unwrap();
        assert!((best - 8.0).abs() < 1e-10, "best should be 8, got {best}");
    }

    #[test]
    fn test_warm_start() {
        let config = TpeSamplerConfig {
            n_startup_trials: 5,
            seed: 42,
            ..Default::default()
        };
        let specs = vec![make_float_spec("x", 0.0, 10.0)];
        let mut study = Study::new(config, specs, Direction::Minimize);

        // Warm start with 5 trials.
        let history = vec![
            (vec![ParamValue { name: "x".into(), value: ParamValueEnum::Float(3.0) }], 3.0),
            (vec![ParamValue { name: "x".into(), value: ParamValueEnum::Float(1.0) }], 1.0),
            (vec![ParamValue { name: "x".into(), value: ParamValueEnum::Float(5.0) }], 5.0),
            (vec![ParamValue { name: "x".into(), value: ParamValueEnum::Float(2.0) }], 2.0),
            (vec![ParamValue { name: "x".into(), value: ParamValueEnum::Float(4.0) }], 4.0),
        ];
        study.warm_start(&history);

        assert_eq!(study.n_completed(), 5);
        assert_eq!(study.n_trials(), 5);
        let best = study.best_value().unwrap();
        assert!((best - 1.0).abs() < 1e-10, "best should be 1.0, got {best}");

        // Next ask should use TPE (we have 5 completed >= n_startup=5).
        let (n, params) = study.ask();
        assert_eq!(n, 5);
        assert!(params[0].as_float().unwrap() >= 0.0 && params[0].as_float().unwrap() <= 10.0);
    }

    #[test]
    fn test_warm_start_maps_params_by_name() {
        // Warm-start entries arrive as Vec<ParamValue> built from a HashMap —
        // arbitrary order. to_internal must map by name, not position.
        let config = TpeSamplerConfig {
            n_startup_trials: 1,
            seed: 42,
            ..Default::default()
        };
        let specs = vec![
            make_float_spec("x", 0.0, 10.0),
            make_categorical_spec("y", &["a", "b", "c"]),
        ];
        let mut study = Study::new(config, specs, Direction::Minimize);

        // Entry carries params in REVERSED order: y first, x second.
        let history = vec![(
            vec![
                ParamValue { name: "y".into(), value: ParamValueEnum::Categorical("c".into()) },
                ParamValue { name: "x".into(), value: ParamValueEnum::Float(7.0) },
            ],
            1.0,
        )];
        study.warm_start(&history);

        let trial = &study.trials[0];
        assert_eq!(trial.params.len(), 2, "internal vec must match search space size");
        assert!((trial.params[0] - 7.0).abs() < 1e-10, "x axis should be 7.0, got {}", trial.params[0]);
        assert!((trial.params[1] - 2.0).abs() < 1e-10, "y axis should be categorical idx 2, got {}", trial.params[1]);
    }

    #[test]
    fn test_warm_start_missing_axis_gets_default() {
        let config = TpeSamplerConfig {
            n_startup_trials: 1,
            seed: 42,
            ..Default::default()
        };
        let specs = vec![
            make_float_spec("x", 0.0, 10.0),
            make_categorical_spec("y", &["a", "b", "c"]),
        ];
        let mut study = Study::new(config, specs, Direction::Minimize);

        // Entry only carries x; y must get a deterministic default (idx 0).
        let history = vec![(
            vec![ParamValue { name: "x".into(), value: ParamValueEnum::Float(4.0) }],
            1.0,
        )];
        study.warm_start(&history);

        let trial = &study.trials[0];
        assert_eq!(trial.params.len(), 2);
        assert!((trial.params[0] - 4.0).abs() < 1e-10);
        assert!((trial.params[1] - 0.0).abs() < 1e-10, "missing categorical defaults to idx 0, got {}", trial.params[1]);
    }

    #[test]
    fn test_constant_liar() {
        let config = TpeSamplerConfig {
            n_startup_trials: 2,
            constant_liar: true,
            seed: 42,
            ..Default::default()
        };
        let specs = vec![make_float_spec("x", 0.0, 10.0)];
        let mut study = Study::new(config, specs, Direction::Minimize);

        // Ask 3 trials without telling (all running).
        let (n0, _) = study.ask();
        let (n1, _) = study.ask();
        let (_n2, _) = study.ask();

        // Tell 2 of them.
        study.tell(n0, 5.0);
        study.tell(n1, 3.0);

        // n2 is still running. With constant_liar, it should be included in sampling.
        assert_eq!(study.n_completed(), 2);
        assert_eq!(study.n_trials(), 3);
    }

    #[test]
    fn test_deterministic() {
        let config = TpeSamplerConfig {
            n_startup_trials: 2,
            seed: 123,
            ..Default::default()
        };
        let specs = vec![
            make_float_spec("x", 0.0, 10.0),
            make_categorical_spec("y", &["a", "b", "c"]),
        ];

        let mut study1 = Study::new(config.clone(), specs.clone(), Direction::Minimize);
        let mut study2 = Study::new(config, specs, Direction::Minimize);

        for i in 0..10 {
            let (n1, p1) = study1.ask();
            let (n2, p2) = study2.ask();
            assert_eq!(n1, n2);
            assert_eq!(p1.len(), p2.len());
            // During startup (first 2), values should be identical.
            if i < 2 {
                for (a, b) in p1.iter().zip(p2.iter()) {
                    assert_eq!(format!("{a:?}"), format!("{b:?}"), "trial {i} mismatch");
                }
            }
            study1.tell(n1, i as f64);
            study2.tell(n2, i as f64);
        }
    }
}

/// Helper methods for ParamValue.
impl ParamValue {
    pub fn as_float(&self) -> Option<f64> {
        match &self.value {
            ParamValueEnum::Float(f) => Some(*f),
            ParamValueEnum::Int(n) => Some(*n as f64),
            ParamValueEnum::Categorical(_) => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match &self.value {
            ParamValueEnum::Int(n) => Some(*n),
            ParamValueEnum::Float(f) => Some(*f as i64),
            ParamValueEnum::Categorical(_) => None,
        }
    }

    pub fn as_categorical(&self) -> Option<String> {
        match &self.value {
            ParamValueEnum::Categorical(s) => Some(s.clone()),
            _ => None,
        }
    }
}
