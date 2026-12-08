//! High-level optimizer: JSON search space in, `HashMap<String, Value>` params out.
//!
//! [`Optimizer`] wraps the samplers of this crate (TPE, multivariate TPE,
//! CMA-ES, GP) behind one `ask` / `tell` API with random start-up trials,
//! warm start (TPE) and a fixed trial budget. Configure it with [`OptimizerConfig`].

use crate::cmaes::{CmaEsConfig, CmaEsSampler};
use crate::gp::{GpConfig, GpSampler};
use crate::parzen_estimator::Distribution;
use crate::sampler::{TpeSamplerConfig, Trial, TrialState};
use crate::study::{Direction, ParamSpec, ParamValue, ParamValueEnum, Study};
use crate::tpe_profile_enabled;
use anyhow::{anyhow, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;

/// Warm-start entry: known params + objective value used to seed the sampler.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WarmStartEntry {
    pub params: HashMap<String, serde_json::Value>,
    /// Objective value of these params.
    #[serde(alias = "profit")]
    pub value: f64,
}

/// Which sampler backend to use.
enum SamplerBackend {
    /// TPE (Tree-structured Parzen Estimator).
    Tpe(Study),
    /// CMA-ES (Covariance Matrix Adaptation Evolution Strategy).
    CmaEs(CmaEsState),
    /// GP (Gaussian Process).
    Gp(GpState),
}

/// CMA-ES state: sampler + search space for encoding/decoding.
struct CmaEsState {
    sampler: CmaEsSampler,
    search_space: Vec<Distribution>,
    param_specs: Vec<ParamSpec>,
    categorical_maps: Vec<Option<Vec<String>>>,
    direction: Direction,
    /// RNG for random init phase.
    init_rng: StdRng,
    /// Current trial params (normalized `[0,1]^d`, for tell).
    current_x: Vec<f64>,
    /// Trial number counter.
    trial_counter: usize,
    /// Completed trial count.
    n_completed: u32,
    /// Best params (internal, denormalized).
    best_params: Option<Vec<f64>>,
    /// Best value (internal, minimized).
    best_value: Option<f64>,
}

/// GP state: sampler + search space.
struct GpState {
    sampler: GpSampler,
    search_space: Vec<Distribution>,
    param_specs: Vec<ParamSpec>,
    categorical_maps: Vec<Option<Vec<String>>>,
    direction: Direction,
    /// All trials (normalized `[0,1]^d`, for GP prediction).
    trials: Vec<Trial>,
    /// Pending ask params (normalized), stored for tell.
    pending_params: Vec<Vec<f64>>,
    /// Trial number counter.
    trial_counter: usize,
    /// Completed trial count.
    n_completed: u32,
}

/// Which sampler [`Optimizer`] uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerKind {
    /// Independent TPE (Optuna `TPESampler()`).
    Tpe,
    /// Multivariate TPE (Optuna `TPESampler(multivariate=True)`).
    TpeMultivariate,
    /// CMA-ES. Categorical params are one-hot relaxed; no warm start.
    CmaEs,
    /// Gaussian process with expected improvement. No warm start.
    Gp,
}

impl std::str::FromStr for SamplerKind {
    type Err = anyhow::Error;
    /// Accepts `tpe`, `tpe_mv`, `cmaes`, `gp`.
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "tpe" => Ok(Self::Tpe),
            "tpe_mv" => Ok(Self::TpeMultivariate),
            "cmaes" => Ok(Self::CmaEs),
            "gp" => Ok(Self::Gp),
            other => Err(anyhow!("unknown sampler '{other}' (expected tpe, tpe_mv, cmaes or gp)")),
        }
    }
}

/// Configuration of an [`Optimizer`]. Start from `OptimizerConfig::default()`.
#[derive(Clone, Debug)]
pub struct OptimizerConfig {
    /// Trial budget: `ask` returns `None` after this many trials.
    pub n_trials: u32,
    /// Random trials before the model is used.
    pub n_startup_trials: u32,
    /// Sampler.
    pub sampler: SamplerKind,
    /// Maximise or minimise the objective.
    pub direction: Direction,
    /// RNG seed.
    pub seed: u64,
    /// TPE: candidates scored by expected improvement per ask (Optuna default 24).
    pub n_ei_candidates: usize,
    /// TPE: cap on the number of "bad" trials kept in the model.
    pub n_max_above: usize,
    /// Treat running trials as having the worst value (useful with parallel asks).
    pub constant_liar: bool,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            n_trials: 100,
            n_startup_trials: 10,
            sampler: SamplerKind::Tpe,
            direction: Direction::Maximize,
            seed: 0,
            n_ei_candidates: 24,
            n_max_above: 100,
            constant_liar: true,
        }
    }
}

/// Named parameter values of one trial.
pub type Params = HashMap<String, serde_json::Value>;

/// Ask/tell optimizer over a JSON search space.
pub struct Optimizer {
    backend: SamplerBackend,
    /// Total number of trials to run.
    trials: u32,
    /// Current trial counter (for done detection).
    current: u32,
}

impl Optimizer {
    /// Count `n` trials as already completed (e.g. after replaying a log via
    /// [`Optimizer::warm_start`]) so `ask` stops at the configured budget.
    pub fn mark_completed(&mut self, n: u32) {
        self.current = self.current.saturating_add(n);
    }

    /// Create an optimizer.
    ///
    /// `space` maps parameter names to definitions:
    /// `{"type": "float", "min": 0.0, "max": 1.0, "log": false, "step": 0.1}`,
    /// `{"type": "int", "min": 1, "max": 9, "step": 2}`,
    /// `{"type": "categorical", "values": ["a", "b"]}` (`log`/`step` optional).
    pub fn new(space: &serde_json::Value, config: OptimizerConfig) -> Result<Self> {
        let OptimizerConfig {
            n_trials: trials,
            n_startup_trials: random_init,
            sampler,
            direction,
            seed,
            n_ei_candidates,
            n_max_above,
            constant_liar,
        } = config;
        // Parse search space JSON → ParamSpec list.
        let specs = parse_search_space(space)?;

        let backend = match sampler {
            SamplerKind::CmaEs => {
                let dim = specs.len();
                let config = CmaEsConfig {
                    n_startup_trials: random_init as usize,
                    seed,
                    constant_liar,
                    ..Default::default()
                };
                let mut cmaes = CmaEsSampler::new(config, dim);
                cmaes.set_seed(seed);

                let categorical_maps: Vec<Option<Vec<String>>> = specs.iter().map(|p| p.choices.clone()).collect();
                let search_space: Vec<Distribution> = specs.iter().map(|p| p.distribution.clone()).collect();

                SamplerBackend::CmaEs(CmaEsState {
                    sampler: cmaes,
                    search_space,
                    param_specs: specs,
                    categorical_maps,
                    direction,
                    init_rng: StdRng::seed_from_u64(seed.wrapping_add(1)),
                    current_x: Vec::new(),
                    trial_counter: 0,
                    n_completed: 0,
                    best_params: None,
                    best_value: None,
                })
            }
            SamplerKind::Gp => {
                let dim = specs.len();
                let config = GpConfig {
                    n_startup_trials: random_init as usize,
                    seed,
                    constant_liar,
                    ..Default::default()
                };
                let mut gp = GpSampler::new(config, dim);
                gp.set_seed(seed);

                let categorical_maps: Vec<Option<Vec<String>>> = specs.iter().map(|p| p.choices.clone()).collect();
                let search_space: Vec<Distribution> = specs.iter().map(|p| p.distribution.clone()).collect();

                SamplerBackend::Gp(GpState {
                    sampler: gp,
                    search_space,
                    param_specs: specs,
                    categorical_maps,
                    direction,
                    trials: Vec::new(),
                    pending_params: Vec::new(),
                    trial_counter: 0,
                    n_completed: 0,
                })
            }
            SamplerKind::Tpe | SamplerKind::TpeMultivariate => {
                let config = TpeSamplerConfig {
                    n_startup_trials: random_init as usize,
                    n_ei_candidates,
                    n_max_above,
                    multivariate: sampler == SamplerKind::TpeMultivariate,
                    constant_liar,
                    seed,
                    ..Default::default()
                };
                SamplerBackend::Tpe(Study::new(config, specs, direction))
            }
        };

        Ok(Self {
            backend,
            trials,
            current: 0,
        })
    }

    /// Ask for the next trial's parameters.
    /// Returns Ok(Some(params, trial_num)) or Ok(None) when all trials done.
    pub fn ask(&mut self) -> Result<Option<(Params, u32)>> {
        if self.current >= self.trials {
            return Ok(None);
        }

        let (trial_num, param_map) = match &mut self.backend {
            SamplerBackend::Tpe(study) => {
                let t_ask = std::time::Instant::now();
                let (n, params) = study.ask();
                let ask_us = t_ask.elapsed().as_micros();

                let t_json = std::time::Instant::now();
                let map: HashMap<String, serde_json::Value> = params
                    .iter()
                    .map(|pv| (pv.name.clone(), param_value_to_json(pv)))
                    .collect();
                let json_us = t_json.elapsed().as_micros();

                if tpe_profile_enabled() {
                    eprintln!(
                        "[tpe-profile] optimizer.ask study={}μs json={}μs trial={}",
                        ask_us, json_us, n
                    );
                }

                (n as u32, map)
            }
            SamplerBackend::CmaEs(state) => {
                // Random init or CMA-ES sampling.
                let normalized = if state.sampler.is_ready() {
                    state.sampler.ask()
                } else {
                    // Random sample in [0,1]^d.
                    (0..state.search_space.len()).map(|_| state.init_rng.gen()).collect()
                };
                state.current_x = normalized.clone();
                let internal = denormalize(&normalized, &state.search_space);
                let external = internal_to_external(&internal, &state.param_specs, &state.categorical_maps);
                let map: HashMap<String, serde_json::Value> = external
                    .iter()
                    .map(|pv| (pv.name.clone(), param_value_to_json(pv)))
                    .collect();
                let n = state.trial_counter as u32;
                state.trial_counter += 1;
                (n, map)
            }
            SamplerBackend::Gp(state) => {
                let normalized = state.sampler.ask(&state.trials);
                state.pending_params.push(normalized.clone());
                let internal = denormalize(&normalized, &state.search_space);
                let external = internal_to_external(&internal, &state.param_specs, &state.categorical_maps);
                let map: HashMap<String, serde_json::Value> = external
                    .iter()
                    .map(|pv| (pv.name.clone(), param_value_to_json(pv)))
                    .collect();
                let n = state.trial_counter as u32;
                state.trial_counter += 1;
                (n, map)
            }
        };

        self.current += 1;
        Ok(Some((param_map, trial_num)))
    }

    /// Tell the result of a trial.
    pub fn tell(&mut self, trial: u32, objective_value: f64) -> Result<()> {
        match &mut self.backend {
            SamplerBackend::Tpe(study) => {
                study.tell(trial as usize, objective_value);
            }
            SamplerBackend::CmaEs(state) => {
                // Internal: minimize. Maximize → negate.
                let mut internal = match state.direction {
                    Direction::Minimize => objective_value,
                    Direction::Maximize => -objective_value,
                };
                // CMA-ES has no fail path — a NaN/±inf would corrupt the mean
                // and covariance updates. Clamp to a very-bad finite sentinel.
                if !internal.is_finite() {
                    internal = 1e18;
                }
                let x = state.current_x.clone();
                state.sampler.tell(&x, internal);

                // Track best.
                let is_better = state.best_value.map_or(true, |bv| internal < bv);
                if is_better {
                    state.best_value = Some(internal);
                    state.best_params = Some(denormalize(&x, &state.search_space));
                }
                state.n_completed += 1;
            }
            SamplerBackend::Gp(state) => {
                let mut internal = match state.direction {
                    Direction::Minimize => objective_value,
                    Direction::Maximize => -objective_value,
                };
                // Same as CmaEs: GP has no fail path — clamp non-finite to a
                // very-bad sentinel so the surrogate doesn't see NaN targets.
                if !internal.is_finite() {
                    internal = 1e18;
                }
                // Get the normalized params from pending (ask stores them in order).
                let trial_idx = trial as usize;
                let normalized = if trial_idx < state.pending_params.len() {
                    state.pending_params[trial_idx].clone()
                } else {
                    vec![0.0; state.search_space.len()]
                };
                // Record trial for GP prediction.
                while state.trials.len() <= trial_idx {
                    state.trials.push(Trial {
                        number: state.trials.len(),
                        state: TrialState::Running,
                        value: None,
                        params: vec![0.0; state.search_space.len()],
                    });
                }
                state.trials[trial_idx].state = TrialState::Complete;
                state.trials[trial_idx].value = Some(internal);
                state.trials[trial_idx].params = normalized;
                state.sampler.tell(trial as usize, internal);
                state.n_completed += 1;
            }
        }
        Ok(())
    }

    /// Get the best result (call after all trials done).
    pub fn best_params(&self) -> Option<(Params, f64)> {
        match &self.backend {
            SamplerBackend::Tpe(study) => {
                let best = study.best_params()?;
                let objective_value = study.best_value()?;
                let map: HashMap<String, serde_json::Value> = best
                    .iter()
                    .map(|pv| (pv.name.clone(), param_value_to_json(pv)))
                    .collect();
                Some((map, objective_value))
            }
            SamplerBackend::CmaEs(state) => {
                let best_internal = state.best_params.as_ref()?;
                let profit_internal = state.best_value?;
                let external = internal_to_external(best_internal, &state.param_specs, &state.categorical_maps);
                let map: HashMap<String, serde_json::Value> = external
                    .iter()
                    .map(|pv| (pv.name.clone(), param_value_to_json(pv)))
                    .collect();
                let objective_value = match state.direction {
                    Direction::Minimize => profit_internal,
                    Direction::Maximize => -profit_internal,
                };
                Some((map, objective_value))
            }
            SamplerBackend::Gp(state) => {
                // Find best trial (normalized params stored in trial).
                let best = state.trials
                    .iter()
                    .filter(|t| t.state == TrialState::Complete && t.value.is_some())
                    .min_by(|a, b| a.value.partial_cmp(&b.value).unwrap_or(std::cmp::Ordering::Equal))?;
                let profit_internal = best.value?;
                let normalized = best.params.clone();
                let internal = denormalize(&normalized, &state.search_space);
                let external = internal_to_external(&internal, &state.param_specs, &state.categorical_maps);
                let map: HashMap<String, serde_json::Value> = external
                    .iter()
                    .map(|pv| (pv.name.clone(), param_value_to_json(pv)))
                    .collect();
                let objective_value = match state.direction {
                    Direction::Minimize => profit_internal,
                    Direction::Maximize => -profit_internal,
                };
                Some((map, objective_value))
            }
        }
    }

    /// Seed the model with already evaluated trials (TPE only).
    /// Values are in the objective's own sign (see [`OptimizerConfig::direction`]).
    pub fn warm_start(&mut self, entries: &[WarmStartEntry]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let SamplerBackend::Tpe(study) = &mut self.backend else {
            return Err(anyhow!("warm start is supported only by the TPE samplers"));
        };
        let history: Vec<(Vec<ParamValue>, f64)> = entries
            .iter()
            .map(|entry| {
                let params = entry
                    .params
                    .iter()
                    .map(|(k, v)| ParamValue { name: k.clone(), value: json_to_param_value(v) })
                    .collect();
                (params, entry.value)
            })
            .collect();
        study.warm_start(&history);
        Ok(())
    }

    /// Number of completed trials.
    pub fn n_completed(&self) -> usize {
        match &self.backend {
            SamplerBackend::Tpe(study) => study.n_completed(),
            SamplerBackend::CmaEs(state) => state.n_completed as usize,
            SamplerBackend::Gp(state) => state.n_completed as usize,
        }
    }
}

/// Denormalize `[0,1]^d` back to internal representation.
pub fn denormalize(normalized: &[f64], space: &[Distribution]) -> Vec<f64> {
    normalized
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let n = n.clamp(0.0, 1.0);
            match &space[i] {
                Distribution::Float { low, high, .. } => low + n * (high - low),
                Distribution::Int { low, high, step, .. } => {
                    let v = low + n * (high - low);
                    // Quantize to step.
                    low + ((v - low) / step).round() * step
                }
                Distribution::Categorical { n_choices } => {
                    (n * (*n_choices as f64 - 1.0)).round() as f64
                }
            }
        })
        .collect()
}

/// Convert internal params to external ParamValue list.
pub fn internal_to_external(
    internal: &[f64],
    specs: &[ParamSpec],
    categorical_maps: &[Option<Vec<String>>],
) -> Vec<ParamValue> {
    internal
        .iter()
        .enumerate()
        .map(|(i, &val)| {
            let name = &specs[i].name;
            if let Some(Some(choices)) = categorical_maps.get(i) {
                let idx = val as usize;
                let choice = choices.get(idx).cloned().unwrap_or_default();
                ParamValue {
                    name: name.clone(),
                    value: ParamValueEnum::Categorical(choice),
                }
            } else {
                match &specs[i].distribution {
                    Distribution::Int { low, step, .. } => {
                        // If low or step are non-integer, this is a quantized float
                        // (e.g. 0.10-0.40 step 0.05) — return Float.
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
                    },
                    _ => ParamValue {
                        name: name.clone(),
                        value: ParamValueEnum::Float(val),
                    },
                }
            }
        })
        .collect()
}

/// Parse a JSON search space into a `ParamSpec` list (see [`Optimizer::new`]).
///
/// Format: { "paramName": {"type": "float"|"int"|"categorical", "min": ..., "max": ..., "values": [...]} }
pub fn parse_search_space(space: &serde_json::Value) -> Result<Vec<ParamSpec>> {
    let obj = space
        .as_object()
        .ok_or_else(|| anyhow!("search_space must be an object"))?;

    let mut specs = Vec::new();
    for (name, def) in obj {
        let ptype = def
            .get("type")
            .and_then(|t| t.as_str())
            .ok_or_else(|| anyhow!("param '{name}' missing 'type'"))?;

        let spec = match ptype {
            "float" => {
                let min = def
                    .get("min")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| anyhow!("param '{name}' missing 'min'"))?;
                let max = def
                    .get("max")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| anyhow!("param '{name}' missing 'max'"))?;
                let step = def.get("step").and_then(|v| v.as_f64());
                let log = def.get("log").and_then(|v| v.as_bool()).unwrap_or(false);

                let dist = if let Some(step) = step {
                    if step > 0.0 {
                        Distribution::Int {
                            low: min,
                            high: max,
                            step,
                            log,
                        }
                    } else {
                        Distribution::Float { low: min, high: max, log }
                    }
                } else {
                    Distribution::Float { low: min, high: max, log }
                };
                ParamSpec {
                    name: name.clone(),
                    distribution: dist,
                    choices: None,
                }
            }
            "int" => {
                let min = def
                    .get("min")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| anyhow!("param '{name}' missing 'min'"))?;
                let max = def
                    .get("max")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| anyhow!("param '{name}' missing 'max'"))?;
                let step = def
                    .get("step")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0);
                let log = def.get("log").and_then(|v| v.as_bool()).unwrap_or(false);

                ParamSpec {
                    name: name.clone(),
                    distribution: Distribution::Int {
                        low: min,
                        high: max,
                        step,
                        log,
                    },
                    choices: None,
                }
            }
            "categorical" => {
                let values: Vec<String> = def
                    .get("values")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| anyhow!("param '{name}' missing 'values'"))?
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(|s| s.to_string())
                            .or_else(|| v.as_f64().map(|f| f.to_string()))
                            .unwrap_or_else(|| v.to_string())
                    })
                    .collect();

                ParamSpec {
                    name: name.clone(),
                    distribution: Distribution::Categorical {
                        n_choices: values.len(),
                    },
                    choices: Some(values),
                }
            }
            other => return Err(anyhow!("unknown param type '{other}' for '{name}'")),
        };

        specs.push(spec);
    }

    Ok(specs)
}

/// Convert ParamValue to serde_json::Value.
pub fn param_value_to_json(pv: &ParamValue) -> serde_json::Value {
    match &pv.value {
        ParamValueEnum::Float(f) => serde_json::json!(f),
        ParamValueEnum::Int(n) => serde_json::json!(n),
        ParamValueEnum::Categorical(s) => serde_json::json!(s),
    }
}

/// Convert serde_json::Value to ParamValueEnum.
fn json_to_param_value(v: &serde_json::Value) -> ParamValueEnum {
    match v {
        serde_json::Value::String(s) => ParamValueEnum::Categorical(s.clone()),
        serde_json::Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if f.fract() == 0.0 && f.abs() < 1e15 {
                    ParamValueEnum::Int(f as i64)
                } else {
                    ParamValueEnum::Float(f)
                }
            } else {
                ParamValueEnum::Float(0.0)
            }
        }
        _ => ParamValueEnum::Float(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_search_space() {
        let space = serde_json::json!({
            "learning_rate": {"type": "float", "min": 1.0, "max": 20.0},
            "activation": {"type": "categorical", "values": ["start", "mid", "end"]},
            "lookback": {"type": "int", "min": 5, "max": 50, "step": 5},
        });

        let specs = parse_search_space(&space).unwrap();
        assert_eq!(specs.len(), 3);

        // Find specs by name (order not guaranteed with serde_json::Map).
        let by_name: HashMap<String, &ParamSpec> = specs
            .iter()
            .map(|s| (s.name.clone(), s))
            .collect();

        // Check learning_rate (float)
        let lev = by_name.get("learning_rate").unwrap();
        assert!(matches!(
            &lev.distribution,
            Distribution::Float { low, high, log: false } if *low == 1.0 && *high == 20.0
        ));

        // Check activation (categorical)
        let cyc = by_name.get("activation").unwrap();
        assert!(matches!(
            &cyc.distribution,
            Distribution::Categorical { n_choices: 3 }
        ));
        assert_eq!(cyc.choices.as_ref().unwrap().len(), 3);

        // Check lookback (int with step)
        let lb = by_name.get("lookback").unwrap();
        assert!(matches!(
            &lb.distribution,
            Distribution::Int { low, high, step, log: false }
            if *low == 5.0 && *high == 50.0 && *step == 5.0
        ));
    }

    #[test]
    fn test_rust_tpe_basic_loop() {
        let space = serde_json::json!({
            "x": {"type": "float", "min": 0.0, "max": 10.0},
        });

        let mut opt = { let mut o = Optimizer::new(&space, OptimizerConfig { n_trials: 20, n_startup_trials: 5, sampler: "tpe".parse().unwrap(), seed: 42, ..Default::default() }).unwrap(); o.warm_start(&Vec::<WarmStartEntry>::new()).unwrap(); o };

        let mut best = f64::NEG_INFINITY;
        for _ in 0..20 {
            let (params, trial) = opt.ask().unwrap().unwrap();
            let x = params.get("x").unwrap().as_f64().unwrap();
            // Objective: minimize (x - 7)^2 → maximize -(x-7)^2
            let objective_value = -((x - 7.0).powi(2));
            opt.tell(trial, objective_value).unwrap();
            if objective_value > best {
                best = objective_value;
            }
        }

        // Should find x close to 7 (objective_value close to 0).
        let (best_params, best_value) = opt.best_params().unwrap();
        let best_x = best_params.get("x").unwrap().as_f64().unwrap();
        assert!(
            (best_x - 7.0).abs() < 2.0,
            "TPE should find x near 7, got {best_x}"
        );
        assert!(
            best_value > -4.0,
            "best objective_value should be > -4 (x within 2 of 7), got {best_value}"
        );
    }

    #[test]
    fn test_rust_tpe_categorical() {
        let space = serde_json::json!({
            "strategy": {"type": "categorical", "values": ["a", "b", "c"]},
            "x": {"type": "float", "min": 0.0, "max": 10.0},
        });

        let mut opt = { let mut o = Optimizer::new(&space, OptimizerConfig { n_trials: 15, n_startup_trials: 3, sampler: "tpe".parse().unwrap(), seed: 42, ..Default::default() }).unwrap(); o.warm_start(&Vec::<WarmStartEntry>::new()).unwrap(); o };

        for _ in 0..15 {
            let (params, trial) = opt.ask().unwrap().unwrap();
            assert!(params.contains_key("strategy"));
            assert!(params.contains_key("x"));
            let objective_value = 1.0; // dummy
            opt.tell(trial, objective_value).unwrap();
        }

        assert_eq!(opt.n_completed(), 15);
    }

    #[test]
    fn test_warm_start_integration() {
        let space = serde_json::json!({
            "x": {"type": "float", "min": 0.0, "max": 10.0},
        });

        let warm = vec![WarmStartEntry {
            params: HashMap::from([("x".to_string(), serde_json::json!(7.0))]),
            value: 0.0, // -(7-7)^2 = 0, the optimum
        }];

        let mut opt = { let mut o = Optimizer::new(&space, OptimizerConfig { n_trials: 10, n_startup_trials: 3, sampler: "tpe".parse().unwrap(), seed: 42, ..Default::default() }).unwrap(); o.warm_start(&warm).unwrap(); o };

        // With warm start at the optimum, TPE should converge faster.
        for _ in 0..10 {
            let (params, trial) = opt.ask().unwrap().unwrap();
            let x = params.get("x").unwrap().as_f64().unwrap();
            let objective_value = -((x - 7.0).powi(2));
            opt.tell(trial, objective_value).unwrap();
        }

        let (best_params, _) = opt.best_params().unwrap();
        let best_x = best_params.get("x").unwrap().as_f64().unwrap();
        assert!(
            (best_x - 7.0).abs() < 1.5,
            "with warm start at optimum, should find x near 7, got {best_x}"
        );
    }

    #[test]
    fn every_sampler_minimises() {
        let space = serde_json::json!({
            "x": {"type": "float", "min": -5.0, "max": 5.0},
            "k": {"type": "categorical", "values": ["a", "b"]},
        });
        for kind in [SamplerKind::Tpe, SamplerKind::TpeMultivariate, SamplerKind::CmaEs, SamplerKind::Gp] {
            let config = OptimizerConfig {
                n_trials: 60,
                n_startup_trials: 10,
                sampler: kind,
                direction: Direction::Minimize,
                seed: 7,
                ..Default::default()
            };
            let mut opt = Optimizer::new(&space, config).unwrap();
            let mut seen_best = f64::INFINITY;
            while let Some((p, t)) = opt.ask().unwrap() {
                let x = p["x"].as_f64().unwrap();
                let loss = (x - 1.0).powi(2) + if p["k"] == "b" { 0.0 } else { 0.5 };
                seen_best = seen_best.min(loss);
                opt.tell(t, loss).unwrap();
            }
            let (_, best) = opt.best_params().unwrap();
            assert_eq!(best, seen_best, "{kind:?}: reported best must be the minimum told");
            assert!(best < 0.5, "{kind:?}: best loss {best}");
        }
    }

    #[test]
    fn warm_start_rejected_for_non_tpe() {
        let space = serde_json::json!({"x": {"type": "float", "min": 0.0, "max": 1.0}});
        let warm = vec![WarmStartEntry { params: HashMap::from([("x".to_string(), serde_json::json!(0.5))]), value: 1.0 }];
        let mut opt = Optimizer::new(&space, OptimizerConfig { sampler: SamplerKind::Gp, ..Default::default() }).unwrap();
        assert!(opt.warm_start(&warm).is_err());
        assert!("nope".parse::<SamplerKind>().is_err());
    }
}
