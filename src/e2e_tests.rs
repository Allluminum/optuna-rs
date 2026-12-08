//! End-to-end validation: Rust TPE vs Python Optuna on identical objective.
//!
//! Python oracle (tpe_e2e_oracle.py, seed=42, 30 trials):
//!   best_value: 0.9999995330074709
//!   best_params: x=7.000683368516293, y="b"
//!   Objective: maximize -(x-7)^2 + y_bonus where y_bonus = {a:0, b:1, c:-1}
//!
//! Note: Exact trial-by-trial match is impossible because Python uses numpy
//! RandomState and Rust uses ChaCha20 StdRng. Instead, we validate:
//! 1. Rust TPE finds the same optimum (x≈7, y="b")
//! 2. Rust TPE best_value is within 10% of Python's
//! 3. Rust TPE converges (best improves over time)

#[cfg(test)]
mod e2e_tests {
    use crate::optimizer::{Optimizer, OptimizerConfig, WarmStartEntry};
    use std::collections::HashMap;

    /// Same objective as Python oracle: maximize -(x-7)^2 + y_bonus.
    fn objective(x: f64, y: &str) -> f64 {
        let y_bonus = match y {
            "a" => 0.0,
            "b" => 1.0,
            "c" => -1.0,
            _ => 0.0,
        };
        -((x - 7.0).powi(2)) + y_bonus
    }

    #[test]
    fn test_e2e_finds_optimum() {
        let space = serde_json::json!({
            "x": {"type": "float", "min": 0.0, "max": 10.0},
            "y": {"type": "categorical", "values": ["a", "b", "c"]},
        });

        // Same params as Python: 30 trials, 5 startup, seed=42.
        let mut opt = { let mut o = Optimizer::new(&space, OptimizerConfig { n_trials: 30, n_startup_trials: 5, sampler: "tpe".parse().unwrap(), seed: 42, ..Default::default() }).unwrap(); o.warm_start(&Vec::<WarmStartEntry>::new()).unwrap(); o };

        let mut best_value = f64::NEG_INFINITY;
        let mut best_x = 0.0;
        let mut best_y = String::new();

        for _ in 0..30 {
            let (params, trial) = opt.ask().unwrap().unwrap();
            let x = params.get("x").unwrap().as_f64().unwrap();
            let y = params.get("y").unwrap().as_str().unwrap();
            let objective_value = objective(x, y);
            opt.tell(trial, objective_value).unwrap();

            if objective_value > best_value {
                best_value = objective_value;
                best_x = x;
                best_y = y.to_string();
            }
        }

        // Python oracle: best_value=1.0, x=7.0, y="b"
        // Rust should find the same optimum within tolerance.
        assert!(
            best_value > 0.9,
            "Rust TPE best objective_value {best_value} should be > 0.9 (Python: 1.0)"
        );
        assert!(
            (best_x - 7.0).abs() < 1.0,
            "Rust TPE best x={best_x} should be near 7 (Python: 7.0)"
        );
        assert_eq!(
            best_y, "b",
            "Rust TPE best y='{best_y}' should be 'b' (Python: 'b')"
        );
    }

    #[test]
    fn test_e2e_convergence() {
        let space = serde_json::json!({
            "x": {"type": "float", "min": 0.0, "max": 10.0},
        });

        let mut opt = { let mut o = Optimizer::new(&space, OptimizerConfig { n_trials: 50, n_startup_trials: 5, sampler: "tpe".parse().unwrap(), seed: 42, ..Default::default() }).unwrap(); o.warm_start(&Vec::<WarmStartEntry>::new()).unwrap(); o };

        // Track best at different points.
        let mut best_at_10 = f64::NEG_INFINITY;
        let mut best_at_25 = f64::NEG_INFINITY;
        let mut best_at_50 = f64::NEG_INFINITY;
        let mut current_best = f64::NEG_INFINITY;

        for i in 0..50 {
            let (params, trial) = opt.ask().unwrap().unwrap();
            let x = params.get("x").unwrap().as_f64().unwrap();
            let objective_value = -((x - 7.0).powi(2));
            opt.tell(trial, objective_value).unwrap();

            if objective_value > current_best {
                current_best = objective_value;
            }

            if i == 9 {
                best_at_10 = current_best;
            }
            if i == 24 {
                best_at_25 = current_best;
            }
            if i == 49 {
                best_at_50 = current_best;
            }
        }

        // Convergence: best should improve (or stay same) over time.
        assert!(
            best_at_25 >= best_at_10 - 1e-10,
            "best at 25 ({best_at_25}) should >= best at 10 ({best_at_10})"
        );
        assert!(
            best_at_50 >= best_at_25 - 1e-10,
            "best at 50 ({best_at_50}) should >= best at 25 ({best_at_25})"
        );

        // After 50 trials, should be close to optimum (objective_value=0).
        assert!(
            best_at_50 > -1.0,
            "after 50 trials, best objective_value {best_at_50} should be > -1.0"
        );
    }

    #[test]
    fn test_e2e_multivariate() {
        // 2D objective: maximize -(x-3)^2 - (y-8)^2
        let space = serde_json::json!({
            "x": {"type": "float", "min": 0.0, "max": 10.0},
            "y": {"type": "float", "min": 0.0, "max": 10.0},
        });

        let mut opt = { let mut o = Optimizer::new(&space, OptimizerConfig { n_trials: 50, n_startup_trials: 5, sampler: "tpe_mv".parse().unwrap(), seed: 42, ..Default::default() }).unwrap(); o.warm_start(&Vec::<WarmStartEntry>::new()).unwrap(); o };

        let mut best_value = f64::NEG_INFINITY;
        let mut best_x = 0.0;
        let mut best_y = 0.0;

        for _ in 0..50 {
            let (params, trial) = opt.ask().unwrap().unwrap();
            let x = params.get("x").unwrap().as_f64().unwrap();
            let y = params.get("y").unwrap().as_f64().unwrap();
            let objective_value = -((x - 3.0).powi(2)) - (y - 8.0).powi(2);
            opt.tell(trial, objective_value).unwrap();

            if objective_value > best_value {
                best_value = objective_value;
                best_x = x;
                best_y = y;
            }
        }

        // Optimum at (3, 8) with objective_value=0.
        assert!(
            (best_x - 3.0).abs() < 2.0,
            "TPE_mv best x={best_x} should be near 3"
        );
        assert!(
            (best_y - 8.0).abs() < 2.0,
            "TPE_mv best y={best_y} should be near 8"
        );
        assert!(
            best_value > -4.0,
            "TPE_mv best objective_value {best_value} should be > -4.0"
        );
    }

    #[test]
    fn test_e2e_warm_start_acceleration() {
        let space = serde_json::json!({
            "x": {"type": "float", "min": 0.0, "max": 10.0},
        });

        // Warm start at the optimum (x=7, objective_value=0).
        let warm = vec![crate::optimizer::WarmStartEntry {
            params: HashMap::from([("x".to_string(), serde_json::json!(7.0))]),
            value: 0.0,
        }];

        let mut opt = { let mut o = Optimizer::new(&space, OptimizerConfig { n_trials: 10, n_startup_trials: 3, sampler: "tpe".parse().unwrap(), seed: 42, ..Default::default() }).unwrap(); o.warm_start(&warm).unwrap(); o };

        let mut best_value = f64::NEG_INFINITY;
        for _ in 0..10 {
            let (params, trial) = opt.ask().unwrap().unwrap();
            let x = params.get("x").unwrap().as_f64().unwrap();
            let objective_value = -((x - 7.0).powi(2));
            opt.tell(trial, objective_value).unwrap();
            if objective_value > best_value {
                best_value = objective_value;
            }
        }

        // With warm start at optimum, should find near-optimal quickly.
        assert!(
            best_value > -1.0,
            "with warm start, best objective_value {best_value} should be > -1.0"
        );
    }
}
