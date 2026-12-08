//! Minimise a 3-parameter function with TPE.
use optuna_rs::{Direction, Optimizer, OptimizerConfig, SamplerKind};

fn main() -> anyhow::Result<()> {
    let space = serde_json::json!({
        "x": {"type": "float", "min": -10.0, "max": 10.0},
        "n": {"type": "int", "min": 1, "max": 20},
        "kind": {"type": "categorical", "values": ["a", "b", "c"]},
    });
    let config = OptimizerConfig {
        n_trials: 200,
        n_startup_trials: 20,
        sampler: SamplerKind::Tpe,
        direction: Direction::Minimize,
        seed: 42,
        ..Default::default()
    };
    let mut opt = Optimizer::new(&space, config)?;
    while let Some((params, trial)) = opt.ask()? {
        let x = params["x"].as_f64().unwrap();
        let n = params["n"].as_f64().unwrap();
        let penalty = if params["kind"] == "b" { 0.0 } else { 1.0 };
        let loss = (x - 3.0).powi(2) + (n - 7.0).powi(2) + penalty;
        opt.tell(trial, loss)?;
    }
    let (best, loss) = opt.best_params().expect("at least one trial");
    println!("best loss {loss:.4} at {best:?}");
    Ok(())
}
