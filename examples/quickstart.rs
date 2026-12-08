//! Minimise a 2-D function with TPE through the high-level optimizer.
use optuna_rs::adapter::RustTpeOptimizer;

fn main() -> anyhow::Result<()> {
    let space = serde_json::json!({
        "x": {"type": "float", "min": -10.0, "max": 10.0},
        "n": {"type": "int", "min": 1, "max": 20},
        "kind": {"type": "categorical", "values": ["a", "b", "c"]},
    });
    // 200 trials, the first 20 random, TPE sampler, no warm start, seed 42.
    let mut opt = RustTpeOptimizer::new(&space, 200, 20, "tpe", &[], 42)?;
    while let Some((params, trial)) = opt.ask()? {
        let x = params["x"].as_f64().unwrap();
        let n = params["n"].as_f64().unwrap();
        let bonus = if params["kind"] == "b" { 1.0 } else { 0.0 };
        // The optimizer maximises: return the negative loss.
        let value = -((x - 3.0).powi(2) + (n - 7.0).powi(2)) + bonus;
        opt.tell(trial, value)?;
    }
    let (best, value) = opt.best_params().expect("at least one trial");
    println!("best value {value:.4} at {best:?}");
    Ok(())
}
