# Changelog

## 0.1.0 — 2026-12-08

First release.

- TPE sampler (independent and multivariate) ported from Optuna: Parzen estimator with
  prior, magic clip and endpoints, truncated-normal math, expected-improvement acquisition,
  constant liar, warm start. Internals checked against Python Optuna 4.9.0 values.
- CMA-ES, Gaussian-process (Matérn 5/2, EI), NSGA-II and MOTPE samplers.
- `Optimizer` + `OptimizerConfig`: JSON search space (float / int / categorical,
  optional `log` and `step`), ask/tell, minimise or maximise, fixed trial budget.
- `study::Study` and `multi_objective::MultiObjectiveStudy` lower-level APIs.
- `profile` feature: per-call sampler timings on stderr.
