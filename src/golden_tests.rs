//! Golden test: compare Rust ParzenEstimator output against Python Optuna oracle.
//!
//! Python oracle output (from tpe_oracle.py):
//!   weights: [0.2, 0.2, 0.2, 0.2, 0.2]
//!   mu:      [1.0, 2.0, 3.0, 4.0, 5.0]
//!   sigma:   [1.66666667, 1.66666667, 1.66666667, 1.66666667, 10.0]
//!   samples (seed=42, n=10):
//!     [0.14834358, 9.67531567, 5.61470837, 1.82624269, 0.60449993,
//!      0.60942408, 0.97934472, 5.23764708, 3.73372435, 3.111552]
//!   log_pdf:
//!     [-2.11669115, -3.97158351, -2.63006451, -1.65376064, -1.93179018,
//!      -1.93003381, -1.81289695, -2.42543685, -1.81965301, -1.68863221]

#[cfg(test)]
mod golden_tests {
    use super::super::distributions::BatchedDistribution;
    use super::super::parzen_estimator::{
        default_weights, Distribution, ParzenEstimator, ParzenEstimatorParameters,
    };
    

    fn default_params() -> ParzenEstimatorParameters {
        ParzenEstimatorParameters {
            prior_weight: 1.0,
            consider_magic_clip: true,
            consider_endpoints: false,
            multivariate: false,
            weights: default_weights,
        }
    }

    #[test]
    fn test_golden_weights() {
        let params = default_params();
        let observations = vec![vec![1.0, 2.0, 3.0, 4.0]];
        let search_space = vec![Distribution::Float { low: 0.0, high: 10.0, log: false }];
        let param_names = vec!["x".to_string()];

        let pe = ParzenEstimator::new(&observations, &search_space, &param_names, &params, None);

        // Python: [0.2, 0.2, 0.2, 0.2, 0.2]
        let expected = [0.2, 0.2, 0.2, 0.2, 0.2];
        assert_eq!(pe.mixture.weights.len(), 5);
        for (i, (&actual, &exp)) in pe.mixture.weights.iter().zip(expected.iter()).enumerate() {
            assert!((actual - exp).abs() < 1e-10, "weight[{i}] = {actual}, expected {exp}");
        }
    }

    #[test]
    fn test_golden_mus_sigmas() {
        let params = default_params();
        let observations = vec![vec![1.0, 2.0, 3.0, 4.0]];
        let search_space = vec![Distribution::Float { low: 0.0, high: 10.0, log: false }];
        let param_names = vec!["x".to_string()];

        let pe = ParzenEstimator::new(&observations, &search_space, &param_names, &params, None);

        // Python: mu = [1.0, 2.0, 3.0, 4.0, 5.0]
        //         sigma = [1.66666667, 1.66666667, 1.66666667, 1.66666667, 10.0]
        match &pe.mixture.distributions[0] {
            BatchedDistribution::TruncNorm { mus, sigmas, low, high } => {
                let expected_mus = [1.0, 2.0, 3.0, 4.0, 5.0];
                let expected_sigmas = [1.6666666666666667; 4];
                let expected_prior_sigma = 10.0;

                assert_eq!(mus.len(), 5);
                assert_eq!(sigmas.len(), 5);
                for (i, (&mu, &exp)) in mus.iter().zip(expected_mus.iter()).enumerate() {
                    assert!((mu - exp).abs() < 1e-10, "mu[{i}] = {mu}, expected {exp}");
                }
                for (i, (&s, &exp)) in sigmas.iter().zip(expected_sigmas.iter()).enumerate() {
                    assert!((s - exp).abs() < 1e-8, "sigma[{i}] = {s}, expected {exp}");
                }
                assert!((sigmas[4] - expected_prior_sigma).abs() < 1e-10,
                    "prior sigma = {}, expected {}", sigmas[4], expected_prior_sigma);
                assert!((*low - 0.0).abs() < 1e-10);
                assert!((*high - 10.0).abs() < 1e-10);
            }
            d => panic!("expected TruncNorm, got {:?}", d),
        }
    }

    #[test]
    fn test_golden_log_pdf() {
        let params = default_params();
        let observations = vec![vec![1.0, 2.0, 3.0, 4.0]];
        let search_space = vec![Distribution::Float { low: 0.0, high: 10.0, log: false }];
        let param_names = vec!["x".to_string()];

        let pe = ParzenEstimator::new(&observations, &search_space, &param_names, &params, None);

        // Use the same samples as Python oracle.
        let samples: Vec<Vec<f64>> = vec![
            vec![0.14834358], vec![9.67531567], vec![5.61470837], vec![1.82624269],
            vec![0.60449993], vec![0.60942408], vec![0.97934472], vec![5.23764708],
            vec![3.73372435], vec![3.111552],
        ];

        let lp = pe.log_pdf(&samples);

        // Python: [-2.11669115, -3.97158351, -2.63006451, -1.65376064, -1.93179018,
        //          -1.93003381, -1.81289695, -2.42543685, -1.81965301, -1.68863221]
        let expected = [
            -2.11669115, -3.97158351, -2.63006451, -1.65376064, -1.93179018,
            -1.93003381, -1.81289695, -2.42543685, -1.81965301, -1.68863221,
        ];

        for (i, (&actual, &exp)) in lp.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - exp).abs() < 1e-6,
                "log_pdf[{i}] = {actual}, expected {exp}"
            );
        }
    }
}
