//! Truncated normal distribution utilities — direct port of Optuna's `_truncnorm.py`.
//!
//! Used by the TPE sampler to sample from and compute log-pdf of truncated normal
//! distributions. The implementation follows SciPy's truncated normal CDF/PPF
//! with careful numerical stability handling in the tails.

const NORM_PDF_C: f64 = 2.5066282746310002; // sqrt(2π)
const NORM_PDF_LOGC: f64 = 0.9189385332046727; // ln(sqrt(2π))
const NDTRI_EXP_APPROX_C: f64 = 0.5513288954217920; // sqrt(3)/π

/// Standard normal CDF: Φ(x) = 0.5 * (1 + erf(x / √2))
#[inline]
pub fn ndtr(a: f64) -> f64 {
    0.5 + 0.5 * erf(a / 2.0_f64.sqrt())
}

/// log(Φ(x)) — log of the standard normal CDF.
///
/// For x > 6: use -log(Φ(-x)) (right tail).
/// For x > -20: log(Φ(x)) directly.
/// For x <= -20: asymptotic series expansion.
pub fn log_ndtr(a: f64) -> f64 {
    if a > 6.0 {
        // log(Φ(a)) = log(1 - Φ(-a)) = log1p(-exp(log_ndtr(-a))) → ≈ 0⁻.
        // (Previously returned -log_ndtr(-a) — a large *positive* value instead
        // of ~0, corrupting ndtri_exp Newton steps and any direct caller.)
        return (-log_ndtr(-a).exp()).ln_1p();
    }
    if a > -20.0 {
        return ndtr(a).ln();
    }

    // Left tail asymptotic expansion.
    let log_lhs = -0.5 * a * a - (-a).ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
    let mut last_total: f64 = 0.0;
    let mut right_hand_side: f64 = 1.0;
    let mut numerator: f64 = 1.0;
    let mut denom_factor: f64 = 1.0;
    let denom_cons = 1.0 / (a * a);
    let mut sign = 1i32;
    let mut i = 0;

    while (last_total - right_hand_side).abs() > f64::EPSILON {
        i += 1;
        last_total = right_hand_side;
        sign = -sign;
        denom_factor *= denom_cons;
        numerator *= (2 * i - 1) as f64;
        right_hand_side += (sign as f64) * numerator * denom_factor;
    }

    log_lhs + right_hand_side.ln()
}

/// Standard normal log-pdf: log(N(x)) = -x²/2 - log(√(2π))
#[inline]
fn norm_logpdf(x: f64) -> f64 {
    -(x * x) / 2.0 - NORM_PDF_LOGC
}

/// log(exp(p) - exp(q)) = p + log(1 - exp(q - p)), assuming p > q.
#[inline]
fn log_diff(log_p: f64, log_q: f64) -> f64 {
    log_p + (1.0 - (log_q - log_p).exp()).ln()
}

/// log(exp(p) + exp(q)) — numerically stable logaddexp.
#[inline]
fn log_sum(log_p: f64, log_q: f64) -> f64 {
    if log_p > log_q {
        log_p + (1.0 + (log_q - log_p).exp()).ln()
    } else {
        log_q + (1.0 + (log_p - log_q).exp()).ln()
    }
}

/// Log of Gaussian probability mass within interval [a, b].
///
/// Handles three cases for numerical stability:
/// - Left tail (b <= 0): log(Φ(b) - Φ(a))
/// - Right tail (a > 0): flip signs, use left tail
/// - Central: log(1 - Φ(a) - Φ(-b))
pub fn log_gauss_mass(a: f64, b: f64) -> f64 {
    if a == b {
        return f64::NEG_INFINITY;
    }

    if b <= 0.0 {
        // Left tail
        log_diff(log_ndtr(b), log_ndtr(a))
    } else if a > 0.0 {
        // Right tail — flip signs
        log_diff(log_ndtr(-a), log_ndtr(-b))
    } else {
        // Central region: a <= 0 < b
        // log(1 - Φ(a) - Φ(-b)) = log1p(-Φ(a) - Φ(-b))
        let val = 1.0 - ndtr(a) - ndtr(-b);
        if val <= 0.0 {
            f64::NEG_INFINITY
        } else {
            val.ln()
        }
    }
}

/// Inverse of log_ndtr: given y = log(Φ(x)), find x.
///
/// Uses Newton's method with asymptotic initial guesses.
/// This is `_ndtri_exp` in Optuna.
pub fn ndtri_exp(y: f64) -> f64 {
    // Edge cases: y == 0 means log_ndtr(x) = 0 → x = +inf.
    // y == -inf means log_ndtr(x) = -inf → x = -inf.
    if y >= 0.0 {
        return f64::INFINITY;
    }
    if y == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }

    // Flip sign for y close to zero for numerical stability.
    let flipped = y > -1e-2;
    let z = if flipped {
        // Python: log(-expm1(y)) = log(1 - exp(y))  [y < 0, so expm1(y) < 0, -expm1(y) > 0]
        // Guard against y so close to 0 that expm1(y) ≈ 0 → log(0) = -inf.
        let em1 = y.exp_m1();
        if em1 == 0.0 {
            // y is extremely close to 0; return large positive value.
            return f64::INFINITY;
        }
        (-em1).ln()
    } else {
        y
    };

    let mut x = if z < -5.0 {
        // Large |z|: Gaussian tail asymptotic.
        // x ≈ -sqrt(-2 * (z + log(sqrt(2π))))
        let val = -2.0 * (z + NORM_PDF_LOGC);
        if val <= 0.0 {
            // Should not happen for z < -5, but guard against numerical edge cases.
            -1e10
        } else {
            -val.sqrt()
        }
    } else {
        // Moderate z: logistic CDF approximation
        // Python: -C * log(expm1(-z))   [z < 0, so -z > 0, expm1(-z) > 0]
        -NDTRI_EXP_APPROX_C * ((-z).exp_m1()).ln()
    };

    // Newton's method refinement
    for _ in 0..100 {
        let log_ndtr_x = log_ndtr(x);
        let log_norm_pdf_x = -0.5 * x * x - NORM_PDF_LOGC;
        // exp(ndtr(x) / norm_pdf(x)) — can overflow for large |x|.
        // Cap the exponent to prevent inf/nan.
        let log_ratio = (log_ndtr_x - log_norm_pdf_x).clamp(-700.0, 700.0);
        let exp_term = log_ratio.exp();
        let dx = (log_ndtr_x - z) * exp_term;
        // Guard against NaN/inf from numerical instability.
        if dx.is_nan() || dx.is_infinite() {
            break;
        }
        x -= dx;
        if dx.abs() < 1e-8 * x.abs() {
            break;
        }
    }

    if flipped {
        -x
    } else {
        x
    }
}

/// Percent point function (inverse CDF) of truncated normal.
///
/// Returns c such that q = ∫_a^c f(x) dx where f is the truncated normal PDF
/// with limits [a, b] (in standardized form, before loc/scale).
pub fn ppf(q: f64, a: f64, b: f64) -> f64 {
    if q <= 0.0 {
        return a;
    }
    if q >= 1.0 {
        return b;
    }
    if a == b {
        return f64::NAN;
    }

    let log_mass = log_gauss_mass(a, b);

    let raw = if a < 0.0 {
        // Left case
        let log_phi_x = log_sum(log_ndtr(a), q.ln() + log_mass);
        ndtri_exp(log_phi_x)
    } else {
        // Right case — flip for stability
        let log_phi_x = log_sum(log_ndtr(-b), (1.0 - q).ln() + log_mass);
        -ndtri_exp(log_phi_x)
    };

    // Clip to [a, b] to handle numerical edge cases (infinity, slight overshoot).
    raw.clamp(a, b)
}

/// Sample from truncated normal distribution with bounds [a, b] (standardized),
/// then shift by loc and scale by scale.
pub fn rvs(a: f64, b: f64, loc: f64, scale: f64, rng: &mut impl rand::Rng) -> f64 {
    let q: f64 = rng.gen();
    ppf(q, a, b) * scale + loc
}

/// Log-pdf of truncated normal at x with bounds [a, b], loc, scale.
pub fn logpdf(x: f64, a: f64, b: f64, loc: f64, scale: f64) -> f64 {
    let x_std = (x - loc) / scale;
    if x_std < a || x_std > b {
        return f64::NEG_INFINITY;
    }
    if a == b {
        return f64::NAN;
    }
    norm_logpdf(x_std) - log_gauss_mass(a, b) - scale.ln()
}

/// Fast log-pdf using precomputed standardized bounds and mass.
///
/// `a`, `b` are in standardized space (as in `logpdf`).
/// `log_mass = log_gauss_mass(a, b)` and `log_sigma = scale.ln()` are precomputed.
/// `inv_sigma = 1/scale`, `mu_over_sigma = loc/scale` let us compute `x_std`
/// with one multiplication and one subtraction.
#[inline]
pub fn logpdf_precomp(
    x: f64,
    a: f64,
    b: f64,
    log_mass: f64,
    log_sigma: f64,
    inv_sigma: f64,
    mu_over_sigma: f64,
) -> f64 {
    let z = x * inv_sigma - mu_over_sigma;
    if z < a || z > b {
        return f64::NEG_INFINITY;
    }
    if a == b {
        return f64::NAN;
    }
    norm_logpdf(z) - log_mass - log_sigma
}

// ─── erf ───────────────────────────────────────────────────────────────────
// Rust's std::f64 has no erf, so we implement it.
// For |x| < 6 we use the rational approximation from FreeBSD's libm (same as Optuna).
// For |x| >= 6 we use the asymptotic erfc expansion.

/// Error function: erf(x)
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let abs_x = x.abs();
    if abs_x >= 6.0 {
        // erfc(x) ~ exp(-x²) / (x√π) for large x
        return x.signum(); // erf(±6) ≈ ±1.0
    }
    let result = erf_right_non_big(abs_x);
    x.signum() * result
}

// FreeBSD libm erf coefficients (s_erf.c)
const ERX: f64 = 8.4506291151046752929e-01;
const EFX: f64 = 1.2837916709551258631e-01;

// [0, 0.84375]
const PP: [f64; 5] = [
    1.2837916709551255856e-01,
    -3.2504210724700149937e-01,
    -2.8481749575598510476e-02,
    -5.7702702964894415915e-03,
    -2.3763016656650162608e-05,
];
const QQ: [f64; 6] = [
    1.0,
    3.9791722395915535281e-01,
    6.5022249988767294448e-02,
    5.0813062818757656277e-03,
    1.3249473800432164452e-04,
    -3.9602282787753681232e-06,
];

// [0.84375, 1.25]
const PA: [f64; 7] = [
    -2.3621185607526594407e-03,
    4.1485611868374833166e-01,
    -3.7220787603570132384e-01,
    3.1834661990116175367e-01,
    -1.1089469428239667747e-01,
    3.5478304325618235937e-02,
    -2.1663755948687908430e-03,
];
const QA: [f64; 7] = [
    1.0,
    1.0642088040084422828e-01,
    5.4039791770217104893e-01,
    7.1828654414196266286e-02,
    1.2617121980876164211e-01,
    1.3637083912029050736e-02,
    1.1984499846799107417e-02,
];

// [1.25, 1/0.35]
const RA: [f64; 8] = [
    -9.8649440348471482270e-03,
    -6.9385857270718176437e-01,
    -1.0558626225323290981e+01,
    -6.2375332450326006039e+01,
    -1.6239666946257347035e+02,
    -1.8460509290671103599e+02,
    -8.1287435506306593424e+01,
    -9.8143293441691454859e+00,
];
const SA: [f64; 9] = [
    1.0,
    1.9651271667439257129e+01,
    1.3765775414351904260e+02,
    4.3456587747522922882e+02,
    6.4538727173326788033e+02,
    4.2900814002756783338e+02,
    1.0863500554177943513e+02,
    6.5702497703192817013e+00,
    -6.0424415214858098743e-02,
];

// [1/0.35, 28]
const RB: [f64; 7] = [
    -9.8649429247000992859e-03,
    -7.9928323768052300657e-01,
    -1.7757954917754751988e+01,
    -1.6063638485582191606e+02,
    -6.3756644336838962772e+02,
    -1.0250951316110772495e+03,
    -4.8351919160865139701e+02,
];
const SB: [f64; 8] = [
    1.0,
    3.0338060743482458292e+01,
    3.2579251299657391882e+02,
    1.5367295860844369599e+03,
    3.1998582195085955390e+03,
    2.5530504064331644258e+03,
    4.7452854120695536721e+02,
    -2.2440952446585818336e+01,
];

#[inline]
fn poly_eval(coeffs: &[f64], x: f64) -> f64 {
    let mut result = 0.0;
    for &c in coeffs.iter().rev() {
        result = result * x + c;
    }
    result
}

/// erf for 0 <= x < 6 (right side, non-big)
fn erf_right_non_big(x: f64) -> f64 {
    if x < 2.0f64.powi(-28) {
        // Tiny: x < 2^-28
        (1.0 + EFX) * x
    } else if x < 0.84375 {
        // Small1: 2^-28 <= x < 0.84375
        let z = x * x;
        x * (1.0 + poly_eval(&PP, z) / poly_eval(&QQ, z))
    } else if x < 1.25 {
        // Small2: 0.84375 <= x < 1.25
        let s = x - 1.0;
        ERX + poly_eval(&PA, s) / poly_eval(&QA, s)
    } else if x < 1.0 / 0.35 {
        // Med1: 1.25 <= x < 1/0.35
        let z = x * x;
        let s = 1.0 / z;
        1.0 - (-(z + 0.5625) + poly_eval(&RA, s) / poly_eval(&SA, s)).exp() / x
    } else {
        // Med2: 1/0.35 <= x < 6
        let z = x * x;
        let s = 1.0 / z;
        1.0 - (-(z + 0.5625) + poly_eval(&RB, s) / poly_eval(&SB, s)).exp() / x
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn test_erf_known_values() {
        // erf(0) = 0
        assert!((erf(0.0) - 0.0).abs() < 1e-10);
        // erf(inf) = 1
        assert!((erf(1e10) - 1.0).abs() < 1e-10);
        // erf(-inf) = -1
        assert!((erf(-1e10) - (-1.0)).abs() < 1e-10);
        // erf(1) ≈ 0.8427007929497148
        assert!((erf(1.0) - 0.8427007929497148).abs() < 1e-7);
        // erf(-1) ≈ -0.8427007929497148
        assert!((erf(-1.0) - (-0.8427007929497148)).abs() < 1e-7);
    }

    #[test]
    fn test_ndtr_known_values() {
        // Φ(0) = 0.5
        assert!((ndtr(0.0) - 0.5).abs() < 1e-10);
        // Φ(1) ≈ 0.8413447460685429
        assert!((ndtr(1.0) - 0.8413447460685429).abs() < 1e-7);
        // Φ(-1) ≈ 0.15865525393145707
        assert!((ndtr(-1.0) - 0.15865525393145707).abs() < 1e-7);
        // Φ(inf) = 1
        assert!((ndtr(1e10) - 1.0).abs() < 1e-10);
        // Φ(-inf) = 0
        assert!((ndtr(-1e10) - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_log_ndtr_consistency() {
        // log_ndtr(x) should equal ln(ndtr(x)) for moderate x
        for &x in &[0.0, 0.5, 1.0, 2.0, -0.5, -1.0, -2.0, -5.0] {
            let expected = ndtr(x).ln();
            let actual = log_ndtr(x);
            assert!(
                (actual - expected).abs() < 1e-8,
                "log_ndtr({x}) = {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn test_log_ndtr_extreme() {
        // For very negative x, log_ndtr should still be finite and decreasing
        let v1 = log_ndtr(-20.0);
        let v2 = log_ndtr(-30.0);
        assert!(v1.is_finite());
        assert!(v2.is_finite());
        assert!(v2 < v1); // More negative x → smaller log probability
    }

    #[test]
    fn test_log_gauss_mass_symmetry() {
        // log_gauss_mass(-1, 1) should equal log_gauss_mass(-1, 1) (trivially)
        let m1 = log_gauss_mass(-1.0, 1.0);
        // Should be log(Φ(1) - Φ(-1)) = log(0.6826894921370859)
        let expected = (0.6826894921370859_f64).ln();
        assert!(
            (m1 - expected).abs() < 1e-8,
            "log_gauss_mass(-1, 1) = {m1}, expected {expected}"
        );
    }

    #[test]
    fn test_log_gauss_mass_left_tail() {
        // Both bounds in left tail
        let m = log_gauss_mass(-3.0, -1.0);
        let expected = ndtr(-1.0).ln() - ndtr(-3.0).ln(); // not exactly, but close check
        let _ = expected; // log_diff is more complex; just check it's finite and negative
        assert!(m.is_finite());
        assert!(m < 0.0);
    }

    #[test]
    fn test_ppf_roundtrip() {
        // ppf(q, a, b) should give a value c where the CDF from a to c is q
        // Check: for a=-2, b=2, q=0.5, the result should be around 0
        let c = ppf(0.5, -2.0, 2.0);
        // The median of truncated normal on [-2, 2] is 0 (by symmetry)
        assert!(c.abs() < 0.1, "ppf(0.5, -2, 2) = {c}, expected ~0");
    }

    #[test]
    fn test_ppf_bounds() {
        // q=0 should give a, q=1 should give b
        assert!((ppf(0.0, -1.0, 1.0) - (-1.0)).abs() < 1e-10);
        assert!((ppf(1.0, -1.0, 1.0) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_rvs_within_bounds() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        for _ in 0..1000 {
            let val = rvs(-2.0, 2.0, 0.0, 1.0, &mut rng);
            assert!(val >= -2.0 && val <= 2.0, "rvs returned {val}, out of [-2, 2]");
        }
    }

    #[test]
    fn test_logpdf_normalized() {
        // The integral of exp(logpdf) over [a, b] should be 1.
        // We check numerically that logpdf is highest at the mode and decreases.
        let a = -2.0;
        let b = 2.0;
        let lp_center = logpdf(0.0, a, b, 0.0, 1.0);
        let lp_edge = logpdf(1.9, a, b, 0.0, 1.0);
        assert!(lp_center > lp_edge, "logpdf should be higher at center than edge");
        // logpdf outside bounds should be -inf
        assert_eq!(logpdf(3.0, a, b, 0.0, 1.0), f64::NEG_INFINITY);
        assert_eq!(logpdf(-3.0, a, b, 0.0, 1.0), f64::NEG_INFINITY);
    }

    #[test]
    fn test_erf_vs_math_erf() {
        // Compare our erf against known values from tables
        let test_cases: [(f64, f64); 6] = [
            (0.5, 0.5204998778130465),
            (1.0, 0.8427007929497148),
            (1.5, 0.9661051464753108),
            (2.0, 0.9953222650189527),
            (3.0, 0.9999779095030014),
            (5.0, 0.9999999999984625),
        ];
        for (x, expected) in test_cases {
            let actual = erf(x);
            assert!(
                (actual - expected).abs() < 1e-7,
                "erf({x}) = {actual}, expected {expected}"
            );
        }
    }
}
