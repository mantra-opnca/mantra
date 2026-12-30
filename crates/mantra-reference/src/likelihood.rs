//! Clean-room independent likelihood reference functions and oracles.
//!
//! Evaluates continuous and censored (BLQ) observation likelihoods, multivariate Gaussian
//! eta priors, and their derivatives using algorithms strictly independent of `mantra-engine`
//! (e.g. adaptive numerical quadrature for normal CDF, matrix inversion via Gauss-Jordan
//! elimination, and central differences for derivatives).

use mantra_types::math;
use std::collections::BTreeMap;
use std::f64::consts::PI;

use mantra_model::{
    CensoringDirection, CensoringLimits, Expression, ObservedLag, ResidualError, SemanticId,
};

/// Evaluates the standard normal probability density function:
/// phi(t) = (1 / sqrt(2 * pi)) * exp(-0.5 * t^2)
pub fn reference_standard_normal_pdf(t: f64) -> f64 {
    math::exp(-0.5 * t * t) / (2.0 * PI).sqrt()
}

/// Upper tail of standard normal distribution via Laplace continued fraction:
/// Q(x) = integral_x^inf phi(t) dt.
fn normal_tail_continued_fraction(x: f64) -> f64 {
    let mut f = 0.0;
    for k in (1..=400).rev() {
        f = (k as f64) / (x + f);
    }
    reference_standard_normal_pdf(x) / (x + f)
}

/// Independent evaluation of the standard normal CDF from its Maclaurin series
/// (`Phi(z) = 1/2 + phi(z) sum z^(2k+1) / (2k+1)!!`) for `|z| <= 2.5` and the Laplace continued
/// fraction for the tails, accurate to `~1e-14` relative in the left tail down to `Phi(-37)`.
pub fn reference_normal_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z >= 37.0 {
        return 1.0;
    }
    if z <= -37.0 {
        return 0.0;
    }
    if z.abs() > 2.5 {
        let tail = normal_tail_continued_fraction(z.abs());
        if z > 0.0 {
            1.0 - tail
        } else {
            tail
        }
    } else {
        // Maclaurin series of the error function, `Phi(z) = 1/2 + phi(z) sum z^(2k+1) / (2k+1)!!`:
        // every term is positive for `z > 0`, and for `z < 0` the cancellation against `1/2` costs
        // at most a factor `~1/Phi(-2.5) ~ 160` of the `1e-16` rounding.
        let (mut term, mut total, mut k) = (z, z, 0.0_f64);
        while term.abs() > 1e-18 * total.abs() && k < 200.0 {
            k += 1.0;
            term *= z * z / (2.0 * k + 1.0);
            total += term;
        }
        0.5 + reference_standard_normal_pdf(z) * total
    }
}

/// `ln(Gamma(z))` for `z > 0`, by an algorithm production does not use: from `2^-8` up, Stirling's
/// form with Binet's function carried up by its recurrence to `z + n >= 15` and its asymptotic
/// series there with the Bernoulli numbers to `B_16` (production's `special_functions::ln_gamma` is a Lanczos sum, `g = 7`, nine terms; this
/// reference was that same sum until issue #356 made it independent).
///
/// Below `2^-8` it is the Taylor series at zero (issue #356),
/// `ln Gamma(z) = -ln z - gamma z + sum_{k >= 2} (-1)^k zeta(k) z^k / k`, summed to `k = 7`
/// (a remainder below `z^8 / 8`, under `2e-20` relative there). The Lanczos sum's first term
/// divides by `(z - 1) + 1`, which keeps only `z`'s part above the spacing of the numbers near one:
/// it lost digits as `eps / z` and returned an infinity below about `1e-16`. Production takes
/// `ln Gamma(1 + z) - ln z` there (`mantra_model`'s `special_functions::ln_gamma`); this series
/// shares nothing with it.
pub fn reference_ln_gamma(z: f64) -> f64 {
    if z <= 0.0 {
        return f64::NAN;
    }
    if z < 1.0 / 256.0 {
        const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;
        // zeta(2), ..., zeta(7).
        const ZETA: [f64; 6] = [
            1.644_934_066_848_226_4,
            1.202_056_903_159_594_2,
            1.082_323_233_711_138_2,
            1.036_927_755_143_37,
            1.017_343_061_984_449,
            1.008_349_277_381_922_8,
        ];
        let mut tail = 0.0;
        // Horner in z from the highest term down: sum_{k=2..7} (-1)^k zeta(k) z^(k-2) / k.
        for (j, zeta) in ZETA.iter().enumerate().rev() {
            let k = (j + 2) as f64;
            let sign = if (j + 2) % 2 == 0 { 1.0 } else { -1.0 };
            tail = tail * z + sign * zeta / k;
        }
        return -math::ln(z) - EULER_MASCHERONI * z + tail * z * z;
    }
    // Stirling's form with Binet's function mu: ln Gamma(z) = (z - 1/2) ln z - z + ln(2 pi) / 2 +
    // mu(z). mu is carried up by its own recurrence, mu(z) = mu(z + 1) + (z + 1/2) ln(1 + 1/z) - 1,
    // whose terms are small (about 1 / (12 z^2)), to w = z + n >= 15, where its asymptotic series
    // with the Bernoulli numbers B_2 .. B_16 leaves out B_18 / (18 17 w^17), below 2e-21. Nothing
    // large cancels: the recurrence of ln Gamma itself, ln Gamma(w) - ln(z ... (w - 1)), would
    // subtract two numbers near 25 to make one near zero.
    const BERNOULLI: [f64; 8] = [
        1.0 / 6.0,
        -1.0 / 30.0,
        1.0 / 42.0,
        -1.0 / 30.0,
        5.0 / 66.0,
        -691.0 / 2730.0,
        7.0 / 6.0,
        -3617.0 / 510.0,
    ];
    let mut w = z;
    let mut binet = 0.0;
    while w < 15.0 {
        binet += (w + 0.5) * math::ln_1p(1.0 / w) - 1.0;
        w += 1.0;
    }
    let inverse = 1.0 / w;
    let inverse_squared = inverse * inverse;
    let mut series = 0.0;
    for (j, b) in BERNOULLI.iter().enumerate().rev() {
        let k = (j + 1) as f64;
        series = series * inverse_squared + b / (2.0 * k * (2.0 * k - 1.0));
    }
    binet += series * inverse;
    (z - 0.5) * math::ln(z) - z + 0.5 * math::ln(2.0 * PI) + binet
}

/// Clean-room value of an `omega` leaf (issue #97) from a covariance matrix and the two cells'
/// positions: `variance` is the entry `c[i][j]`; `sd` is `sqrt(c[i][i])` on the diagonal and the
/// correlation `c[i][j] / sqrt(c[i][i] c[j][j])` off it. Written from the definitions, not from the
/// production compiler's `omega_cell_value`.
pub fn reference_omega_leaf_value(
    covariance: &[Vec<f64>],
    i: usize,
    j: usize,
    form: mantra_model::OmegaForm,
) -> std::result::Result<f64, String> {
    match form {
        mantra_model::OmegaForm::Variance => Ok(covariance[i][j]),
        mantra_model::OmegaForm::Sd => {
            let (vi, vj) = (covariance[i][i], covariance[j][j]);
            if !(vi > 0.0 && vj > 0.0) {
                return Err("sd form needs positive variances".into());
            }
            if i == j {
                Ok(vi.sqrt())
            } else {
                Ok(covariance[i][j] / (vi.sqrt() * vj.sqrt()))
            }
        }
    }
}

/// Evaluates an AST expression in clean-room reference mode.
pub fn reference_evaluate_expression(
    expr: &Expression,
    pred: f64,
    obs: Option<f64>,
    limits: CensoringLimits,
    params: &BTreeMap<SemanticId, f64>,
) -> std::result::Result<f64, String> {
    reference_evaluate_expression_with_lag(expr, pred, obs, limits, None, params)
}

/// [`reference_evaluate_expression`] for a record that may carry an observed lag (issue #82,
/// stage 6): `has_lag` is 1 with a lag and 0 without, and `lag`/`dt` are errors without one.
pub fn reference_evaluate_expression_with_lag(
    expr: &Expression,
    pred: f64,
    obs: Option<f64>,
    limits: CensoringLimits,
    lag: Option<ObservedLag>,
    params: &BTreeMap<SemanticId, f64>,
) -> std::result::Result<f64, String> {
    match expr {
        Expression::Constant { value } => Ok(*value),
        Expression::Prediction => Ok(pred),
        Expression::Observation => {
            obs.ok_or_else(|| "observation leaf used but record has no observation".into())
        }
        Expression::Lloq => limits
            .lloq
            .ok_or_else(|| "lloq leaf used but record has no lloq".into()),
        Expression::Uloq => limits
            .uloq
            .ok_or_else(|| "uloq leaf used but record has no uloq".into()),
        Expression::Lag => lag
            .map(|lag| lag.value)
            .ok_or_else(|| "lag leaf used but record has no lag".into()),
        Expression::Dt => lag
            .map(|lag| lag.dt)
            .ok_or_else(|| "dt leaf used but record has no lag".into()),
        Expression::HasLag => Ok(if lag.is_some() { 1.0 } else { 0.0 }),
        Expression::Fixed { id } => params
            .get(id)
            .copied()
            .ok_or_else(|| format!("unresolved parameter {}", id.0)),
        // Issue #97: a `sigma` leaf is the residual parameter as declared, or squared.
        Expression::Sigma { id, form } => {
            let value = params
                .get(id)
                .copied()
                .ok_or_else(|| format!("unresolved residual parameter {}", id.0))?;
            Ok(match form {
                mantra_model::SigmaForm::Scale => value,
                mantra_model::SigmaForm::Variance => value * value,
            })
        }
        // An `omega` leaf is a covariance cell, which is not a parameter: the caller supplies it
        // under the leaf's synthetic id, computed by [`reference_omega_leaf_value`].
        Expression::Omega(cell) => {
            let id =
                mantra_model::omega_leaf_synthetic_id(&cell.block, &cell.row, &cell.col, cell.form);
            params
                .get(&id)
                .copied()
                .ok_or_else(|| format!("unresolved omega cell {}", id.0))
        }
        Expression::Add { args } => {
            let mut sum = 0.0;
            for arg in args {
                sum += reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            }
            Ok(sum)
        }
        Expression::Multiply { args } => {
            let mut prod = 1.0;
            for arg in args {
                prod *=
                    reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            }
            Ok(prod)
        }
        Expression::Subtract { left, right } => {
            let l = reference_evaluate_expression_with_lag(left, pred, obs, limits, lag, params)?;
            let r = reference_evaluate_expression_with_lag(right, pred, obs, limits, lag, params)?;
            Ok(l - r)
        }
        Expression::Divide {
            numerator,
            denominator,
        } => {
            let n =
                reference_evaluate_expression_with_lag(numerator, pred, obs, limits, lag, params)?;
            let d = reference_evaluate_expression_with_lag(
                denominator,
                pred,
                obs,
                limits,
                lag,
                params,
            )?;
            if d == 0.0 {
                return Err("division by zero in reference expression evaluation".into());
            }
            Ok(n / d)
        }
        Expression::Log { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            if a <= 0.0 {
                return Err("log of non-positive value".into());
            }
            Ok(math::ln(a))
        }
        Expression::Exp { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            Ok(math::exp(a))
        }
        Expression::Softplus { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            if a > 30.0 {
                Ok(a)
            } else if a < -30.0 {
                Ok(math::exp(a))
            } else {
                Ok(math::ln(1.0 + math::exp(a)))
            }
        }
        Expression::Expit { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            Ok(1.0 / (1.0 + math::exp(-a)))
        }
        Expression::Logit { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            if a <= 0.0 || a >= 1.0 {
                return Err("logit input out of bounds (0, 1)".into());
            }
            Ok(math::ln(a / (1.0 - a)))
        }
        Expression::Lgamma { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            Ok(reference_ln_gamma(a))
        }
        Expression::Pow { base, exponent } => {
            let b = reference_evaluate_expression_with_lag(base, pred, obs, limits, lag, params)?;
            let e =
                reference_evaluate_expression_with_lag(exponent, pred, obs, limits, lag, params)?;
            Ok(math::powf(b, e))
        }
        Expression::Negate { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            Ok(-a)
        }
        Expression::Sqrt { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            if a < 0.0 {
                return Err("sqrt of negative value".into());
            }
            Ok(a.sqrt())
        }
        Expression::Abs { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            Ok(a.abs())
        }
        Expression::Log1p { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            if a <= -1.0 {
                return Err("log1p of a value at or below -1".into());
            }
            // Taylor series where `ln(1 + a)` would cancel; the direct logarithm elsewhere.
            if a.abs() < 1e-4 {
                Ok(a - a * a / 2.0 + a * a * a / 3.0 - a.powi(4) / 4.0)
            } else {
                Ok(math::ln(1.0 + a))
            }
        }
        Expression::Expm1 { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            if a.abs() < 1e-4 {
                Ok(a + a * a / 2.0 + a * a * a / 6.0 + a.powi(4) / 24.0)
            } else {
                Ok(math::exp(a) - 1.0)
            }
        }
        Expression::Erf { arg } => {
            // erf(x) = 2 Phi(sqrt(2) x) - 1, through this module's quadrature normal CDF.
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            Ok(2.0 * reference_normal_cdf(a * std::f64::consts::SQRT_2) - 1.0)
        }
        Expression::LogNdtr { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            if a <= -37.0 {
                return Err("log_ndtr below the reference normal-CDF tail range".into());
            }
            if a > 5.0 {
                Ok(math::ln_1p(-normal_tail_continued_fraction(a)))
            } else {
                Ok(math::ln(reference_normal_cdf(a)))
            }
        }
        Expression::Lbeta { left, right } => {
            let a = reference_evaluate_expression_with_lag(left, pred, obs, limits, lag, params)?;
            let b = reference_evaluate_expression_with_lag(right, pred, obs, limits, lag, params)?;
            if a <= 0.0 || b <= 0.0 {
                return Err("lbeta of a non-positive argument".into());
            }
            Ok(reference_ln_gamma(a) + reference_ln_gamma(b) - reference_ln_gamma(a + b))
        }
        Expression::Logsumexp { args } => {
            if args.is_empty() {
                return Err("logsumexp with no arguments".into());
            }
            let mut sum = 0.0;
            for arg in args {
                let a =
                    reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
                if a.abs() > 600.0 {
                    return Err("logsumexp argument outside the reference's naive range".into());
                }
                sum += math::exp(a);
            }
            Ok(math::ln(sum))
        }
        Expression::Select {
            cmp,
            lhs,
            rhs,
            then,
            otherwise,
            smoothing,
        } => {
            let l = reference_evaluate_expression_with_lag(lhs, pred, obs, limits, lag, params)?;
            let r = reference_evaluate_expression_with_lag(rhs, pred, obs, limits, lag, params)?;
            // A smoothed select (issue #303) blends its branches by the ramp of `l - r` over the
            // width, written here independently of the production blend.
            if let Some(smoothing) = smoothing {
                let weight = ((l - r) / smoothing.width + 0.5).clamp(0.0, 1.0);
                let t =
                    reference_evaluate_expression_with_lag(then, pred, obs, limits, lag, params)?;
                let o = reference_evaluate_expression_with_lag(
                    otherwise, pred, obs, limits, lag, params,
                )?;
                return Ok(o + (t - o) * weight);
            }
            let holds = match cmp {
                mantra_model::SelectComparison::Eq => l == r,
                mantra_model::SelectComparison::Gt => l > r,
                mantra_model::SelectComparison::Ge => l >= r,
            };
            if holds {
                reference_evaluate_expression_with_lag(then, pred, obs, limits, lag, params)
            } else {
                reference_evaluate_expression_with_lag(otherwise, pred, obs, limits, lag, params)
            }
        }
        Expression::LinearAlgebra(la) => {
            let n = la.n;
            if n == 0 || n > 8 || la.matrix.len() != n * n {
                return Err("linear_algebra outside the reference's supported shape".into());
            }
            let mut a = vec![vec![0.0; n]; n];
            for (k, child) in la.matrix.iter().enumerate() {
                a[k / n][k % n] =
                    reference_evaluate_expression_with_lag(child, pred, obs, limits, lag, params)?;
            }
            let mut v = Vec::with_capacity(la.vector.len());
            for child in &la.vector {
                v.push(reference_evaluate_expression_with_lag(
                    child, pred, obs, limits, lag, params,
                )?);
            }
            reference_linear_algebra(la.function, &a, &v, la.index, la.row, la.col)
        }
        _ => Err("unsupported expression variant in reference evaluation".into()),
    }
}

/// Computes the negative log-likelihood of a single observation record under the declared
/// `ResidualError` model.
///
/// If `observation` is `Some(y)`, computes continuous Gaussian observation NLL.
/// A censored record scores the branch of its direction: the left (BLQ) M3 tail `-ln Phi(z)` for the
/// built-in Gaussian errors, or the custom likelihood's own left/right/interval expression.
pub fn reference_record_nll(
    residual: &ResidualError,
    prediction: f64,
    observation: Option<f64>,
    limits: CensoringLimits,
) -> std::result::Result<f64, String> {
    reference_record_nll_with_lag(residual, prediction, observation, limits, None)
}

/// [`reference_record_nll`] for a record that may carry an observed lag (issue #82, stage 6).
pub fn reference_record_nll_with_lag(
    residual: &ResidualError,
    prediction: f64,
    observation: Option<f64>,
    limits: CensoringLimits,
    lag: Option<ObservedLag>,
) -> std::result::Result<f64, String> {
    if let Some(y) = observation {
        match residual {
            ResidualError::Custom(c) => {
                let mut params = BTreeMap::new();
                for (id, val) in c.parameter_ids.iter().zip(&c.parameter_values) {
                    params.insert(id.clone(), *val);
                }
                reference_evaluate_expression_with_lag(
                    &c.observed_nll,
                    prediction,
                    Some(y),
                    limits,
                    lag,
                    &params,
                )
            }
            ResidualError::LogNormal { sigma_log } => {
                if y <= 0.0 || prediction <= 0.0 {
                    return Err("lognormal observation and prediction must be positive".into());
                }
                let variance = sigma_log.powi(2);
                let diff = math::ln(y) - math::ln(prediction);
                Ok(0.5 * (math::ln(2.0 * PI * variance) + diff.powi(2) / variance) + math::ln(y))
            }
            _ => {
                // A record whose variance is zero has no Gaussian density (issue #312); this
                // oracle refuses it on its own test rather than score it against a floor.
                let variance = residual.variance(prediction, lag);
                if !(variance > 0.0 && variance.is_finite()) {
                    return Err(format!(
                        "zero residual variance at prediction {prediction}: no density to score"
                    ));
                }
                let diff = y - prediction;
                Ok(0.5 * (math::ln(2.0 * PI * variance) + diff.powi(2) / variance))
            }
        }
    } else if let Some(direction) = limits.direction() {
        match residual {
            ResidualError::Custom(c) => {
                let censored_expr = c.censored_slot(direction).map_err(|e| e.to_string())?;
                let mut params = BTreeMap::new();
                for (id, val) in c.parameter_ids.iter().zip(&c.parameter_values) {
                    params.insert(id.clone(), *val);
                }
                reference_evaluate_expression_with_lag(
                    censored_expr,
                    prediction,
                    None,
                    limits,
                    lag,
                    &params,
                )
            }
            _ if direction != CensoringDirection::Left => Err(format!(
                "the built-in Gaussian reference implements only left censoring, got {}",
                direction.as_str()
            )),
            ResidualError::LogNormal { sigma_log } => {
                let l = limits.lloq.expect("left censoring carries lloq");
                if prediction <= 0.0 || l <= 0.0 {
                    return Err("lognormal prediction and LLOQ must be positive".into());
                }
                let z = (math::ln(l) - math::ln(prediction)) / sigma_log;
                let cdf = reference_normal_cdf(z).max(1e-300);
                Ok(-math::ln(cdf))
            }
            _ => {
                let l = limits.lloq.expect("left censoring carries lloq");
                let sd = residual.variance(prediction, lag).sqrt();
                if sd <= 0.0 {
                    return Err("residual standard deviation must be positive".into());
                }
                let z = (l - prediction) / sd;
                let cdf = reference_normal_cdf(z).max(1e-300);
                Ok(-math::ln(cdf))
            }
        }
    } else {
        Ok(0.0)
    }
}

/// Independent central-difference derivatives of a record's NLL with respect to `prediction`:
/// returns `(d(nll)/d(pred), d²(nll)/d(pred)²)`.
pub fn reference_record_nll_derivatives(
    residual: &ResidualError,
    prediction: f64,
    observation: Option<f64>,
    limits: CensoringLimits,
    step: f64,
) -> std::result::Result<(f64, f64), String> {
    let h = step * prediction.abs().max(1.0);
    let center = reference_record_nll(residual, prediction, observation, limits)?;
    let plus = reference_record_nll(residual, prediction + h, observation, limits)?;
    let minus = reference_record_nll(residual, prediction - h, observation, limits)?;
    let d1 = (plus - minus) / (2.0 * h);
    let d2 = (plus - 2.0 * center + minus) / (h * h);
    Ok((d1, d2))
}

/// Closed-form analytical oracle for Poisson NLL and its exact derivatives (orders 1..4):
/// nll = lambda - y * ln(lambda) + ln(y!)
/// d1 = 1 - y / lambda
/// d2 = y / lambda^2
/// d3 = -2y / lambda^3
/// d4 = 6y / lambda^4
pub fn reference_poisson_analytical_derivatives(lambda: f64, y: f64) -> (f64, f64, f64, f64, f64) {
    let nll = lambda - y * math::ln(lambda) + reference_ln_gamma(y + 1.0);
    let d1 = 1.0 - y / lambda;
    let d2 = y / lambda.powi(2);
    let d3 = -2.0 * y / lambda.powi(3);
    let d4 = 6.0 * y / lambda.powi(4);
    (nll, d1, d2, d3, d4)
}

/// Closed-form analytical oracle for Negative Binomial NLL and its exact prediction derivatives:
/// Var = mu + alpha * mu^2
/// d1 = (mu - y) / (mu * (1 + alpha * mu))
/// d2 = (y * (1 + 2 * alpha * mu) - alpha * mu^2) / (mu^2 * (1 + alpha * mu)^2)
pub fn reference_negative_binomial_analytical_derivatives(
    mu: f64,
    alpha: f64,
    y: f64,
) -> (f64, f64, f64) {
    let r = 1.0 / alpha;
    let nll = -reference_ln_gamma(y + r)
        + reference_ln_gamma(y + 1.0)
        + reference_ln_gamma(r)
        + (y + r) * math::ln(1.0 + alpha * mu)
        - y * math::ln(alpha * mu);
    let d1 = (mu - y) / (mu * (1.0 + alpha * mu));
    let d2 = (y * (1.0 + 2.0 * alpha * mu) - alpha * mu.powi(2))
        / (mu.powi(2) * (1.0 + alpha * mu).powi(2));
    (nll, d1, d2)
}

/// Closed-form analytical oracle for Bernoulli Logit NLL and its exact derivatives (orders 1..4):
/// p = expit(eta)
/// d1 = p - y
/// d2 = p * (1 - p)
/// d3 = p * (1 - p) * (1 - 2 * p)
/// d4 = p * (1 - p) * (1 - 6 * p * (1 - p))
pub fn reference_bernoulli_logit_analytical_derivatives(
    eta: f64,
    y: f64,
) -> (f64, f64, f64, f64, f64) {
    let p = 1.0 / (1.0 + math::exp(-eta));
    let softplus = if eta > 30.0 {
        eta
    } else if eta < -30.0 {
        math::exp(eta)
    } else {
        math::ln(1.0 + math::exp(eta))
    };
    let nll = softplus - y * eta;
    let d1 = p - y;
    let d2 = p * (1.0 - p);
    let d3 = p * (1.0 - p) * (1.0 - 2.0 * p);
    let d4 = p * (1.0 - p) * (1.0 - 6.0 * p * (1.0 - p));
    (nll, d1, d2, d3, d4)
}

/// Closed-form analytical oracle for Exponential TTE NLL and its exact derivatives (orders 1..4):
pub fn reference_exponential_tte_analytical_derivatives(
    h: f64,
    t: f64,
    censored: bool,
) -> (f64, f64, f64, f64, f64) {
    if censored {
        (h * t, t, 0.0, 0.0, 0.0)
    } else {
        (
            h * t - math::ln(h),
            t - 1.0 / h,
            1.0 / h.powi(2),
            -2.0 / h.powi(3),
            6.0 / h.powi(4),
        )
    }
}

/// Independent 5-point stencil central-difference derivatives for a custom likelihood record w.r.t. prediction.
pub fn reference_custom_record_nll_derivatives(
    residual: &ResidualError,
    prediction: f64,
    observation: Option<f64>,
    limits: CensoringLimits,
    step: f64,
) -> std::result::Result<(f64, f64), String> {
    let h = step * prediction.abs().max(1.0);
    let f0 = reference_record_nll(residual, prediction, observation, limits)?;
    let fp1 = reference_record_nll(residual, prediction + h, observation, limits)?;
    let fm1 = reference_record_nll(residual, prediction - h, observation, limits)?;
    let fp2 = reference_record_nll(residual, prediction + 2.0 * h, observation, limits)?;
    let fm2 = reference_record_nll(residual, prediction - 2.0 * h, observation, limits)?;

    let d1 = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
    let d2 = (-fp2 + 16.0 * fp1 - 30.0 * f0 + 16.0 * fm1 - fm2) / (12.0 * h * h);
    Ok((d1, d2))
}

/// Independent central-difference oracle for joint derivatives w.r.t. [pred, sigma_1, .., sigma_r].
#[allow(clippy::type_complexity)]
pub fn reference_custom_joint_derivatives(
    residual: &ResidualError,
    prediction: f64,
    observation: Option<f64>,
    limits: CensoringLimits,
    step: f64,
) -> std::result::Result<(f64, Vec<f64>, Vec<Vec<f64>>), String> {
    let ResidualError::Custom(c) = residual else {
        return Err("expected Custom residual error".into());
    };
    let r = c.parameter_values.len();
    let dim = 1 + r;
    let mut x = Vec::with_capacity(dim);
    x.push(prediction);
    x.extend_from_slice(&c.parameter_values);

    let eval_at = |pt: &[f64]| -> std::result::Result<f64, String> {
        let mut custom = c.clone();
        custom.parameter_values[..r].copy_from_slice(&pt[1..(r + 1)]);
        let res = ResidualError::Custom(custom);
        reference_record_nll(&res, pt[0], observation, limits)
    };

    let f0 = eval_at(&x)?;
    let mut gradient = vec![0.0; dim];
    let mut hessian = vec![vec![0.0; dim]; dim];

    let h_vec: Vec<f64> = x.iter().map(|&xi| step * xi.abs().max(1.0)).collect();

    for i in 0..dim {
        let mut x_plus = x.clone();
        let mut x_minus = x.clone();
        x_plus[i] += h_vec[i];
        x_minus[i] -= h_vec[i];
        let f_plus = eval_at(&x_plus)?;
        let f_minus = eval_at(&x_minus)?;

        gradient[i] = (f_plus - f_minus) / (2.0 * h_vec[i]);
        hessian[i][i] = (f_plus - 2.0 * f0 + f_minus) / (h_vec[i] * h_vec[i]);
    }

    for i in 0..dim {
        for j in (i + 1)..dim {
            let mut x_pp = x.clone();
            let mut x_pm = x.clone();
            let mut x_mp = x.clone();
            let mut x_mm = x.clone();

            x_pp[i] += h_vec[i];
            x_pp[j] += h_vec[j];
            x_pm[i] += h_vec[i];
            x_pm[j] -= h_vec[j];
            x_mp[i] -= h_vec[i];
            x_mp[j] += h_vec[j];
            x_mm[i] -= h_vec[i];
            x_mm[j] -= h_vec[j];

            let f_pp = eval_at(&x_pp)?;
            let f_pm = eval_at(&x_pm)?;
            let f_mp = eval_at(&x_mp)?;
            let f_mm = eval_at(&x_mm)?;

            let cross = (f_pp - f_pm - f_mp + f_mm) / (4.0 * h_vec[i] * h_vec[j]);
            hessian[i][j] = cross;
            hessian[j][i] = cross;
        }
    }

    Ok((f0, gradient, hessian))
}

/// Independent central-difference oracle for higher-order derivatives (d1, d2, d3, d4) w.r.t. prediction.
pub fn reference_custom_higher_order_derivatives(
    residual: &ResidualError,
    prediction: f64,
    observation: Option<f64>,
    limits: CensoringLimits,
    step: f64,
) -> std::result::Result<(f64, f64, f64, f64, f64), String> {
    let h = step * prediction.abs().max(1.0);
    let f0 = reference_record_nll(residual, prediction, observation, limits)?;
    let fp1 = reference_record_nll(residual, prediction + h, observation, limits)?;
    let fm1 = reference_record_nll(residual, prediction - h, observation, limits)?;
    let fp2 = reference_record_nll(residual, prediction + 2.0 * h, observation, limits)?;
    let fm2 = reference_record_nll(residual, prediction - 2.0 * h, observation, limits)?;

    let d1 = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
    let d2 = (-fp2 + 16.0 * fp1 - 30.0 * f0 + 16.0 * fm1 - fm2) / (12.0 * h * h);
    let d3 = (fp2 - 2.0 * fp1 + 2.0 * fm1 - fm2) / (2.0 * h.powi(3));
    let d4 = (fp2 - 4.0 * fp1 + 6.0 * f0 - 4.0 * fm1 + fm2) / h.powi(4);

    Ok((f0, d1, d2, d3, d4))
}

/// Inverts a small square matrix using Gauss-Jordan elimination with partial pivoting.
/// Completely independent of Cholesky factorization.
#[allow(clippy::needless_range_loop)]
pub fn reference_matrix_inverse(matrix: &[Vec<f64>]) -> std::result::Result<Vec<Vec<f64>>, String> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|r| r.len() != n) {
        return Err("matrix must be non-empty and square".into());
    }
    let mut augmented = vec![vec![0.0; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            augmented[i][j] = matrix[i][j];
        }
        augmented[i][n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = augmented[col][col].abs();
        for row in (col + 1)..n {
            if augmented[row][col].abs() > max_val {
                max_val = augmented[row][col].abs();
                pivot_row = row;
            }
        }
        if max_val < 1e-15 {
            return Err("matrix is singular or near-singular".into());
        }
        augmented.swap(col, pivot_row);
        let pivot = augmented[col][col];
        for j in 0..(2 * n) {
            augmented[col][j] /= pivot;
        }
        for row in 0..n {
            if row != col {
                let factor = augmented[row][col];
                for j in 0..(2 * n) {
                    augmented[row][j] -= factor * augmented[col][j];
                }
            }
        }
    }
    let mut inv = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            inv[i][j] = augmented[i][n + j];
        }
    }
    Ok(inv)
}

/// Independent determinant calculation via LU-decomposition with partial pivoting.
#[allow(clippy::needless_range_loop)]
pub fn reference_determinant(matrix: &[Vec<f64>]) -> std::result::Result<f64, String> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|r| r.len() != n) {
        return Err("matrix must be non-empty and square".into());
    }
    let mut a = matrix.to_vec();
    let mut det = 1.0;
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for row in (col + 1)..n {
            if a[row][col].abs() > max_val {
                max_val = a[row][col].abs();
                pivot_row = row;
            }
        }
        if max_val < 1e-15 {
            return Ok(0.0);
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            det = -det;
        }
        let pivot = a[col][col];
        det *= pivot;
        for row in (col + 1)..n {
            let factor = a[row][col] / pivot;
            for j in col..n {
                a[row][j] -= factor * a[col][j];
            }
        }
    }
    Ok(det)
}

/// Independent evaluation of the multivariate normal random-effect prior NLL:
/// eta_prior_nll = 0.5 * (eta^T * Omega^-1 * eta + ln|2 * pi * Omega|)
pub fn reference_eta_prior_nll(
    eta: &[f64],
    omega: &[Vec<f64>],
) -> std::result::Result<f64, String> {
    let q = eta.len();
    if q != omega.len() || omega.iter().any(|r| r.len() != q) {
        return Err("eta and omega dimension mismatch".into());
    }
    let inv = reference_matrix_inverse(omega)?;
    let det = reference_determinant(omega)?;
    if det <= 0.0 {
        return Err("omega determinant must be strictly positive".into());
    }
    let mut quad = 0.0;
    for i in 0..q {
        for j in 0..q {
            quad += eta[i] * inv[i][j] * eta[j];
        }
    }
    let log_det_2pi = math::ln(det) + (q as f64) * math::ln(2.0 * PI);
    Ok(0.5 * (quad + log_det_2pi))
}

/// Independent central-difference Hessian-vector product oracle:
/// H * v approx (grad(x + h * v) - grad(x - h * v)) / (2 * h)
pub fn reference_finite_difference_hvp<F>(
    x: &[f64],
    v: &[f64],
    step: f64,
    grad_fn: &F,
) -> std::result::Result<Vec<f64>, String>
where
    F: Fn(&[f64]) -> std::result::Result<Vec<f64>, String>,
{
    let n = x.len();
    if v.len() != n {
        return Err("dimension mismatch between point and vector".into());
    }
    let h = step.max(1e-8);
    let mut plus = x.to_vec();
    let mut minus = x.to_vec();
    for i in 0..n {
        plus[i] += h * v[i];
        minus[i] -= h * v[i];
    }
    let g_plus = grad_fn(&plus)?;
    let g_minus = grad_fn(&minus)?;
    if g_plus.len() != n || g_minus.len() != n {
        return Err("gradient output dimension mismatch".into());
    }
    let mut hvp = vec![0.0; n];
    for i in 0..n {
        hvp[i] = (g_plus[i] - g_minus[i]) / (2.0 * h);
    }
    Ok(hvp)
}

/// Determinant by Laplace (cofactor) expansion along the first row. Deliberately not elimination:
/// the production path is Gauss-Jordan over a dual carrier, and a check must not share its algorithm.
fn reference_det(a: &[Vec<f64>]) -> f64 {
    let n = a.len();
    if n == 1 {
        return a[0][0];
    }
    let mut total = 0.0;
    for (j, entry) in a[0].iter().enumerate() {
        let minor: Vec<Vec<f64>> = a[1..]
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter(|(c, _)| *c != j)
                    .map(|(_, x)| *x)
                    .collect()
            })
            .collect();
        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        total += sign * entry * reference_det(&minor);
    }
    total
}

/// `solve`, `det`, `inverse_entry` and `quad_form` by cofactor expansion and Cramer's rule.
fn reference_linear_algebra(
    function: mantra_model::LinearAlgebraFunction,
    a: &[Vec<f64>],
    vector: &[f64],
    index: Option<usize>,
    row: Option<usize>,
    col: Option<usize>,
) -> std::result::Result<f64, String> {
    use mantra_model::LinearAlgebraFunction as F;
    let n = a.len();
    let det = reference_det(a);
    let scale = a.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
    let singular = |det: f64| det.is_nan() || det.abs() <= 1e-10 * scale.powi(n as i32);
    match function {
        F::Det => {
            if singular(det) {
                return Err("det of a numerically singular matrix".into());
            }
            Ok(det)
        }
        F::Solve => {
            if singular(det) {
                return Err("solve of a numerically singular matrix".into());
            }
            let i = index.ok_or("solve needs an index")?;
            let mut replaced = a.to_vec();
            for (r, row_values) in replaced.iter_mut().enumerate() {
                row_values[i] = vector[r];
            }
            Ok(reference_det(&replaced) / det)
        }
        F::InverseEntry => {
            if singular(det) {
                return Err("inverse of a numerically singular matrix".into());
            }
            // (A^-1)[r][c] = cofactor(c, r) / det.
            let (r, c) = (row.ok_or("needs row")?, col.ok_or("needs col")?);
            let minor: Vec<Vec<f64>> = (0..n)
                .filter(|x| *x != c)
                .map(|x| (0..n).filter(|y| *y != r).map(|y| a[x][y]).collect())
                .collect();
            let sign = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
            let cofactor = if n == 1 {
                1.0
            } else {
                sign * reference_det(&minor)
            };
            Ok(cofactor / det)
        }
        F::QuadForm => Ok((0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| vector[i] * a[i][j] * vector[j])
            .sum()),
    }
}

#[cfg(test)]
mod tests {
    /// Issue #356: below `2^-8` the reference is finite and is the series at zero. Its leading
    /// terms `-ln z - gamma z` hold it to rounding at the smallest arguments (the next term is
    /// `zeta(2) z^2 / 2`), the first correction is checked at `1e-3`, and at `2^-8` the series
    /// meets the recurrence-and-Stirling form above it to `1e-11`.
    /// Issue #356: from `2^-8` to `1e3`, against values of `ln Gamma` that need no algorithm:
    /// `ln (n - 1)!` at the integers and `ln((2n)! sqrt(pi) / (4^n n!))` at the half-integers,
    /// each a sum of logarithms of integers, and the tabulated `Gamma(1/3)`, `Gamma(1/4)` and
    /// `Gamma(2^-8)` (from `Gamma(1 + x) / x` with `Gamma(1 + 2^-8)` from the series at zero, which
    /// the reference does not use there). Relative to `max(|ln Gamma|, 1)`, to `1e-14`: the
    /// recurrence's terms leave a few ulps of order one where `ln Gamma` is near zero.
    #[test]
    fn reference_ln_gamma_matches_exact_values_from_two_to_the_minus_eight_to_a_thousand() {
        use super::reference_ln_gamma;
        use mantra_types::math;
        let ln_factorial = |n: u32| (2..=n).map(|k| math::ln(f64::from(k))).sum::<f64>();
        let check = |z: f64, want: f64| {
            let got = reference_ln_gamma(z);
            assert!(
                (got - want).abs() <= 1e-14 * want.abs().max(1.0),
                "ln Gamma({z}): {got} against {want}"
            );
        };
        for n in [
            1u32, 2, 3, 4, 5, 7, 10, 14, 15, 16, 20, 31, 50, 100, 171, 500, 1000,
        ] {
            check(f64::from(n), ln_factorial(n - 1));
        }
        for n in [0u32, 1, 2, 3, 6, 10, 14, 15, 40, 100, 499] {
            let z = f64::from(n) + 0.5;
            let want = ln_factorial(2 * n) - f64::from(n) * math::ln(4.0) - ln_factorial(n)
                + 0.5 * math::ln(std::f64::consts::PI);
            check(z, want);
        }
        check(1.0 / 3.0, math::ln(2.678_938_534_707_747_6));
        check(0.25, math::ln(3.625_609_908_221_908));
        check(0.75, math::ln(1.225_416_702_465_177_6));
        // Gamma(1 + x) = exp(-gamma x + sum_{k>=2} (-1)^k zeta(k) x^k / k), x = 2^-8.
        let x: f64 = 1.0 / 256.0;
        // zeta(2), ..., zeta(7).
        let zeta = [
            1.644_934_066_848_226_4,
            1.202_056_903_159_594_2,
            1.082_323_233_711_138_2,
            1.036_927_755_143_37,
            1.017_343_061_984_449,
            1.008_349_277_381_922_8,
        ];
        let mut ln_gamma_one_plus = -0.577_215_664_901_532_9 * x;
        for (j, z) in zeta.iter().enumerate() {
            let k = j as i32 + 2;
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            ln_gamma_one_plus += sign * z * x.powi(k) / f64::from(k);
        }
        check(x, ln_gamma_one_plus - math::ln(x));
    }

    #[test]
    fn reference_ln_gamma_is_finite_and_its_series_below_two_to_the_minus_eight() {
        use super::reference_ln_gamma;
        use mantra_types::math;
        let gamma = 0.577_215_664_901_532_9;
        for z in [1e-16, 1e-30, 1e-160, 1e-300, 5e-320] {
            let got = reference_ln_gamma(z);
            let want = -math::ln(z) - gamma * z;
            assert!(
                got.is_finite() && (got - want).abs() <= 1e-15 * want.abs(),
                "{z}: {got}"
            );
        }
        let z = 1e-3;
        let want = -math::ln(z) - gamma * z + 1.644_934_066_848_226_4 * z * z / 2.0;
        assert!((reference_ln_gamma(z) - want).abs() < 1e-9 * z * z * 1e6);
        // The series and the Lanczos form meet at 2^-8.
        let edge = 1.0 / 256.0;
        let below = reference_ln_gamma(edge * (1.0 - 1e-12));
        let at = reference_ln_gamma(edge);
        assert!((below - at).abs() < 1e-11, "{below} against {at}");
    }

    use super::*;

    #[test]
    fn reference_normal_cdf_matches_known_values() {
        // Standard normal quantiles: Phi(0) = 0.5, Phi(1.95996) approx 0.975
        assert!((reference_normal_cdf(0.0) - 0.5).abs() < 1e-12);
        assert!((reference_normal_cdf(1.959963984540054) - 0.975).abs() < 1e-7);
        assert!((reference_normal_cdf(-1.959963984540054) - 0.025).abs() < 1e-7);
        assert!((reference_normal_cdf(3.0) - 0.9986501019683699).abs() < 1e-8);
        assert!((reference_normal_cdf(-3.0) - 0.0013498980316300946).abs() < 1e-8);
    }

    /// The production evaluator (`mantra_model::evaluate_likelihood_expression`) and this
    /// module's independently written evaluator must agree on every new operator. The two share
    /// the `Expression` type and nothing else: production uses series/continued-fraction special
    /// functions, the reference uses Taylor branches and adaptive-quadrature normal CDF.
    #[test]
    fn reference_evaluator_agrees_with_production_on_the_new_operators() {
        let boxed = |e: Expression| Box::new(e);
        let pred = Expression::Prediction;
        let constant = |value: f64| Expression::Constant { value };
        let cases: Vec<(&str, Expression, Vec<f64>)> = vec![
            (
                "log1p",
                Expression::Log1p {
                    arg: boxed(pred.clone()),
                },
                vec![-0.95, -0.3, 1e-9, 0.5, 40.0],
            ),
            (
                "expm1",
                Expression::Expm1 {
                    arg: boxed(pred.clone()),
                },
                vec![-5.0, -1e-9, 1e-9, 0.7, 6.0],
            ),
            (
                "erf",
                Expression::Erf {
                    arg: boxed(pred.clone()),
                },
                vec![-3.0, -0.4, 0.0, 0.9, 2.2],
            ),
            (
                "log_ndtr",
                Expression::LogNdtr {
                    arg: boxed(pred.clone()),
                },
                vec![-30.0, -6.0, -1.0, 0.0, 2.0, 8.0],
            ),
            (
                "lbeta",
                Expression::Lbeta {
                    left: boxed(pred.clone()),
                    right: boxed(constant(2.5)),
                },
                vec![0.3, 1.0, 7.5],
            ),
            (
                "logsumexp",
                Expression::Logsumexp {
                    args: vec![pred.clone(), constant(-1.0), constant(0.5)],
                },
                vec![-20.0, 0.0, 12.0],
            ),
        ];
        for (name, expression, points) in cases {
            for x in points {
                let production = mantra_model::evaluate_likelihood_expression(
                    &expression,
                    &BTreeMap::new(),
                    &BTreeMap::new(),
                    x,
                    None,
                    CensoringLimits::NONE,
                )
                .unwrap();
                let reference = reference_evaluate_expression(
                    &expression,
                    x,
                    None,
                    CensoringLimits::NONE,
                    &BTreeMap::new(),
                )
                .unwrap();
                assert!(
                    (production - reference).abs() <= 1e-9 * production.abs().max(1.0),
                    "{name}({x}): production {production}, reference {reference}"
                );
            }
        }
    }

    #[test]
    fn reference_matrix_inverse_and_determinant_match_identity() {
        let mat = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
        let inv = reference_matrix_inverse(&mat).unwrap();
        let det = reference_determinant(&mat).unwrap();
        assert!((det - 5.0).abs() < 1e-12);
        // inv = [[0.6, -0.2], [-0.2, 0.4]]
        assert!((inv[0][0] - 0.6).abs() < 1e-12);
        assert!((inv[0][1] - (-0.2)).abs() < 1e-12);
        assert!((inv[1][0] - (-0.2)).abs() < 1e-12);
        assert!((inv[1][1] - 0.4).abs() < 1e-12);
    }

    #[test]
    fn reference_eta_prior_nll_matches_independent_formula() {
        let eta = [0.2, -0.1];
        let omega = vec![vec![0.04, 0.0], vec![0.0, 0.09]];
        let nll = reference_eta_prior_nll(&eta, &omega).unwrap();
        // quad = (0.2^2 / 0.04 + 0.1^2 / 0.09) = 1.0 + 1/9 = 10/9
        // det = 0.0036, ln(det * (2*pi)^2) = ln(0.0036 * 39.4784176) = ln(0.1421223)
        let expected = 0.5 * (10.0 / 9.0 + math::ln(0.0036_f64 * 4.0 * PI * PI));
        assert!((nll - expected).abs() < 1e-10);
    }

    /// `power_normal`/`combined_sd_normal` (issue #188) against formulas written independently
    /// here, not by calling `ResidualError::variance` — the algorithmic-independence check
    /// AGENTS.md requires for a new scientific kernel, not just the shared-plumbing cross-check
    /// `reference_record_nll`'s generic branch already gives every additive-family kind.
    #[test]
    fn power_normal_and_combined_sd_normal_match_independently_written_variance_formulas() {
        let power = ResidualError::Power {
            sigma_prop: 0.2,
            power: 1.3,
        };
        let combined_sd = ResidualError::CombinedSd {
            sigma_add: 0.3,
            sigma_prop: 0.15,
        };
        for pred in [0.5, 1.2, 5.0, 15.0, -2.0, -7.5_f64] {
            // sigma = sigma_prop * |pred|^power, variance = sigma^2.
            let power_expected = (0.2_f64 * math::powf(pred.abs(), 1.3)).powi(2);
            let power_actual = power.variance(pred, None);
            assert!(
                (power_actual - power_expected).abs() < 1e-12 * power_expected.max(1.0),
                "power_normal at pred={pred}: actual={power_actual}, expected={power_expected}"
            );

            // sigma = sigma_add + sigma_prop * |pred|, variance = sigma^2.
            let sd_expected = (0.3 + 0.15 * pred.abs()).powi(2);
            let sd_actual = combined_sd.variance(pred, None);
            assert!(
                (sd_actual - sd_expected).abs() < 1e-12 * sd_expected.max(1.0),
                "combined_sd_normal at pred={pred}: actual={sd_actual}, expected={sd_expected}"
            );
        }
    }

    #[test]
    fn reference_record_derivatives_match_central_differences() {
        let residual = ResidualError::Combined {
            sigma_add: 0.1,
            sigma_prop: 0.2,
        };
        let pred = 2.5;
        let obs = Some(2.7);
        let (d1, d2) =
            reference_record_nll_derivatives(&residual, pred, obs, CensoringLimits::NONE, 1e-5)
                .unwrap();
        assert!(d1.is_finite() && d2.is_finite() && d2 > 0.0);
    }

    #[test]
    fn reference_ln_gamma_matches_known_factorials() {
        assert!((reference_ln_gamma(1.0) - 0.0).abs() < 1e-12);
        assert!((reference_ln_gamma(2.0) - 0.0).abs() < 1e-12); // ln(1!) = 0
        assert!((reference_ln_gamma(3.0) - math::ln(2.0_f64)).abs() < 1e-12); // ln(2!) = ln(2)
        assert!((reference_ln_gamma(4.0) - math::ln(6.0_f64)).abs() < 1e-12); // ln(3!) = ln(6)
        assert!((reference_ln_gamma(5.0) - math::ln(24.0_f64)).abs() < 1e-12); // ln(4!) = ln(24)
    }

    #[test]
    fn reference_poisson_analytical_matches_central_differences() {
        let lambda = 4.5;
        let y = 3.0;
        let (nll_ana, d1_ana, d2_ana, d3_ana, d4_ana) =
            reference_poisson_analytical_derivatives(lambda, y);
        assert!(nll_ana > 0.0);

        // Verify with custom model
        let custom = mantra_model::CompiledCustomLikelihood {
            declared_support: Default::default(),
            family: mantra_model::LikelihoodFamily::Poisson,
            expected_information: mantra_model::ExpectedInformationSupport::ClosedForm,
            bindings: None,
            mixed: None,
            observed_lag: None,
            hidden_markov: None,
            aggregate: None,
            geometric: None,
            parameter_ids: vec![],
            parameter_values: vec![],
            observed_nll: Expression::Add {
                args: vec![
                    Expression::Subtract {
                        left: Box::new(Expression::Prediction),
                        right: Box::new(Expression::Multiply {
                            args: vec![
                                Expression::Observation,
                                Expression::Log {
                                    arg: Box::new(Expression::Prediction),
                                },
                            ],
                        }),
                    },
                    Expression::Lgamma {
                        arg: Box::new(Expression::Add {
                            args: vec![
                                Expression::Observation,
                                Expression::Constant { value: 1.0 },
                            ],
                        }),
                    },
                ],
            },
            censored_nll: None,
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight: None,
            expected_observation: None,
        };
        let res = ResidualError::Custom(Box::new(custom));
        let (_, d1_fd, d2_fd, d3_fd, d4_fd) = reference_custom_higher_order_derivatives(
            &res,
            lambda,
            Some(y),
            CensoringLimits::NONE,
            1e-3,
        )
        .unwrap();

        assert!((d1_ana - d1_fd).abs() < 1e-5);
        assert!((d2_ana - d2_fd).abs() < 1e-4);
        assert!((d3_ana - d3_fd).abs() < 1e-3);
        assert!((d4_ana - d4_fd).abs() < 1e-2);
    }

    #[test]
    fn reference_bernoulli_logit_analytical_matches_central_differences() {
        let eta = 0.75;
        let y = 1.0;
        let (_, d1_ana, d2_ana, d3_ana, d4_ana) =
            reference_bernoulli_logit_analytical_derivatives(eta, y);

        let custom = mantra_model::CompiledCustomLikelihood {
            declared_support: Default::default(),
            family: mantra_model::LikelihoodFamily::BernoulliLogit,
            expected_information: mantra_model::ExpectedInformationSupport::ClosedForm,
            bindings: None,
            mixed: None,
            observed_lag: None,
            hidden_markov: None,
            aggregate: None,
            geometric: None,
            parameter_ids: vec![],
            parameter_values: vec![],
            observed_nll: Expression::Subtract {
                left: Box::new(Expression::Softplus {
                    arg: Box::new(Expression::Prediction),
                }),
                right: Box::new(Expression::Multiply {
                    args: vec![Expression::Observation, Expression::Prediction],
                }),
            },
            censored_nll: None,
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight: None,
            expected_observation: None,
        };
        let res = ResidualError::Custom(Box::new(custom));
        let (_, d1_fd, d2_fd, d3_fd, d4_fd) = reference_custom_higher_order_derivatives(
            &res,
            eta,
            Some(y),
            CensoringLimits::NONE,
            1e-3,
        )
        .unwrap();

        assert!((d1_ana - d1_fd).abs() < 1e-5);
        assert!((d2_ana - d2_fd).abs() < 1e-4);
        assert!((d3_ana - d3_fd).abs() < 1e-3);
        assert!((d4_ana - d4_fd).abs() < 1e-2);
    }

    // ---- closed-form and hand-computed checks of the reference oracles (issue #174) -----------

    fn sid(name: &str) -> SemanticId {
        SemanticId(name.into())
    }

    fn num(value: f64) -> Expression {
        Expression::Constant { value }
    }

    fn boxed(expression: Expression) -> Box<Expression> {
        Box::new(expression)
    }

    fn eval_at(expression: &Expression, pred: f64) -> std::result::Result<f64, String> {
        reference_evaluate_expression(
            expression,
            pred,
            Some(2.0),
            CensoringLimits::NONE,
            &BTreeMap::new(),
        )
    }

    #[test]
    fn normal_cdf_saturates_at_the_tails_and_matches_published_values() {
        assert!(reference_normal_cdf(f64::NAN).is_nan());
        assert_eq!(reference_normal_cdf(37.0), 1.0);
        assert_eq!(reference_normal_cdf(-37.0), 0.0);
        // Phi(-5), Phi(-10) (continued-fraction tail) and Phi(2.6) (series branch) to 1e-11 relative.
        for (z, expected) in [
            (-5.0, 2.866_515_718_791_939e-7),
            (-10.0, 7.619_853_024_160_527e-24),
            (-2.6, 4.661_188_023_718_743e-3),
            (2.6, 0.995_338_811_976_281_3),
        ] {
            let value = reference_normal_cdf(z);
            assert!(
                (value / expected - 1.0).abs() < 1e-11,
                "Phi({z}) = {value:e}, expected {expected:e}"
            );
        }
        // The upper tail is the complement of the lower one.
        let upper = reference_normal_cdf(5.0);
        assert!(
            (upper - (1.0 - 2.866_515_718_791_939e-7)).abs() < 1e-15,
            "{upper}"
        );
    }

    #[test]
    fn standard_normal_pdf_and_ln_gamma_match_closed_forms() {
        let c = 1.0 / (2.0 * PI).sqrt();
        assert!((reference_standard_normal_pdf(0.0) - c).abs() < 1e-16);
        assert!((reference_standard_normal_pdf(2.0) - c * math::exp(-2.0f64)).abs() < 1e-16);
        // Gamma(1/2) = sqrt(pi); Gamma(10) = 9! = 362880; non-positive arguments are NaN.
        assert!((reference_ln_gamma(0.5) - 0.5 * math::ln(PI)).abs() < 1e-12);
        assert!((reference_ln_gamma(10.0) - math::ln(362_880.0f64)).abs() < 1e-11);
        assert!(reference_ln_gamma(0.0).is_nan());
        assert!(reference_ln_gamma(-1.5).is_nan());
    }

    #[test]
    fn omega_leaf_value_is_the_cell_variance_sd_or_correlation() {
        use mantra_model::OmegaForm::{Sd, Variance};
        let covariance = vec![vec![4.0, 1.2], vec![1.2, 9.0]];
        assert_eq!(
            reference_omega_leaf_value(&covariance, 0, 0, Variance),
            Ok(4.0)
        );
        assert_eq!(
            reference_omega_leaf_value(&covariance, 1, 0, Variance),
            Ok(1.2)
        );
        assert_eq!(reference_omega_leaf_value(&covariance, 0, 0, Sd), Ok(2.0));
        assert_eq!(reference_omega_leaf_value(&covariance, 1, 1, Sd), Ok(3.0));
        // Correlation 1.2 / (2 * 3) = 0.2, symmetric in the cell's two indices.
        let rho = reference_omega_leaf_value(&covariance, 0, 1, Sd).unwrap();
        assert!((rho - 0.2).abs() < 1e-15);
        assert_eq!(
            reference_omega_leaf_value(&covariance, 1, 0, Sd).unwrap(),
            rho
        );
        let degenerate = vec![vec![0.0, 0.0], vec![0.0, 1.0]];
        // A zero variance refuses the sd form on the diagonal and in the correlation it enters.
        for (i, j) in [(0, 0), (0, 1)] {
            assert_eq!(
                reference_omega_leaf_value(&degenerate, i, j, Sd),
                Err("sd form needs positive variances".to_string())
            );
        }
        assert_eq!(reference_omega_leaf_value(&degenerate, 1, 1, Sd), Ok(1.0));
        // The variance form needs no positivity.
        assert_eq!(
            reference_omega_leaf_value(&degenerate, 0, 0, Variance),
            Ok(0.0)
        );
    }

    #[test]
    fn leaves_read_their_record_or_name_what_is_missing() {
        let limits = CensoringLimits::new(Some(0.5), Some(9.0));
        let none = BTreeMap::new();
        let read = |expression: &Expression, obs, limits, lag| {
            reference_evaluate_expression_with_lag(expression, 1.25, obs, limits, lag, &none)
        };
        let lag = Some(ObservedLag {
            value: 1.5,
            dt: 0.25,
        });
        assert_eq!(read(&Expression::Prediction, None, limits, None), Ok(1.25));
        assert_eq!(
            read(&Expression::Observation, Some(7.0), limits, None),
            Ok(7.0)
        );
        assert_eq!(read(&Expression::Lloq, None, limits, None), Ok(0.5));
        assert_eq!(read(&Expression::Uloq, None, limits, None), Ok(9.0));
        assert_eq!(read(&Expression::Lag, None, limits, lag), Ok(1.5));
        assert_eq!(read(&Expression::Dt, None, limits, lag), Ok(0.25));
        assert_eq!(read(&Expression::HasLag, None, limits, lag), Ok(1.0));
        assert_eq!(read(&Expression::HasLag, None, limits, None), Ok(0.0));
        let none_limits = CensoringLimits::NONE;
        for (expression, message) in [
            (
                Expression::Observation,
                "observation leaf used but record has no observation",
            ),
            (Expression::Lloq, "lloq leaf used but record has no lloq"),
            (Expression::Uloq, "uloq leaf used but record has no uloq"),
            (Expression::Lag, "lag leaf used but record has no lag"),
            (Expression::Dt, "dt leaf used but record has no lag"),
        ] {
            assert_eq!(
                read(&expression, None, none_limits, None),
                Err(message.to_string())
            );
        }
        // A lag reaches a leaf nested under operators: the recursion forwards it.
        let nested = Expression::Add {
            args: vec![Expression::Lag, Expression::Dt],
        };
        assert_eq!(read(&nested, None, none_limits, lag), Ok(1.75));
    }

    #[test]
    fn parameter_sigma_and_omega_leaves_resolve_through_the_parameter_map() {
        let block = sid("B");
        let (a, b) = (sid("A"), sid("Bq"));
        let cell =
            |row: &SemanticId, col: &SemanticId| Expression::Omega(boxed_cell(&block, row, col));
        fn boxed_cell(
            block: &SemanticId,
            row: &SemanticId,
            col: &SemanticId,
        ) -> Box<mantra_model::OmegaCell> {
            Box::new(mantra_model::OmegaCell {
                block: block.clone(),
                row: row.clone(),
                col: col.clone(),
                form: mantra_model::OmegaForm::Variance,
            })
        }
        let synthetic = mantra_model::omega_leaf_synthetic_id(
            &block,
            &a,
            &b,
            mantra_model::OmegaForm::Variance,
        );
        let mut params = BTreeMap::new();
        params.insert(sid("THETA"), 3.0);
        params.insert(sid("SIGMA"), 0.3);
        params.insert(synthetic, 0.75);
        let eval = |expression: &Expression| {
            reference_evaluate_expression(expression, 1.0, None, CensoringLimits::NONE, &params)
        };
        assert_eq!(eval(&Expression::Fixed { id: sid("THETA") }), Ok(3.0));
        assert_eq!(
            eval(&Expression::Fixed { id: sid("MISSING") }),
            Err("unresolved parameter MISSING".to_string())
        );
        let sigma = |form| Expression::Sigma {
            id: sid("SIGMA"),
            form,
        };
        assert_eq!(eval(&sigma(mantra_model::SigmaForm::Scale)), Ok(0.3));
        let squared = eval(&sigma(mantra_model::SigmaForm::Variance)).unwrap();
        assert!((squared - 0.09).abs() < 1e-16);
        assert_eq!(
            eval(&Expression::Sigma {
                id: sid("NOPE"),
                form: mantra_model::SigmaForm::Scale
            }),
            Err("unresolved residual parameter NOPE".to_string())
        );
        // A cell is one coordinate whichever way round its two indices are written.
        assert_eq!(eval(&cell(&a, &b)), Ok(0.75));
        assert_eq!(eval(&cell(&b, &a)), Ok(0.75));
        let error = eval(&cell(&a, &a)).unwrap_err();
        assert!(error.starts_with("unresolved omega cell "), "{error}");
    }

    #[test]
    fn arithmetic_operators_evaluate_to_hand_computed_values_and_refuse_domain_errors() {
        let p = || Expression::Prediction;
        let sum = Expression::Add {
            args: vec![p(), num(2.0), num(-0.5)],
        };
        assert_eq!(eval_at(&sum, 1.0), Ok(2.5));
        let product = Expression::Multiply {
            args: vec![p(), num(3.0), num(-2.0)],
        };
        assert_eq!(eval_at(&product, 4.0), Ok(-24.0));
        let difference = Expression::Subtract {
            left: boxed(p()),
            right: boxed(num(10.0)),
        };
        assert_eq!(eval_at(&difference, 4.0), Ok(-6.0));
        let quotient = Expression::Divide {
            numerator: boxed(num(9.0)),
            denominator: boxed(p()),
        };
        assert_eq!(eval_at(&quotient, 4.0), Ok(2.25));
        assert_eq!(
            eval_at(&quotient, 0.0),
            Err("division by zero in reference expression evaluation".to_string())
        );
        let power = Expression::Pow {
            base: boxed(p()),
            exponent: boxed(num(3.0)),
        };
        assert_eq!(eval_at(&power, 2.0), Ok(8.0));
        assert_eq!(
            eval_at(&Expression::Negate { arg: boxed(p()) }, 2.0),
            Ok(-2.0)
        );
        assert_eq!(eval_at(&Expression::Abs { arg: boxed(p()) }, -2.5), Ok(2.5));
        let root = Expression::Sqrt { arg: boxed(p()) };
        assert_eq!(eval_at(&root, 9.0), Ok(3.0));
        assert_eq!(
            eval_at(&root, -1.0),
            Err("sqrt of negative value".to_string())
        );
        let log = Expression::Log { arg: boxed(p()) };
        assert!((eval_at(&log, 1.0).unwrap()).abs() < 1e-16);
        assert_eq!(
            eval_at(&log, 0.0),
            Err("log of non-positive value".to_string())
        );
        let exp = Expression::Exp { arg: boxed(p()) };
        assert!((eval_at(&exp, 1.0).unwrap() - std::f64::consts::E).abs() < 1e-15);
        // Anything the reference does not implement is refused by name, not evaluated as zero.
        assert_eq!(
            eval_at(&Expression::Sin { arg: boxed(p()) }, 1.0),
            Err("unsupported expression variant in reference evaluation".to_string())
        );
    }

    #[test]
    fn link_and_special_function_operators_follow_their_definitions() {
        let p = || boxed(Expression::Prediction);
        // softplus: the linear branch above 30, exp below -30, ln(1 + e^a) between.
        let softplus = Expression::Softplus { arg: p() };
        assert_eq!(eval_at(&softplus, 40.0), Ok(40.0));
        assert_eq!(eval_at(&softplus, -40.0), Ok(math::exp(-40.0f64)));
        assert!((eval_at(&softplus, 0.0).unwrap() - math::ln(2.0f64)).abs() < 1e-16);
        // expit(ln 3) = 3/4, to the one unit in the last place `ln 3`'s own rounding leaves (2^-53
        // at 3/4); logit inverts it and refuses the open interval's ends.
        let expit = Expression::Expit { arg: p() };
        assert!((eval_at(&expit, math::ln(3.0f64)).unwrap() - 0.75).abs() <= 2f64.powi(-53));
        let logit = Expression::Logit { arg: p() };
        assert!((eval_at(&logit, 0.75).unwrap() - math::ln(3.0f64)).abs() < 1e-15);
        for edge in [0.0, 1.0, -0.2, 1.5] {
            assert_eq!(
                eval_at(&logit, edge),
                Err("logit input out of bounds (0, 1)".to_string())
            );
        }
        // lgamma(5) = ln 4! = ln 24.
        let lgamma = Expression::Lgamma { arg: p() };
        assert!((eval_at(&lgamma, 5.0).unwrap() - math::ln(24.0f64)).abs() < 1e-12);
        // log1p: the series branch under 1e-4 agrees with ln(1 + a) to its truncation (a^5 / 5),
        // the direct branch is ln(1 + a); a value at or below -1 is refused.
        let log1p = Expression::Log1p { arg: p() };
        assert!((eval_at(&log1p, 1e-5).unwrap() - math::ln_1p(1e-5f64)).abs() < 1e-20);
        assert!((eval_at(&log1p, 1.0).unwrap() - math::ln(2.0f64)).abs() < 1e-16);
        assert_eq!(
            eval_at(&log1p, -1.0),
            Err("log1p of a value at or below -1".to_string())
        );
        let expm1 = Expression::Expm1 { arg: p() };
        assert!((eval_at(&expm1, 1e-5).unwrap() - math::exp_m1(1e-5f64)).abs() < 1e-20);
        assert!((eval_at(&expm1, 1.0).unwrap() - (std::f64::consts::E - 1.0)).abs() < 1e-15);
        // erf(1/2) = 0.5204998778130465.
        let erf = Expression::Erf { arg: p() };
        assert!((eval_at(&erf, 0.5).unwrap() - 0.520_499_877_813_046_5).abs() < 1e-13);
        assert!(eval_at(&erf, 0.0).unwrap().abs() < 1e-15);
        // log Phi(0) = ln 1/2; log Phi(6) = ln(1 - Q(6)) with Q(6) = 9.865876450376946e-10;
        // below -37 the reference refuses.
        let log_ndtr = Expression::LogNdtr { arg: p() };
        assert!((eval_at(&log_ndtr, 0.0).unwrap() + math::ln(2.0f64)).abs() < 1e-14);
        let upper = eval_at(&log_ndtr, 6.0).unwrap();
        assert!(
            (upper / -9.865_876_455_244e-10 - 1.0).abs() < 1e-9,
            "{upper:e}"
        );
        assert_eq!(
            eval_at(&log_ndtr, -37.0),
            Err("log_ndtr below the reference normal-CDF tail range".to_string())
        );
        // lbeta(2, 3) = ln(1!2!/4!) = -ln 12.
        let lbeta = |left: f64, right: f64| Expression::Lbeta {
            left: boxed(num(left)),
            right: boxed(num(right)),
        };
        assert!((eval_at(&lbeta(2.0, 3.0), 0.0).unwrap() + math::ln(12.0f64)).abs() < 1e-12);
        for (left, right) in [(0.0, 1.0), (1.0, -2.0)] {
            assert_eq!(
                eval_at(&lbeta(left, right), 0.0),
                Err("lbeta of a non-positive argument".to_string())
            );
        }
    }

    #[test]
    fn logsumexp_and_select_pick_the_declared_value_and_branch() {
        let lse = |args: Vec<Expression>| Expression::Logsumexp { args };
        // ln(1 + 2 + 3) = ln 6, from the arguments ln 1, ln 2, ln 3.
        let value = eval_at(
            &lse(vec![num(0.0), num(math::ln(2.0f64)), num(math::ln(3.0f64))]),
            0.0,
        );
        assert!((value.unwrap() - math::ln(6.0f64)).abs() < 1e-14);
        assert_eq!(
            eval_at(&lse(vec![]), 0.0),
            Err("logsumexp with no arguments".to_string())
        );
        assert_eq!(
            eval_at(&lse(vec![num(601.0)]), 0.0),
            Err("logsumexp argument outside the reference's naive range".to_string())
        );
        let select = |cmp, lhs: f64, rhs: f64| Expression::Select {
            smoothing: None,
            cmp,
            lhs: boxed(num(lhs)),
            rhs: boxed(num(rhs)),
            then: boxed(num(10.0)),
            otherwise: boxed(num(20.0)),
        };
        use mantra_model::SelectComparison::{Eq, Ge, Gt};
        // (comparison, lhs, rhs) -> the `then` (10) or `otherwise` (20) branch.
        for (cmp, lhs, rhs, expected) in [
            (Eq, 2.0, 2.0, 10.0),
            (Eq, 2.0, 3.0, 20.0),
            (Gt, 3.0, 2.0, 10.0),
            (Gt, 2.0, 2.0, 20.0),
            (Ge, 2.0, 2.0, 10.0),
            (Ge, 1.0, 2.0, 20.0),
        ] {
            assert_eq!(eval_at(&select(cmp, lhs, rhs), 0.0), Ok(expected));
        }
    }

    #[test]
    fn linear_algebra_outside_the_supported_shape_is_refused() {
        let node = |n: usize, entries: usize| {
            Expression::LinearAlgebra(Box::new(mantra_model::LinearAlgebra {
                function: mantra_model::LinearAlgebraFunction::Det,
                n,
                matrix: vec![num(1.0); entries],
                vector: vec![],
                index: None,
                row: None,
                col: None,
            }))
        };
        let message = "linear_algebra outside the reference's supported shape".to_string();
        assert_eq!(eval_at(&node(0, 0), 0.0), Err(message.clone()));
        assert_eq!(eval_at(&node(9, 81), 0.0), Err(message.clone()));
        assert_eq!(eval_at(&node(2, 3), 0.0), Err(message));
    }

    fn additive_nll(sigma: f64, prediction: f64, observation: f64) -> f64 {
        let variance = sigma * sigma;
        0.5 * (math::ln(2.0 * PI * variance) + (observation - prediction).powi(2) / variance)
    }

    #[test]
    fn record_nll_scores_observed_censored_and_missing_records_by_their_definitions() {
        let additive = ResidualError::Additive { sigma_add: 0.5 };
        let nll = reference_record_nll(&additive, 2.0, Some(3.0), CensoringLimits::NONE).unwrap();
        assert!((nll - additive_nll(0.5, 2.0, 3.0)).abs() < 1e-14);
        // A record with neither an observation nor a limit contributes nothing.
        assert_eq!(
            reference_record_nll(&additive, 2.0, None, CensoringLimits::NONE),
            Ok(0.0)
        );
        // Left censoring below lloq = 1: -ln Phi((1 - 2)/0.5) = -ln Phi(-2), Phi(-2) = 0.02275013194817921.
        let left = CensoringLimits::new(Some(1.0), None);
        let censored = reference_record_nll(&additive, 2.0, None, left).unwrap();
        assert!(
            (censored + math::ln(0.022_750_131_948_179_21f64)).abs() < 1e-12,
            "{censored}"
        );
        // Right and interval censoring have no built-in Gaussian branch: named, not scored as left.
        let right = CensoringLimits::new(None, Some(5.0));
        assert_eq!(
            reference_record_nll(&additive, 2.0, None, right),
            Err(
                "the built-in Gaussian reference implements only left censoring, got right"
                    .to_string()
            )
        );
        let interval = CensoringLimits::new(Some(1.0), Some(5.0));
        assert_eq!(
            reference_record_nll(&additive, 2.0, None, interval),
            Err(
                "the built-in Gaussian reference implements only left censoring, got interval"
                    .to_string()
            )
        );
        let degenerate = ResidualError::Additive { sigma_add: 0.0 };
        assert_eq!(
            reference_record_nll(&degenerate, 2.0, None, left),
            Err("residual standard deviation must be positive".to_string())
        );
    }

    #[test]
    fn lognormal_record_nll_is_the_normal_density_of_the_logs_with_the_jacobian() {
        let residual = ResidualError::LogNormal { sigma_log: 0.4 };
        let (y, prediction) = (std::f64::consts::E, math::exp(0.5f64));
        // 0.5 (ln(2 pi s^2) + (ln y - ln pred)^2 / s^2) + ln y, with ln y = 1 and ln pred = 1/2.
        let expected = 0.5 * (math::ln(2.0 * PI * 0.16) + 0.25 / 0.16) + 1.0;
        let nll = reference_record_nll(&residual, prediction, Some(y), CensoringLimits::NONE);
        assert!((nll.unwrap() - expected).abs() < 1e-14);
        for (prediction, y) in [(1.0, 0.0), (0.0, 1.0), (-1.0, 1.0)] {
            assert_eq!(
                reference_record_nll(&residual, prediction, Some(y), CensoringLimits::NONE),
                Err("lognormal observation and prediction must be positive".to_string())
            );
        }
        // Left censoring: -ln Phi((ln lloq - ln pred) / s) with lloq = 1, pred = e^0.4 -> z = -1.
        let left = CensoringLimits::new(Some(1.0), None);
        let censored = reference_record_nll(&residual, math::exp(0.4f64), None, left).unwrap();
        assert!(
            (censored + math::ln(0.158_655_253_931_457_05f64)).abs() < 1e-12,
            "{censored}"
        );
        for (prediction, limits) in [(0.0, left), (1.0, CensoringLimits::new(Some(0.0), None))] {
            assert_eq!(
                reference_record_nll(&residual, prediction, None, limits),
                Err("lognormal prediction and LLOQ must be positive".to_string())
            );
        }
    }

    fn custom_gaussian(sigma: f64) -> ResidualError {
        // nll = ln s + (y - pred)^2 / (2 s^2), with s the one declared parameter.
        let s = || Expression::Fixed { id: sid("S") };
        let residual = Expression::Subtract {
            left: boxed(Expression::Observation),
            right: boxed(Expression::Prediction),
        };
        ResidualError::Custom(Box::new(mantra_model::CompiledCustomLikelihood {
            declared_support: Default::default(),
            family: mantra_model::LikelihoodFamily::Poisson,
            expected_information: mantra_model::ExpectedInformationSupport::ClosedForm,
            bindings: None,
            mixed: None,
            observed_lag: None,
            hidden_markov: None,
            aggregate: None,
            geometric: None,
            parameter_ids: vec![sid("S")],
            parameter_values: vec![sigma],
            observed_nll: Expression::Add {
                args: vec![
                    Expression::Log { arg: boxed(s()) },
                    Expression::Divide {
                        numerator: boxed(Expression::Multiply {
                            args: vec![residual.clone(), residual],
                        }),
                        denominator: boxed(Expression::Multiply {
                            args: vec![num(2.0), s(), s()],
                        }),
                    },
                ],
            },
            censored_nll: Some(num(7.0)),
            right_censored_nll: None,
            interval_censored_nll: None,
            fisher_weight: None,
            expected_observation: None,
        }))
    }

    #[test]
    fn custom_record_nll_reads_the_slot_of_the_records_censoring_direction() {
        let custom = custom_gaussian(0.5);
        // y = 3, pred = 2, s = 1/2: ln(1/2) + 1/(2/4) = 2 - ln 2.
        let observed = reference_record_nll(&custom, 2.0, Some(3.0), CensoringLimits::NONE);
        assert!((observed.unwrap() - (2.0 - math::ln(2.0f64))).abs() < 1e-14);
        // The left slot is declared (a constant 7); the right and interval slots are not.
        let left = CensoringLimits::new(Some(1.0), None);
        assert_eq!(reference_record_nll(&custom, 2.0, None, left), Ok(7.0));
        for (limits, side) in [
            (CensoringLimits::new(None, Some(4.0)), "right"),
            (CensoringLimits::new(Some(1.0), Some(4.0)), "interval"),
        ] {
            let error = reference_record_nll(&custom, 2.0, None, limits).unwrap_err();
            assert!(
                error.contains(&format!("does not define a {side}-censored branch")),
                "{error}"
            );
        }
    }

    #[test]
    fn record_derivatives_by_differences_match_the_gaussian_closed_forms() {
        // nll(pred) = 0.5 (y - pred)^2 / s^2 + const: d1 = -(y - pred) / s^2 = -4, d2 = 1 / s^2 = 4.
        let additive = ResidualError::Additive { sigma_add: 0.5 };
        let (d1, d2) = reference_record_nll_derivatives(
            &additive,
            2.0,
            Some(3.0),
            CensoringLimits::NONE,
            1e-3,
        )
        .unwrap();
        assert!(
            (d1 + 4.0).abs() < 1e-6 && (d2 - 4.0).abs() < 1e-4,
            "{d1} {d2}"
        );
        // The 5-point stencil is exact for a quadratic up to rounding.
        let (f1, f2) = reference_custom_record_nll_derivatives(
            &custom_gaussian(0.5),
            2.0,
            Some(3.0),
            CensoringLimits::NONE,
            1e-2,
        )
        .unwrap();
        assert!(
            (f1 + 4.0).abs() < 1e-6 && (f2 - 4.0).abs() < 1e-4,
            "{f1} {f2}"
        );
        // Higher orders of a quadratic in the prediction: d3 = d4 = 0.
        let (f0, h1, h2, h3, h4) = reference_custom_higher_order_derivatives(
            &additive,
            2.0,
            Some(3.0),
            CensoringLimits::NONE,
            1e-2,
        )
        .unwrap();
        assert!((f0 - additive_nll(0.5, 2.0, 3.0)).abs() < 1e-14);
        assert!((h1 + 4.0).abs() < 1e-6 && (h2 - 4.0).abs() < 1e-4);
        assert!(h3.abs() < 1e-4 && h4.abs() < 1e-3, "{h3} {h4}");
    }

    #[test]
    fn joint_derivatives_over_prediction_and_residual_parameter_match_the_closed_form() {
        // nll = ln s + e^2 / (2 s^2), e = y - pred = 1, s = 1/2, at x = (pred, s) = (2, 1/2):
        //   d/dpred = -e / s^2 = -4,            d/ds = 1/s - e^2/s^3 = 2 - 8 = -6,
        //   d2/dpred2 = 1 / s^2 = 4,            d2/dpred ds = 2 e / s^3 = 16,
        //   d2/ds2 = -1/s^2 + 3 e^2 / s^4 = -4 + 48 = 44.
        let (value, gradient, hessian) = reference_custom_joint_derivatives(
            &custom_gaussian(0.5),
            2.0,
            Some(3.0),
            CensoringLimits::NONE,
            1e-3,
        )
        .unwrap();
        assert!((value - (2.0 - math::ln(2.0f64))).abs() < 1e-14);
        assert!((gradient[0] + 4.0).abs() < 1e-5 && (gradient[1] + 6.0).abs() < 1e-3);
        assert!((hessian[0][0] - 4.0).abs() < 1e-3, "{hessian:?}");
        assert!((hessian[0][1] - 16.0).abs() < 1e-2, "{hessian:?}");
        assert_eq!(hessian[0][1], hessian[1][0]);
        assert!((hessian[1][1] - 44.0).abs() < 0.1, "{hessian:?}");
        let error = reference_custom_joint_derivatives(
            &ResidualError::Additive { sigma_add: 0.5 },
            2.0,
            Some(3.0),
            CensoringLimits::NONE,
            1e-3,
        )
        .unwrap_err();
        assert_eq!(error, "expected Custom residual error");
    }

    #[test]
    fn analytical_derivative_oracles_equal_hand_computed_values() {
        // Poisson, lambda = 4, y = 2: nll = 4 - 2 ln 4 + ln 2, d1 = 1/2, d2 = 1/8, d3 = -1/16, d4 = 3/64.
        let (nll, d1, d2, d3, d4) = reference_poisson_analytical_derivatives(4.0, 2.0);
        assert!((nll - (4.0 - 2.0 * math::ln(4.0f64) + math::ln(2.0f64))).abs() < 1e-12);
        assert_eq!((d1, d2, d3, d4), (0.5, 0.125, -0.0625, 0.046875));
        // Negative binomial, mu = 2, alpha = 1/2 (r = 2), y = 3:
        //   nll = -ln 4! + ln 3! + ln 1! + 5 ln 2 - 3 ln 1 = 3 ln 2; d1 = -1/4;
        //   d2 = (y (1 + 2 alpha mu) - alpha mu^2) / (mu^2 (1 + alpha mu)^2) = (9 - 2) / 16 = 7/16.
        let (nll, d1, d2) = reference_negative_binomial_analytical_derivatives(2.0, 0.5, 3.0);
        assert!((nll - 3.0 * math::ln(2.0f64)).abs() < 1e-12, "{nll}");
        assert_eq!((d1, d2), (-0.25, 0.4375));
        // Bernoulli-logit at eta = 0, y = 1: p = 1/2, nll = ln 2, d1 = -1/2, d2 = 1/4, d3 = 0, d4 = -1/8.
        let (nll, d1, d2, d3, d4) = reference_bernoulli_logit_analytical_derivatives(0.0, 1.0);
        assert!((nll - math::ln(2.0f64)).abs() < 1e-15);
        assert_eq!((d1, d2, d3, d4), (-0.5, 0.25, 0.0, -0.125));
        // The softplus saturates linearly above 30 and as e^eta below -30.
        let (high, ..) = reference_bernoulli_logit_analytical_derivatives(40.0, 1.0);
        assert_eq!(high, 0.0);
        let (low, ..) = reference_bernoulli_logit_analytical_derivatives(-40.0, 0.0);
        assert_eq!(low, math::exp(-40.0f64));
        // Exponential time-to-event: observed event h t - ln h with derivatives in h; censored h t.
        let (nll, d1, d2, d3, d4) =
            reference_exponential_tte_analytical_derivatives(2.0, 3.0, false);
        assert!((nll - (6.0 - math::ln(2.0f64))).abs() < 1e-15);
        assert_eq!((d1, d2, d3, d4), (2.5, 0.25, -0.25, 0.375));
        assert_eq!(
            reference_exponential_tte_analytical_derivatives(2.0, 3.0, true),
            (6.0, 3.0, 0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn matrix_inverse_and_determinant_pivot_and_refuse_singular_or_misshapen_input() {
        // [[0, 1], [1, 0]] needs a row exchange: it is its own inverse and has determinant -1.
        let swap = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        assert_eq!(reference_matrix_inverse(&swap).unwrap(), swap);
        assert_eq!(reference_determinant(&swap), Ok(-1.0));
        // A 3x3 with a hand-computed determinant: 2 (3*5 - 0) - 1 (4*5 - 0) + 0 = 10.
        let m = vec![
            vec![2.0, 1.0, 0.0],
            vec![4.0, 3.0, 0.0],
            vec![0.0, 0.0, 5.0],
        ];
        assert!((reference_determinant(&m).unwrap() - 10.0).abs() < 1e-12);
        let inverse = reference_matrix_inverse(&m).unwrap();
        // inverse of [[2,1],[4,3]] is 1/2 [[3,-1],[-4,2]].
        assert!((inverse[0][0] - 1.5).abs() < 1e-12 && (inverse[0][1] + 0.5).abs() < 1e-12);
        assert!((inverse[1][0] + 2.0).abs() < 1e-12 && (inverse[1][1] - 1.0).abs() < 1e-12);
        assert!((inverse[2][2] - 0.2).abs() < 1e-12);
        let singular = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
        assert_eq!(
            reference_matrix_inverse(&singular),
            Err("matrix is singular or near-singular".to_string())
        );
        assert_eq!(reference_determinant(&singular), Ok(0.0));
        let ragged = vec![vec![1.0, 2.0], vec![3.0]];
        for result in [
            reference_matrix_inverse(&ragged).map(|_| ()),
            reference_matrix_inverse(&[]).map(|_| ()),
            reference_determinant(&ragged).map(|_| ()),
            reference_determinant(&[]).map(|_| ()),
        ] {
            assert_eq!(
                result,
                Err("matrix must be non-empty and square".to_string())
            );
        }
    }

    #[test]
    fn eta_prior_nll_refuses_misshapen_or_indefinite_covariances() {
        let error = reference_eta_prior_nll(&[0.1, 0.2, 0.3], &[vec![1.0, 0.0], vec![0.0, 1.0]]);
        assert_eq!(error, Err("eta and omega dimension mismatch".to_string()));
        let error = reference_eta_prior_nll(&[0.1, 0.2], &[vec![1.0, 0.0], vec![0.0]]);
        assert_eq!(error, Err("eta and omega dimension mismatch".to_string()));
        // [[1, 2], [2, 1]] has determinant -3: invertible, not a covariance.
        let error = reference_eta_prior_nll(&[0.1, 0.2], &[vec![1.0, 2.0], vec![2.0, 1.0]]);
        assert_eq!(
            error,
            Err("omega determinant must be strictly positive".to_string())
        );
        // A correlated case: eta' Omega^-1 eta with Omega = [[2, 1], [1, 2]] (inverse 1/3 [[2,-1],[-1,2]]).
        let nll = reference_eta_prior_nll(&[1.0, 2.0], &[vec![2.0, 1.0], vec![1.0, 2.0]]).unwrap();
        let quad = (2.0 * 1.0 - 2.0 * 1.0 * 2.0 + 2.0 * 4.0) / 3.0;
        assert!((nll - 0.5 * (quad + math::ln(3.0f64) + 2.0 * math::ln(2.0 * PI))).abs() < 1e-12);
    }

    #[test]
    fn hessian_vector_product_by_differences_is_exact_for_a_quadratic_and_checks_shapes() {
        // f = x0^2 + 3 x0 x1: grad = (2 x0 + 3 x1, 3 x0), H = [[2, 3], [3, 0]], H (1, 2) = (8, 3).
        let grad = |x: &[f64]| -> std::result::Result<Vec<f64>, String> {
            Ok(vec![2.0 * x[0] + 3.0 * x[1], 3.0 * x[0]])
        };
        let hvp = reference_finite_difference_hvp(&[0.7, -0.2], &[1.0, 2.0], 1e-4, &grad).unwrap();
        assert!(
            (hvp[0] - 8.0).abs() < 1e-8 && (hvp[1] - 3.0).abs() < 1e-8,
            "{hvp:?}"
        );
        // A step below 1e-8 is raised to it, so the product is still finite and exact.
        let tiny = reference_finite_difference_hvp(&[0.7, -0.2], &[1.0, 2.0], 0.0, &grad).unwrap();
        assert!((tiny[0] - 8.0).abs() < 1e-5, "{tiny:?}");
        assert_eq!(
            reference_finite_difference_hvp(&[0.7, -0.2], &[1.0], 1e-4, &grad),
            Err("dimension mismatch between point and vector".to_string())
        );
        let short = |_: &[f64]| -> std::result::Result<Vec<f64>, String> { Ok(vec![0.0]) };
        assert_eq!(
            reference_finite_difference_hvp(&[0.7, -0.2], &[1.0, 2.0], 1e-4, &short),
            Err("gradient output dimension mismatch".to_string())
        );
        let failing = |_: &[f64]| -> std::result::Result<Vec<f64>, String> { Err("boom".into()) };
        assert_eq!(
            reference_finite_difference_hvp(&[0.7, -0.2], &[1.0, 2.0], 1e-4, &failing),
            Err("boom".to_string())
        );
    }
}
