//! Clean-room independent likelihood reference functions and oracles.
//!
//! Evaluates continuous and censored (BLQ) observation likelihoods, multivariate Gaussian
//! eta priors, and their derivatives using algorithms strictly independent of `mantra-engine`
//! (e.g. adaptive numerical quadrature for normal CDF, matrix inversion via Gauss-Jordan
//! elimination, and central differences for derivatives).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use mantra_model::{
    CensoringDirection, CensoringLimits, Expression, ObservedLag, ResidualError, SemanticId,
};

/// Evaluates the standard normal probability density function:
/// phi(t) = (1 / sqrt(2 * pi)) * exp(-0.5 * t^2)
pub fn reference_standard_normal_pdf(t: f64) -> f64 {
    (-0.5 * t * t).exp() / (2.0 * PI).sqrt()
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

/// Independent Lanczos approximation for ln(Gamma(z)) for z > 0 (g=7, n=9).
#[allow(clippy::excessive_precision, clippy::needless_range_loop)]
pub fn reference_ln_gamma(z: f64) -> f64 {
    if z <= 0.0 {
        return f64::NAN;
    }
    let p = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = p[0];
    for i in 1..9 {
        x += p[i] / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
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
            Ok(a.ln())
        }
        Expression::Exp { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            Ok(a.exp())
        }
        Expression::Softplus { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            if a > 30.0 {
                Ok(a)
            } else if a < -30.0 {
                Ok(a.exp())
            } else {
                Ok((1.0 + a.exp()).ln())
            }
        }
        Expression::Expit { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            Ok(1.0 / (1.0 + (-a).exp()))
        }
        Expression::Logit { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            if a <= 0.0 || a >= 1.0 {
                return Err("logit input out of bounds (0, 1)".into());
            }
            Ok((a / (1.0 - a)).ln())
        }
        Expression::Lgamma { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            Ok(reference_ln_gamma(a))
        }
        Expression::Pow { base, exponent } => {
            let b = reference_evaluate_expression_with_lag(base, pred, obs, limits, lag, params)?;
            let e =
                reference_evaluate_expression_with_lag(exponent, pred, obs, limits, lag, params)?;
            Ok(b.powf(e))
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
                Ok((1.0 + a).ln())
            }
        }
        Expression::Expm1 { arg } => {
            let a = reference_evaluate_expression_with_lag(arg, pred, obs, limits, lag, params)?;
            if a.abs() < 1e-4 {
                Ok(a + a * a / 2.0 + a * a * a / 6.0 + a.powi(4) / 24.0)
            } else {
                Ok(a.exp() - 1.0)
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
                Ok((-normal_tail_continued_fraction(a)).ln_1p())
            } else {
                Ok(reference_normal_cdf(a).ln())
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
                sum += a.exp();
            }
            Ok(sum.ln())
        }
        Expression::Select {
            cmp,
            lhs,
            rhs,
            then,
            otherwise,
        } => {
            let l = reference_evaluate_expression_with_lag(lhs, pred, obs, limits, lag, params)?;
            let r = reference_evaluate_expression_with_lag(rhs, pred, obs, limits, lag, params)?;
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
                let diff = y.ln() - prediction.ln();
                Ok(0.5 * ((2.0 * PI * variance).ln() + diff.powi(2) / variance) + y.ln())
            }
            _ => {
                let variance = residual.variance(prediction, lag).max(1e-24);
                let diff = y - prediction;
                Ok(0.5 * ((2.0 * PI * variance).ln() + diff.powi(2) / variance))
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
                let z = (l.ln() - prediction.ln()) / sigma_log;
                let cdf = reference_normal_cdf(z).max(1e-300);
                Ok(-cdf.ln())
            }
            _ => {
                let l = limits.lloq.expect("left censoring carries lloq");
                let sd = residual.variance(prediction, lag).sqrt();
                if sd <= 0.0 {
                    return Err("residual standard deviation must be positive".into());
                }
                let z = (l - prediction) / sd;
                let cdf = reference_normal_cdf(z).max(1e-300);
                Ok(-cdf.ln())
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
    let nll = lambda - y * lambda.ln() + reference_ln_gamma(y + 1.0);
    let d1 = 1.0 - y / lambda;
    let d2 = y / lambda.powi(2);
    let d3 = -2.0 * y / lambda.powi(3);
    let d4 = 6.0 * y / lambda.powi(4);
    (nll, d1, d2, d3, d4)
}

/// Closed-form analytical oracle for Negative Binomial NLL and its exact prediction derivatives:
/// Var = mu + alpha * mu^2
/// d1 = (mu - y) / (mu * (1 + alpha * mu))
/// d2 = (y * (1 + 2 * alpha * mu) + alpha * mu^2) / (mu^2 * (1 + alpha * mu)^2)
pub fn reference_negative_binomial_analytical_derivatives(
    mu: f64,
    alpha: f64,
    y: f64,
) -> (f64, f64, f64) {
    let r = 1.0 / alpha;
    let nll = -reference_ln_gamma(y + r)
        + reference_ln_gamma(y + 1.0)
        + reference_ln_gamma(r)
        + (y + r) * (1.0 + alpha * mu).ln()
        - y * (alpha * mu).ln();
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
    let p = 1.0 / (1.0 + (-eta).exp());
    let softplus = if eta > 30.0 {
        eta
    } else if eta < -30.0 {
        eta.exp()
    } else {
        (1.0 + eta.exp()).ln()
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
            h * t - h.ln(),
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
    let log_det_2pi = det.ln() + (q as f64) * (2.0 * PI).ln();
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
        let expected = 0.5 * (10.0 / 9.0 + (0.0036_f64 * 4.0 * PI * PI).ln());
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
            let power_expected = (0.2_f64 * pred.abs().powf(1.3)).powi(2).max(1e-24);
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
        assert!((reference_ln_gamma(3.0) - 2.0_f64.ln()).abs() < 1e-12); // ln(2!) = ln(2)
        assert!((reference_ln_gamma(4.0) - 6.0_f64.ln()).abs() < 1e-12); // ln(3!) = ln(6)
        assert!((reference_ln_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-12); // ln(4!) = ln(24)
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
            family: mantra_model::LikelihoodFamily::Poisson,
            expected_information: mantra_model::ExpectedInformationSupport::ClosedForm,
            bindings: None,
            mixed: None,
            observed_lag: None,
            hidden_markov: None,
            aggregate: None,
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
            family: mantra_model::LikelihoodFamily::BernoulliLogit,
            expected_information: mantra_model::ExpectedInformationSupport::ClosedForm,
            bindings: None,
            mixed: None,
            observed_lag: None,
            hidden_markov: None,
            aggregate: None,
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
}
