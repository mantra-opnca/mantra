//! Exact samplers for the library distributions (issue #82).
//!
//! `params` are the family's parameter values in canonical order (`DistributionFamily::param_specs`),
//! already evaluated at the record's prediction. Every family is drawn from its own distribution —
//! by inversion where the quantile function is closed-form, and otherwise through the exact gamma,
//! beta, binomial and Poisson samplers of [`KeyedRng`] — never from a Gaussian stand-in.
use mantra_types::math;

use crate::rng::KeyedRng;
use mantra_model::{
    CompiledCustomLikelihood, CompiledMixedSource, DistributionFamily as F, LikelihoodFamily,
};
use mantra_types::{MantraError, ObservedLag, Result};

/// The most rejection draws a hurdle component makes before the excluded mass is judged too close
/// to one to simulate.
const MAX_HURDLE_DRAWS: usize = 100_000;

/// Draws one observation from a compiled `mixed_likelihood`: one uniform picks the component by its weight,
/// then the component is drawn (a point mass is its value; a hurdle redraws until it lands off the
/// excluded values, which is exact sampling from the renormalised distribution).
pub fn sample_mixed(
    custom: &CompiledCustomLikelihood,
    prediction: f64,
    rng: &mut KeyedRng,
) -> Result<f64> {
    let (Some(mixture), Some(weights)) = (custom.mixed.as_ref(), custom.mixed_weights(prediction))
    else {
        return Err(MantraError::Numerical(format!(
            "likelihood {} was compiled without a mixture",
            LikelihoodFamily::MixedLikelihood.name()
        )));
    };
    let u = rng.sample_uniform();
    let mut cumulative = 0.0;
    let mut chosen = mixture.components.len() - 1;
    for (index, weight) in weights.iter().enumerate() {
        cumulative += weight;
        if u < cumulative {
            chosen = index;
            break;
        }
    }
    let component = &mixture.components[chosen];
    match &component.source {
        CompiledMixedSource::PointMass(value) => Ok(*value),
        CompiledMixedSource::Distribution { family, bindings } => {
            let params: Vec<f64> = bindings
                .iter()
                .map(|binding| custom.binding_value(binding, prediction, None))
                .collect::<Result<_>>()?;
            for _ in 0..MAX_HURDLE_DRAWS {
                let draw = sample_distribution(*family, &params, rng)?;
                if !component.exclude.contains(&draw) {
                    return Ok(draw);
                }
            }
            Err(MantraError::Numerical(format!(
                "cannot simulate a hurdle over {}: the excluded values keep almost all the mass",
                family.name()
            )))
        }
    }
}

/// Draws one observation from a compiled `observed_lag_likelihood`: the record's lag selects the
/// branch (the initial one without a lag), and that library distribution is drawn at the record's
/// prediction and lag.
pub fn sample_observed_lag(
    custom: &CompiledCustomLikelihood,
    prediction: f64,
    lag: Option<ObservedLag>,
    rng: &mut KeyedRng,
) -> Result<f64> {
    let lagged = custom.observed_lag.as_ref().ok_or_else(|| {
        MantraError::Numerical(format!(
            "likelihood {} was compiled without lag branches",
            LikelihoodFamily::ObservedLagLikelihood.name()
        ))
    })?;
    let branch = lagged.branch_for(lag)?;
    let params: Vec<f64> = branch
        .bindings
        .iter()
        .map(|binding| custom.binding_value(binding, prediction, lag))
        .collect::<Result<_>>()?;
    sample_distribution(branch.family, &params, rng)
}

/// Draws one observation from `family(params)`.
pub fn sample_distribution(family: F, params: &[f64], rng: &mut KeyedRng) -> Result<f64> {
    let pi = std::f64::consts::PI;
    let bad = |what: &str| {
        Err(MantraError::Numerical(format!(
            "cannot simulate {}: {what}",
            family.name()
        )))
    };
    let draw = match family {
        F::Normal => params[0] + params[1] * rng.sample_standard_normal(),
        F::StudentT => {
            let (nu, mu, sigma) = (params[0], params[1], params[2]);
            let chi_square = 2.0 * rng.sample_gamma(nu / 2.0);
            mu + sigma * rng.sample_standard_normal() / (chi_square / nu).sqrt()
        }
        F::Cauchy => params[0] + params[1] * math::tan(pi * (rng.sample_uniform() - 0.5)),
        F::DoubleExponential => {
            let u = rng.sample_uniform() - 0.5;
            params[0] - params[1] * u.signum() * math::ln(1.0 - 2.0 * u.abs())
        }
        F::Logistic => {
            let u = rng.sample_uniform();
            params[0] + params[1] * math::ln(u / (1.0 - u))
        }
        F::Gumbel => params[0] - params[1] * math::ln(-math::ln(rng.sample_uniform())),
        F::SkewNormal => {
            // Azzalini: Z = delta |U0| + sqrt(1 - delta^2) V with delta = alpha / sqrt(1 + alpha^2).
            let (xi, omega, alpha) = (params[0], params[1], params[2]);
            let delta = alpha / (1.0 + alpha * alpha).sqrt();
            let u0 = rng.sample_standard_normal().abs();
            let v = rng.sample_standard_normal();
            xi + omega * (delta * u0 + (1.0 - delta * delta).sqrt() * v)
        }
        F::Lognormal => math::exp(params[0] + params[1] * rng.sample_standard_normal()),
        F::Gamma => rng.sample_gamma(params[0]) / params[1],
        F::GammaMean => rng.sample_gamma(params[1]) * params[0] / params[1],
        F::InvGamma => params[1] / rng.sample_gamma(params[0]),
        F::ChiSquare => 2.0 * rng.sample_gamma(params[0] / 2.0),
        F::Exponential => rng.sample_standard_exponential() / params[0],
        F::Weibull => params[1] * math::powf(rng.sample_standard_exponential(), 1.0 / params[0]),
        // Inverse-CDF on `S(t) = exp(-E)` with `E ~ Exp(1)`: `lambda t^k = E`.
        F::WeibullPh => math::powf(
            rng.sample_standard_exponential() / params[0],
            1.0 / params[1],
        ),
        // `lambda (e^(gamma t) - 1) / gamma = E`.
        F::Gompertz => {
            math::ln_1p(params[1] * rng.sample_standard_exponential() / params[0]) / params[1]
        }
        // `F^-1(u) = alpha (u / (1 - u))^(1 / beta)`.
        F::LogLogistic => {
            let u = rng.sample_uniform();
            params[0] * math::exp((math::ln(u) - math::ln_1p(-u)) / params[1])
        }
        F::Frechet => params[1] * math::powf(rng.sample_standard_exponential(), -1.0 / params[0]),
        F::Rayleigh => params[0] * (2.0 * rng.sample_standard_exponential()).sqrt(),
        F::Pareto => params[0] * math::powf(rng.sample_uniform(), -1.0 / params[1]),
        F::Beta => rng.sample_beta(params[0], params[1]),
        F::BetaProportion => {
            let (mu, kappa) = (params[0], params[1]);
            rng.sample_beta(mu * kappa, (1.0 - mu) * kappa)
        }
        F::Poisson => rng.sample_poisson(params[0]) as f64,
        F::NegBinomial2 => rng.sample_negative_binomial(params[0], 1.0 / params[1]) as f64,
        F::Binomial => rng.sample_binomial(params[0] as u64, params[1]) as f64,
        F::Bernoulli => f64::from(rng.sample_uniform() < params[0]),
        F::BetaBinomial => {
            let theta = rng.sample_beta(params[1], params[2]);
            rng.sample_binomial(params[0] as u64, theta) as f64
        }
        F::Geometric => {
            // Failures before the first success: floor(ln U / ln(1 - p)).
            (math::ln(rng.sample_uniform()) / math::ln(1.0 - params[0])).floor()
        }
        F::ShiftedBinomial => 1.0 + rng.sample_binomial(params[0] as u64, params[1]) as f64,
        F::DiscreteUniform => {
            let (lower, upper) = (params[0], params[1]);
            lower + (rng.sample_uniform() * (upper - lower + 1.0)).floor()
        }
        F::OrderedLogistic => {
            // Latent logistic variable: category = 1 + #{cutpoints below eta + logistic noise}.
            let u = rng.sample_uniform();
            let latent = params[0] + math::ln(u / (1.0 - u));
            let mut cutpoint = params[1];
            let mut category = 1.0;
            let mut next = 2;
            while latent > cutpoint {
                category += 1.0;
                match params.get(next) {
                    Some(increment) => {
                        cutpoint += increment;
                        next += 1;
                    }
                    None => break,
                }
            }
            category
        }
    };
    if draw.is_finite() {
        Ok(draw)
    } else {
        bad("the parameters produced a non-finite draw")
    }
}
