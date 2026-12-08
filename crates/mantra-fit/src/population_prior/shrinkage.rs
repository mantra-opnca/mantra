//! Grouped shrinkage priors over regression coefficients (issue #379,
//! `docs/bayesian-covariate-search.md`): the regularized horseshoe (Piironen and Vehtari 2017) and
//! the Bayesian group LASSO (Park and Casella 2008; Kyung, Gill, Ghosh and Casella 2010), each
//! written once and read by the population-prior factors, the posterior samplers and PostRe's
//! sampled references.
//!
//! Both are scale mixtures of normals. With `u_k` the declared unit of coefficient `k` and `g(k)`
//! its group,
//!
//! ```text
//! beta_k | a ~ N(0, (s_g(a) / u_k)^2),
//! ```
//!
//! where `a` are the prior's own hyperparameters, sampled with the coefficients and carried on
//! log scales (each with its Jacobian, so `a` ranges over the reals):
//!
//! - **regularized horseshoe**: `a = [(ln tau), (ln lambda_1..G), (ln c^2)]`,
//!   `s_g = tau lambda_g c / sqrt(c^2 + tau^2 lambda_g^2)`. The global scale `tau` and the local
//!   scales `lambda_g` each take a declared [`ScaleDistribution`]: the horseshoe proper is
//!   `tau ~ C+(0, tau_0)`, `lambda_g ~ C+(0, 1)`; a half-Student-t, half-normal or exponential
//!   law gives lighter tails, and a `fixed` scale is a constant that adds no hyperparameter
//!   (fixed local scales under a sampled global one are a hierarchical ridge, a Gaussian prior
//!   on the coefficients). The slab `c` is a declared constant, or
//!   `c^2 ~ InvGamma(nu/2, nu s^2/2)` (a Student-t slab of `nu` degrees of freedom and scale
//!   `s`). One local scale per group: no group-size scaling is applied.
//! - **Bayesian group LASSO**: `a = [ln tau_1^2..tau_G^2, (ln lambda^2)]`,
//!   `tau_g^2 ~ Gamma((m_g + 1)/2, rate (w_g lambda)^2 / 2)`, `s_g = tau_g`, whose marginal over
//!   `tau_g^2` is the normalized group prior
//!   `p(beta_g) = C_m (w_g lambda)^m_g exp(-w_g lambda ||u_g beta_g||)` (the multivariate Laplace);
//!   `lambda` is a declared constant, or `lambda^2 ~ Gamma(shape, rate)`. `w_g` is the group's
//!   weight, the root of its size unless declared.
//!
//! Neither has a mode a fit could report: the horseshoe's density is unbounded at zero and both
//! are densities of the coefficients *and* their scales. They are read by samplers only.

use mantra_engine::rng::KeyedRng;
use mantra_model::special::ln_gamma;
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// `ln(2 pi) / 2`.
const HALF_LN_TWO_PI: f64 = 0.5 * 1.837_877_066_409_345_5;

/// A group of coefficients shrunk, or penalized, together: the one declaration the Bayesian
/// shrinkage factors and the penalized group LASSO (`GroupLassoRequest`, issue #368) share.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoefficientGroup {
    pub id: String,
    /// Real-domain fixed effects (their chart coordinate is their value).
    pub parameters: Vec<String>,
    /// The group's weight; omitted, the root of its size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

/// The law of a positive scale (the horseshoe's `tau` or `lambda_g`), declared, never defaulted.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScaleDistribution {
    /// `C+(0, scale)`: the horseshoe's own.
    HalfCauchy { scale: f64 },
    /// A Student-t of `df` degrees of freedom and scale `scale`, folded at zero.
    HalfStudentT { df: f64, scale: f64 },
    /// `N(0, scale^2)` folded at zero.
    HalfNormal { scale: f64 },
    /// `Exponential(rate)`.
    Exponential { rate: f64 },
    /// `ln x ~ N(mu, sigma^2)`.
    Lognormal { mu: f64, sigma: f64 },
    /// `Gamma(shape, rate)`.
    Gamma { shape: f64, rate: f64 },
    /// `InvGamma(shape, scale)`: `1 / x ~ Gamma(shape, rate = scale)`.
    InverseGamma { shape: f64, scale: f64 },
    /// The constant `value`: no hyperparameter is sampled.
    Fixed { value: f64 },
}

impl ScaleDistribution {
    pub fn validate(&self, what: &str) -> Result<()> {
        match *self {
            Self::HalfCauchy { scale } | Self::HalfNormal { scale } => {
                positive(&format!("{what}'s scale"), scale)
            }
            Self::HalfStudentT { df, scale } => {
                positive(&format!("{what}'s df"), df)?;
                positive(&format!("{what}'s scale"), scale)
            }
            Self::Exponential { rate } => positive(&format!("{what}'s rate"), rate),
            Self::Lognormal { mu, sigma } => {
                if !mu.is_finite() {
                    return Err(invalid(format!("{what}'s mu must be finite, got {mu}")));
                }
                positive(&format!("{what}'s sigma"), sigma)
            }
            Self::Gamma { shape, rate } => {
                positive(&format!("{what}'s shape"), shape)?;
                positive(&format!("{what}'s rate"), rate)
            }
            Self::InverseGamma { shape, scale } => {
                positive(&format!("{what}'s shape"), shape)?;
                positive(&format!("{what}'s scale"), scale)
            }
            Self::Fixed { value } => positive(&format!("{what}'s value"), value),
        }
    }

    /// Whether the scale is sampled.
    pub fn sampled(&self) -> bool {
        !matches!(self, Self::Fixed { .. })
    }

    /// `-ln p(u)` of `u = ln x` (normalized, the Jacobian `x` included) and its derivative.
    /// A fixed scale has no density.
    pub fn nll_of_log(&self, u: f64) -> (f64, f64) {
        let x = math::exp(u);
        match *self {
            Self::HalfCauchy { scale } => {
                let (log, d) = log_half_cauchy_of_log(u, scale);
                (-log - math::ln(2.0 / (std::f64::consts::PI * scale)), -d)
            }
            Self::HalfStudentT { df, scale } => {
                let r = x * x / (df * scale * scale);
                (
                    -std::f64::consts::LN_2 - ln_gamma(0.5 * (df + 1.0))
                        + ln_gamma(0.5 * df)
                        + 0.5 * math::ln(df * std::f64::consts::PI)
                        + math::ln(scale)
                        + 0.5 * (df + 1.0) * math::ln_1p(r)
                        - u,
                    (df + 1.0) * r / (1.0 + r) - 1.0,
                )
            }
            Self::HalfNormal { scale } => {
                let r = x * x / (scale * scale);
                (
                    -0.5 * math::ln(2.0 / std::f64::consts::PI) + math::ln(scale) + 0.5 * r - u,
                    r - 1.0,
                )
            }
            Self::Exponential { rate } => (-math::ln(rate) + rate * x - u, rate * x - 1.0),
            Self::Lognormal { mu, sigma } => {
                let z = (u - mu) / sigma;
                (0.5 * z * z + math::ln(sigma) + HALF_LN_TWO_PI, z / sigma)
            }
            Self::Gamma { shape, rate } => (
                -shape * math::ln(rate) + ln_gamma(shape) - shape * u + rate * x,
                rate * x - shape,
            ),
            Self::InverseGamma { shape, scale } => (
                -shape * math::ln(scale) + ln_gamma(shape) + shape * u + scale / x,
                shape - scale / x,
            ),
            Self::Fixed { .. } => (0.0, 0.0),
        }
    }

    /// A central value of the scale: the half-Cauchy's median (its `scale`), the half-Student-t's
    /// and half-normal's `scale`, the exponential's and gamma's mean, the lognormal's median, the
    /// inverse gamma's `scale / (shape + 1)` (its mode), a fixed scale's value.
    pub fn reference(&self) -> f64 {
        match *self {
            Self::HalfCauchy { scale }
            | Self::HalfStudentT { scale, .. }
            | Self::HalfNormal { scale } => scale,
            Self::Exponential { rate } => 1.0 / rate,
            Self::Lognormal { mu, .. } => math::exp(mu),
            Self::Gamma { shape, rate } => shape / rate,
            Self::InverseGamma { shape, scale } => scale / (shape + 1.0),
            Self::Fixed { value } => value,
        }
    }

    /// One exact draw.
    pub fn draw(&self, rng: &mut KeyedRng) -> f64 {
        match *self {
            Self::HalfCauchy { scale } => {
                scale * math::tan(0.5 * std::f64::consts::PI * rng.sample_uniform())
            }
            Self::HalfStudentT { df, scale } => {
                let chi_square = 2.0 * rng.sample_gamma(0.5 * df);
                scale * rng.sample_standard_normal().abs() / (chi_square / df).sqrt()
            }
            Self::HalfNormal { scale } => scale * rng.sample_standard_normal().abs(),
            Self::Exponential { rate } => rng.sample_standard_exponential() / rate,
            Self::Lognormal { mu, sigma } => math::exp(mu + sigma * rng.sample_standard_normal()),
            Self::Gamma { shape, rate } => rng.sample_gamma(shape) / rate,
            Self::InverseGamma { shape, scale } => scale / rng.sample_gamma(shape),
            Self::Fixed { value } => value,
        }
    }
}

/// The regularized horseshoe's slab.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum HorseshoeSlab {
    /// `c = scale`, a constant.
    Fixed { scale: f64 },
    /// `c^2 ~ InvGamma(df / 2, df scale^2 / 2)`: a Student-t slab, `c^2` sampled.
    StudentT { df: f64, scale: f64 },
}

/// The Bayesian group LASSO's rate `lambda`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LassoRate {
    /// `lambda` itself, a constant.
    Fixed { lambda: f64 },
    /// `lambda^2 ~ Gamma(shape, rate)`, sampled: the conjugate law, drawn exactly by the
    /// Metropolis-within-Gibbs sampler.
    Gamma { shape: f64, rate: f64 },
    /// Any declared law of `lambda` itself, sampled (walked by Metropolis-within-Gibbs).
    Prior { distribution: ScaleDistribution },
}

/// Which prior, with its declared constants: the declaration a population-prior factor carries
/// beside its groups, and the one PostRe's sampled references read.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ShrinkageFamily {
    RegularizedHorseshoe {
        global: ScaleDistribution,
        local: ScaleDistribution,
        slab: HorseshoeSlab,
    },
    BayesianGroupLasso {
        rate: LassoRate,
    },
}

impl ShrinkageFamily {
    pub fn name(&self) -> &'static str {
        match self {
            Self::RegularizedHorseshoe { .. } => "regularized_horseshoe",
            Self::BayesianGroupLasso { .. } => "bayesian_group_lasso",
        }
    }
}

/// A shrinkage prior over `p` coefficients in `G` groups.
#[derive(Debug, Clone, PartialEq)]
pub struct ShrinkagePrior {
    family: ShrinkageFamily,
    /// Each coefficient's group, `0..G`.
    group_of: Vec<usize>,
    /// Each coefficient's unit `u_k`.
    units: Vec<f64>,
    /// Each group's size `m_g`.
    sizes: Vec<usize>,
    /// Each group's weight `w_g` (the group LASSO's; the horseshoe reads none).
    weights: Vec<f64>,
}

/// Each group's scale `s_g(a)` and its logarithm's derivatives in the hyperparameters.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupScales {
    pub scale: Vec<f64>,
    /// Per group, `(index into a, d ln s_g / d a_index)` for every hyperparameter it reads.
    pub log_derivatives: Vec<Vec<(usize, f64)>>,
}

/// The centred density `-ln p(beta, a)` and its gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct CentredTerm {
    pub value: f64,
    pub gradient_coefficients: Vec<f64>,
    pub gradient_auxiliary: Vec<f64>,
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(format!("shrinkage prior: {message}"))
}

fn positive(name: &str, value: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

impl HorseshoeSlab {
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Fixed { scale } => positive("the slab's scale", scale),
            Self::StudentT { df, scale } => {
                positive("the slab's df", df)?;
                positive("the slab's scale", scale)
            }
        }
    }
}

impl LassoRate {
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Fixed { lambda } => positive("lambda", lambda),
            Self::Gamma { shape, rate } => {
                positive("the rate hyperprior's shape", shape)?;
                positive("the rate hyperprior's rate", rate)
            }
            Self::Prior { distribution } => {
                if !distribution.sampled() {
                    return Err(invalid(
                        "a fixed lambda is declared as `{\"kind\": \"fixed\", \"lambda\": ...}`"
                            .into(),
                    ));
                }
                distribution.validate("lambda")
            }
        }
    }

    /// Whether `lambda` is sampled.
    pub fn sampled(&self) -> bool {
        !matches!(self, Self::Fixed { .. })
    }

    /// A central value of `lambda^2`.
    fn reference_squared(&self) -> f64 {
        match *self {
            Self::Fixed { lambda } => lambda * lambda,
            Self::Gamma { shape, rate } => shape / rate,
            Self::Prior { distribution } => distribution.reference() * distribution.reference(),
        }
    }
}

/// `ln p(u)` of `u = ln x` for `x ~ C+(0, s)`, and its derivative, up to the constant
/// `ln(2 / (pi s))`.
pub fn log_half_cauchy_of_log(u: f64, s: f64) -> (f64, f64) {
    let r = math::exp(2.0 * u) / (s * s);
    (u - math::ln_1p(r), 1.0 - 2.0 * r / (1.0 + r))
}

/// The regularized horseshoe's group scale `tau lambda~` and `w = c^2 / (c^2 + tau^2 lambda^2)`.
pub fn horseshoe_scale(tau: f64, lambda: f64, c2: f64) -> (f64, f64) {
    let t2l2 = tau * tau * lambda * lambda;
    (tau * lambda * (c2 / (c2 + t2l2)).sqrt(), c2 / (c2 + t2l2))
}

impl ShrinkagePrior {
    /// A prior over coefficients whose groups are `group_of` (each `0..G`, every group present),
    /// in units `units`, with group weights `weights` (`None`: the root of each group's size).
    pub fn new(
        family: ShrinkageFamily,
        group_of: Vec<usize>,
        units: Vec<f64>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self> {
        if group_of.is_empty() {
            return Err(invalid("a prior covers at least one coefficient".into()));
        }
        if units.len() != group_of.len() {
            return Err(invalid(format!(
                "{} units for {} coefficients",
                units.len(),
                group_of.len()
            )));
        }
        for &unit in &units {
            positive("a coefficient's unit", unit)?;
        }
        let groups = group_of.iter().max().map_or(0, |g| g + 1);
        let mut sizes = vec![0usize; groups];
        for &g in &group_of {
            sizes[g] += 1;
        }
        if let Some(empty) = sizes.iter().position(|&m| m == 0) {
            return Err(invalid(format!("group {empty} has no coefficient")));
        }
        let weights = match weights {
            Some(weights) => {
                if weights.len() != groups {
                    return Err(invalid(format!(
                        "{} weights for {groups} groups",
                        weights.len()
                    )));
                }
                for &weight in &weights {
                    positive("a group's weight", weight)?;
                }
                weights
            }
            None => sizes.iter().map(|&m| (m as f64).sqrt()).collect(),
        };
        match family {
            ShrinkageFamily::RegularizedHorseshoe {
                global,
                local,
                slab,
            } => {
                global.validate("the global scale")?;
                local.validate("the local scale")?;
                slab.validate()?;
            }
            ShrinkageFamily::BayesianGroupLasso { rate } => rate.validate()?,
        }
        Ok(Self {
            family,
            group_of,
            units,
            sizes,
            weights,
        })
    }

    pub fn family(&self) -> &ShrinkageFamily {
        &self.family
    }

    /// The number of coefficients.
    pub fn coefficients(&self) -> usize {
        self.group_of.len()
    }

    /// The number of groups.
    pub fn groups(&self) -> usize {
        self.sizes.len()
    }

    pub fn group_of(&self) -> &[usize] {
        &self.group_of
    }

    pub fn units(&self) -> &[f64] {
        &self.units
    }

    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The number of hyperparameters `a`.
    pub fn auxiliary_dimension(&self) -> usize {
        let groups = self.groups();
        match self.family {
            ShrinkageFamily::RegularizedHorseshoe { .. } => {
                let layout = self.horseshoe_layout();
                layout
                    .slab
                    .unwrap_or(layout.local.map_or(layout.local_start, |l| l + groups))
                    + usize::from(layout.slab.is_some())
            }
            ShrinkageFamily::BayesianGroupLasso { rate } => groups + usize::from(rate.sampled()),
        }
    }

    /// The hyperparameters' labels, the groups named by `groups`.
    pub fn auxiliary_labels(&self, groups: &[String]) -> Vec<String> {
        match self.family {
            ShrinkageFamily::RegularizedHorseshoe { .. } => {
                let layout = self.horseshoe_layout();
                let mut labels = Vec::new();
                if layout.global.is_some() {
                    labels.push("ln_tau".to_string());
                }
                if layout.local.is_some() {
                    labels.extend(groups.iter().map(|g| format!("ln_lambda[{g}]")));
                }
                if layout.slab.is_some() {
                    labels.push("ln_slab_c2".into());
                }
                labels
            }
            ShrinkageFamily::BayesianGroupLasso { rate } => {
                let mut labels: Vec<String> =
                    groups.iter().map(|g| format!("ln_tau2[{g}]")).collect();
                if rate.sampled() {
                    labels.push("ln_lambda2".into());
                }
                labels
            }
        }
    }

    fn check(&self, a: &[f64]) -> Result<()> {
        if a.len() != self.auxiliary_dimension() {
            return Err(invalid(format!(
                "{} hyperparameters where {} were expected",
                a.len(),
                self.auxiliary_dimension()
            )));
        }
        Ok(())
    }

    /// Where the horseshoe's sampled scales sit in `a`: `ln tau`, the first `ln lambda_g`, and
    /// `ln c^2`, each absent where its scale is a constant.
    fn horseshoe_layout(&self) -> HorseshoeLayout {
        let ShrinkageFamily::RegularizedHorseshoe {
            global,
            local,
            slab,
        } = self.family
        else {
            unreachable!("a horseshoe's layout is asked of a horseshoe")
        };
        let mut next = 0;
        let global = global.sampled().then(|| {
            next += 1;
            0
        });
        let local_start = next;
        let local = local.sampled().then(|| {
            next += self.groups();
            local_start
        });
        let slab = matches!(slab, HorseshoeSlab::StudentT { .. }).then_some(next);
        HorseshoeLayout {
            global,
            local,
            local_start,
            slab,
        }
    }

    /// The group LASSO's `(lambda^2, index of ln lambda^2 in a)`.
    fn lasso_rate(&self, rate: LassoRate, a: &[f64]) -> (f64, Option<usize>) {
        match rate {
            LassoRate::Fixed { lambda } => (lambda * lambda, None),
            LassoRate::Gamma { .. } | LassoRate::Prior { .. } => {
                let index = self.groups();
                (math::exp(a[index]), Some(index))
            }
        }
    }

    /// Each group's scale at `a`.
    pub fn scales(&self, a: &[f64]) -> Result<GroupScales> {
        self.check(a)?;
        let groups = self.groups();
        let mut scale = Vec::with_capacity(groups);
        let mut log_derivatives = Vec::with_capacity(groups);
        match self.family {
            ShrinkageFamily::RegularizedHorseshoe {
                global,
                local,
                slab,
            } => {
                let layout = self.horseshoe_layout();
                let tau = layout
                    .global
                    .map_or(global.reference(), |index| math::exp(a[index]));
                let c2 = match (slab, layout.slab) {
                    (_, Some(index)) => math::exp(a[index]),
                    (HorseshoeSlab::Fixed { scale }, None) => scale * scale,
                    (HorseshoeSlab::StudentT { .. }, None) => unreachable!("a sampled slab"),
                };
                for g in 0..groups {
                    let lambda = layout
                        .local
                        .map_or(local.reference(), |start| math::exp(a[start + g]));
                    let (s, w) = horseshoe_scale(tau, lambda, c2);
                    scale.push(s);
                    let mut derivatives = Vec::new();
                    if let Some(index) = layout.global {
                        derivatives.push((index, w));
                    }
                    if let Some(start) = layout.local {
                        derivatives.push((start + g, w));
                    }
                    if let Some(index) = layout.slab {
                        derivatives.push((index, 0.5 * (1.0 - w)));
                    }
                    log_derivatives.push(derivatives);
                }
            }
            ShrinkageFamily::BayesianGroupLasso { .. } => {
                for (g, value) in a.iter().enumerate().take(groups) {
                    scale.push(math::exp(0.5 * value));
                    log_derivatives.push(vec![(g, 0.5)]);
                }
            }
        }
        Ok(GroupScales {
            scale,
            log_derivatives,
        })
    }

    /// Each coefficient's prior standard deviation `s_g / u_k` at `a`.
    pub fn standard_deviations(&self, a: &[f64]) -> Result<Vec<f64>> {
        let scales = self.scales(a)?;
        Ok(self
            .group_of
            .iter()
            .zip(&self.units)
            .map(|(&g, u)| scales.scale[g] / u)
            .collect())
    }

    /// `-ln p(a)` on the log scales (each hyperparameter's Jacobian included, normalized) and its
    /// gradient.
    pub fn hyper(&self, a: &[f64]) -> Result<(f64, Vec<f64>)> {
        self.check(a)?;
        let groups = self.groups();
        let mut value = 0.0;
        let mut gradient = vec![0.0; a.len()];
        match self.family {
            ShrinkageFamily::RegularizedHorseshoe {
                global,
                local,
                slab,
            } => {
                let layout = self.horseshoe_layout();
                if let Some(index) = layout.global {
                    let (nll, d) = global.nll_of_log(a[index]);
                    value += nll;
                    gradient[index] += d;
                }
                if let Some(start) = layout.local {
                    for g in 0..groups {
                        let (nll, d) = local.nll_of_log(a[start + g]);
                        value += nll;
                        gradient[start + g] += d;
                    }
                }
                if let (HorseshoeSlab::StudentT { df, scale }, Some(index)) = (slab, layout.slab) {
                    // v = ln c^2, c^2 ~ InvGamma(alpha, beta): alpha v + beta exp(-v) + const.
                    let v = a[index];
                    let alpha = 0.5 * df;
                    let beta = 0.5 * df * scale * scale;
                    let inverse = beta * math::exp(-v);
                    value += alpha * v + inverse - alpha * math::ln(beta) + ln_gamma(alpha);
                    gradient[index] += alpha - inverse;
                }
            }
            ShrinkageFamily::BayesianGroupLasso { rate } => {
                let (lambda2, rate_index) = self.lasso_rate(rate, a);
                for g in 0..groups {
                    // t = ln tau_g^2, tau_g^2 ~ Gamma(k, rate r): -k ln r + lnGamma(k) - k t + r e^t.
                    let k = 0.5 * (self.sizes[g] as f64 + 1.0);
                    let r = 0.5 * self.weights[g] * self.weights[g] * lambda2;
                    let through = r * math::exp(a[g]);
                    value += -k * math::ln(r) + ln_gamma(k) - k * a[g] + through;
                    gradient[g] += through - k;
                    if let Some(index) = rate_index {
                        gradient[index] += through - k;
                    }
                }
                if let (LassoRate::Prior { distribution }, Some(index)) = (rate, rate_index) {
                    // v = ln lambda^2 = 2 ln lambda: the density of ln lambda, halved.
                    let (nll, d) = distribution.nll_of_log(0.5 * a[index]);
                    value += nll + std::f64::consts::LN_2;
                    gradient[index] += 0.5 * d;
                }
                if let (LassoRate::Gamma { shape, rate }, Some(index)) = (rate, rate_index) {
                    let through = rate * lambda2;
                    value += -shape * math::ln(rate) + ln_gamma(shape) - shape * a[index] + through;
                    gradient[index] += through - shape;
                }
            }
        }
        Ok((value, gradient))
    }

    /// The centred density `-ln p(beta | a) - ln p(a)` (normalized) with its gradients: what a
    /// sampler stepping in the coefficients themselves reads.
    pub fn centred(&self, beta: &[f64], a: &[f64]) -> Result<CentredTerm> {
        if beta.len() != self.coefficients() {
            return Err(invalid(format!(
                "{} coefficients where {} were expected",
                beta.len(),
                self.coefficients()
            )));
        }
        let scales = self.scales(a)?;
        let (hyper, mut gradient_auxiliary) = self.hyper(a)?;
        let mut value = hyper;
        let mut gradient_coefficients = Vec::with_capacity(beta.len());
        for (k, &b) in beta.iter().enumerate() {
            let g = self.group_of[k];
            let sd = scales.scale[g] / self.units[k];
            let z = b / sd;
            value += 0.5 * z * z + math::ln(sd) + HALF_LN_TWO_PI;
            gradient_coefficients.push(z / sd);
            for &(index, derivative) in &scales.log_derivatives[g] {
                gradient_auxiliary[index] += (1.0 - z * z) * derivative;
            }
        }
        Ok(CentredTerm {
            value,
            gradient_coefficients,
            gradient_auxiliary,
        })
    }

    /// The hyperparameters a start or a report reads the prior at when it has none of its own:
    /// the horseshoe's scales at their central values ([`ScaleDistribution::reference`], `c = s`),
    /// the group LASSO's at their means.
    pub fn reference_auxiliary(&self) -> Vec<f64> {
        let groups = self.groups();
        match self.family {
            ShrinkageFamily::RegularizedHorseshoe {
                global,
                local,
                slab,
            } => {
                let mut a = Vec::new();
                if global.sampled() {
                    a.push(math::ln(global.reference()));
                }
                if local.sampled() {
                    a.extend(std::iter::repeat_n(math::ln(local.reference()), groups));
                }
                if let HorseshoeSlab::StudentT { scale, .. } = slab {
                    a.push(2.0 * math::ln(scale));
                }
                a
            }
            ShrinkageFamily::BayesianGroupLasso { rate } => {
                let lambda2 = rate.reference_squared();
                let mut a: Vec<f64> = (0..groups)
                    .map(|g| {
                        let k = 0.5 * (self.sizes[g] as f64 + 1.0);
                        let r = 0.5 * self.weights[g] * self.weights[g] * lambda2;
                        math::ln(k / r)
                    })
                    .collect();
                if rate.sampled() {
                    a.push(math::ln(lambda2));
                }
                a
            }
        }
    }

    /// One exact draw of `(beta, a)` from the prior.
    pub fn draw(&self, rng: &mut KeyedRng) -> Result<(Vec<f64>, Vec<f64>)> {
        let groups = self.groups();
        let a = match self.family {
            ShrinkageFamily::RegularizedHorseshoe {
                global,
                local,
                slab,
            } => {
                let mut a = Vec::new();
                if global.sampled() {
                    a.push(math::ln(global.draw(rng)));
                }
                if local.sampled() {
                    for _ in 0..groups {
                        a.push(math::ln(local.draw(rng)));
                    }
                }
                if let HorseshoeSlab::StudentT { df, scale } = slab {
                    let beta = 0.5 * df * scale * scale;
                    a.push(math::ln(beta / rng.sample_gamma(0.5 * df)));
                }
                a
            }
            ShrinkageFamily::BayesianGroupLasso { rate } => {
                let lambda2 = match rate {
                    LassoRate::Fixed { lambda } => lambda * lambda,
                    LassoRate::Gamma { shape, rate } => rng.sample_gamma(shape) / rate,
                    LassoRate::Prior { distribution } => {
                        let lambda = distribution.draw(rng);
                        lambda * lambda
                    }
                };
                let mut a: Vec<f64> = (0..groups)
                    .map(|g| {
                        let k = 0.5 * (self.sizes[g] as f64 + 1.0);
                        let r = 0.5 * self.weights[g] * self.weights[g] * lambda2;
                        math::ln(rng.sample_gamma(k) / r)
                    })
                    .collect();
                if rate.sampled() {
                    a.push(math::ln(lambda2));
                }
                a
            }
        };
        if a.iter().any(|value| !value.is_finite()) {
            return Err(MantraError::Numerical(
                "shrinkage prior: a drawn scale is not finite on its log scale".into(),
            ));
        }
        let sd = self.standard_deviations(&a)?;
        let beta = sd
            .iter()
            .map(|sd| sd * rng.sample_standard_normal())
            .collect();
        Ok((beta, a))
    }

    /// The hyperparameters after every exact draw their conditionals given the coefficients have,
    /// and the indices left for a sampler to walk: the group LASSO's `1 / tau_g^2` is inverse
    /// Gaussian with mean `w_g lambda / ||u_g beta_g||` and shape `(w_g lambda)^2`, and its
    /// `lambda^2` gamma under the conjugate `gamma` hyperprior (Kyung et al. 2010), walked under
    /// any other; every horseshoe hyperparameter is walked.
    pub fn conditional_auxiliary(
        &self,
        beta: &[f64],
        a: &[f64],
        rng: &mut KeyedRng,
    ) -> Result<(Vec<f64>, Vec<usize>)> {
        self.check(a)?;
        let ShrinkageFamily::BayesianGroupLasso { rate } = self.family else {
            return Ok((a.to_vec(), (0..a.len()).collect()));
        };
        let groups = self.groups();
        let (lambda2, rate_index) = self.lasso_rate(rate, a);
        let mut norms2 = vec![0.0; groups];
        for (k, &b) in beta.iter().enumerate() {
            let scaled = self.units[k] * b;
            norms2[self.group_of[k]] += scaled * scaled;
        }
        let mut next = a.to_vec();
        let mut weighted = 0.0;
        let mut shapes = 0.0;
        for g in 0..groups {
            let shape = self.weights[g] * self.weights[g] * lambda2;
            let norm = norms2[g].sqrt();
            let tau2 = if norm > f64::MIN_POSITIVE.sqrt() {
                let mean = shape.sqrt() / norm;
                1.0 / sample_inverse_gaussian(mean, shape, rng)
            } else {
                // At beta_g = 0 the conditional is Gamma(1/2, rate shape / 2): the inverse
                // Gaussian's limit as its mean grows.
                rng.sample_gamma(0.5) / (0.5 * shape)
            };
            if !(tau2.is_finite() && tau2 > 0.0) {
                return Err(MantraError::Numerical(format!(
                    "shrinkage prior: group {g}'s conditional scale draw is {tau2}"
                )));
            }
            next[g] = math::ln(tau2);
            weighted += 0.5 * self.weights[g] * self.weights[g] * tau2;
            shapes += 0.5 * (self.sizes[g] as f64 + 1.0);
        }
        if let (LassoRate::Gamma { shape, rate }, Some(index)) = (rate, rate_index) {
            next[index] = math::ln(rng.sample_gamma(shape + shapes) / (rate + weighted));
        }
        let walked = match (rate, rate_index) {
            (LassoRate::Prior { .. }, Some(index)) => vec![index],
            _ => Vec::new(),
        };
        Ok((next, walked))
    }
}

struct HorseshoeLayout {
    global: Option<usize>,
    local: Option<usize>,
    local_start: usize,
    slab: Option<usize>,
}

/// One draw of an inverse Gaussian of mean `mean` and shape `shape` (Michael, Schucany and Haas
/// 1976), its smaller root written without the cancellation of `1 + y/2 - sqrt(y + y^2/4)`.
fn sample_inverse_gaussian(mean: f64, shape: f64, rng: &mut KeyedRng) -> f64 {
    let normal = rng.sample_standard_normal();
    let y = mean * normal * normal / shape;
    let x = mean / (1.0 + 0.5 * y + (y + 0.25 * y * y).sqrt());
    if rng.sample_uniform() <= mean / (mean + x) {
        x
    } else {
        mean * mean / x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn horseshoe(slab: HorseshoeSlab) -> ShrinkagePrior {
        ShrinkagePrior::new(
            ShrinkageFamily::RegularizedHorseshoe {
                global: ScaleDistribution::HalfCauchy { scale: 0.3 },
                local: ScaleDistribution::HalfCauchy { scale: 1.0 },
                slab,
            },
            vec![0, 0, 1, 2, 2, 2],
            vec![1.0, 2.0, 0.5, 1.0, 1.5, 3.0],
            None,
        )
        .expect("prior")
    }

    fn scales(global: ScaleDistribution, local: ScaleDistribution) -> ShrinkagePrior {
        ShrinkagePrior::new(
            ShrinkageFamily::RegularizedHorseshoe {
                global,
                local,
                slab: HorseshoeSlab::StudentT {
                    df: 3.0,
                    scale: 0.5,
                },
            },
            vec![0, 0, 1, 2, 2, 2],
            vec![1.0, 2.0, 0.5, 1.0, 1.5, 3.0],
            None,
        )
        .expect("prior")
    }

    fn reference_scale(scale: ScaleDistribution) -> (&'static str, Vec<f64>) {
        match scale {
            ScaleDistribution::HalfCauchy { scale } => ("half_cauchy", vec![scale]),
            ScaleDistribution::HalfStudentT { df, scale } => ("half_student_t", vec![df, scale]),
            ScaleDistribution::HalfNormal { scale } => ("half_normal", vec![scale]),
            ScaleDistribution::Exponential { rate } => ("exponential", vec![rate]),
            ScaleDistribution::Lognormal { mu, sigma } => ("lognormal", vec![mu, sigma]),
            ScaleDistribution::Gamma { shape, rate } => ("gamma", vec![shape, rate]),
            ScaleDistribution::InverseGamma { shape, scale } => {
                ("inverse_gamma", vec![shape, scale])
            }
            ScaleDistribution::Fixed { value } => ("fixed", vec![value]),
        }
    }

    fn lasso(rate: LassoRate) -> ShrinkagePrior {
        ShrinkagePrior::new(
            ShrinkageFamily::BayesianGroupLasso { rate },
            vec![0, 0, 1, 2, 2, 2],
            vec![1.0, 2.0, 0.5, 1.0, 1.5, 3.0],
            None,
        )
        .expect("prior")
    }

    fn priors() -> Vec<ShrinkagePrior> {
        vec![
            horseshoe(HorseshoeSlab::Fixed { scale: 1.3 }),
            horseshoe(HorseshoeSlab::StudentT {
                df: 3.0,
                scale: 0.5,
            }),
            lasso(LassoRate::Fixed { lambda: 2.5 }),
            lasso(LassoRate::Gamma {
                shape: 2.0,
                rate: 0.7,
            }),
            scales(
                ScaleDistribution::HalfNormal { scale: 0.4 },
                ScaleDistribution::Fixed { value: 1.0 },
            ),
            scales(
                ScaleDistribution::HalfStudentT {
                    df: 4.0,
                    scale: 0.2,
                },
                ScaleDistribution::Exponential { rate: 1.5 },
            ),
            scales(
                ScaleDistribution::Fixed { value: 0.7 },
                ScaleDistribution::HalfCauchy { scale: 1.0 },
            ),
            scales(
                ScaleDistribution::Lognormal {
                    mu: -1.0,
                    sigma: 0.6,
                },
                ScaleDistribution::Gamma {
                    shape: 2.0,
                    rate: 1.5,
                },
            ),
            scales(
                ScaleDistribution::InverseGamma {
                    shape: 3.0,
                    scale: 0.8,
                },
                ScaleDistribution::HalfNormal { scale: 1.0 },
            ),
            lasso(LassoRate::Prior {
                distribution: ScaleDistribution::HalfNormal { scale: 2.0 },
            }),
        ]
    }

    fn point(prior: &ShrinkagePrior) -> (Vec<f64>, Vec<f64>) {
        let beta = vec![0.4, -0.2, 0.9, -0.05, 0.3, 0.11];
        let a = (0..prior.auxiliary_dimension())
            .map(|j| -0.6 + 0.37 * j as f64)
            .collect();
        (beta, a)
    }

    #[test]
    fn the_centred_gradients_are_the_values_derivatives() {
        for prior in priors() {
            let (beta, a) = point(&prior);
            let term = prior.centred(&beta, &a).expect("term");
            let h = 1e-6;
            for k in 0..beta.len() {
                let mut up = beta.clone();
                let mut down = beta.clone();
                up[k] += h;
                down[k] -= h;
                let numeric = (prior.centred(&up, &a).expect("up").value
                    - prior.centred(&down, &a).expect("down").value)
                    / (2.0 * h);
                assert!(
                    (numeric - term.gradient_coefficients[k]).abs() < 1e-6,
                    "{}: beta {k}: {numeric} against {}",
                    prior.family().name(),
                    term.gradient_coefficients[k]
                );
            }
            for j in 0..a.len() {
                let mut up = a.clone();
                let mut down = a.clone();
                up[j] += h;
                down[j] -= h;
                let numeric = (prior.centred(&beta, &up).expect("up").value
                    - prior.centred(&beta, &down).expect("down").value)
                    / (2.0 * h);
                assert!(
                    (numeric - term.gradient_auxiliary[j]).abs() < 1e-6,
                    "{}: a {j}: {numeric} against {}",
                    prior.family().name(),
                    term.gradient_auxiliary[j]
                );
            }
        }
    }

    #[test]
    fn the_scales_log_derivatives_are_their_derivatives() {
        for prior in priors() {
            let (_, a) = point(&prior);
            let scales = prior.scales(&a).expect("scales");
            let h = 1e-6;
            for g in 0..prior.groups() {
                for j in 0..a.len() {
                    let mut up = a.clone();
                    let mut down = a.clone();
                    up[j] += h;
                    down[j] -= h;
                    let numeric = (math::ln(prior.scales(&up).expect("up").scale[g])
                        - math::ln(prior.scales(&down).expect("down").scale[g]))
                        / (2.0 * h);
                    let declared = scales.log_derivatives[g]
                        .iter()
                        .find(|(index, _)| *index == j)
                        .map_or(0.0, |(_, d)| *d);
                    assert!((numeric - declared).abs() < 1e-7, "group {g}, a {j}");
                }
            }
        }
    }

    /// The centred density against `mantra-reference`'s plain-loop densities of the natural scales
    /// (the Jacobian of each log scale added here).
    #[test]
    fn the_centred_density_is_the_reference_density() {
        use mantra_reference::population_prior as reference;
        let groups = [0usize, 0, 1, 2, 2, 2];
        let units = [1.0, 2.0, 0.5, 1.0, 1.5, 3.0];
        for prior in priors() {
            let (beta, a) = point(&prior);
            let value = prior.centred(&beta, &a).expect("term").value;
            let expected = match *prior.family() {
                ShrinkageFamily::RegularizedHorseshoe {
                    global,
                    local,
                    slab,
                } => {
                    let mut next = 0;
                    let mut take = |sampled: bool, fixed: f64| {
                        if sampled {
                            next += 1;
                            math::exp(a[next - 1])
                        } else {
                            fixed
                        }
                    };
                    let tau = take(global.sampled(), global.reference());
                    let lambda: Vec<f64> = (0..3)
                        .map(|_| take(local.sampled(), local.reference()))
                        .collect();
                    let (c2, slab) = match slab {
                        HorseshoeSlab::Fixed { scale } => (scale * scale, None),
                        HorseshoeSlab::StudentT { df, scale } => {
                            (take(true, 0.0), Some((df, scale)))
                        }
                    };
                    let jacobian: f64 = a.iter().sum();
                    let (global_family, global_parameters) = reference_scale(global);
                    let (local_family, local_parameters) = reference_scale(local);
                    reference::reference_regularized_horseshoe_nll(
                        &beta,
                        &groups,
                        &units,
                        tau,
                        &lambda,
                        c2,
                        (global_family, &global_parameters),
                        (local_family, &local_parameters),
                        slab,
                    ) - jacobian
                }
                ShrinkageFamily::BayesianGroupLasso { rate } => {
                    let tau2: Vec<f64> = (0..3).map(|g| math::exp(a[g])).collect();
                    let (lambda2, hyper) = match rate {
                        LassoRate::Fixed { lambda } => (lambda * lambda, None),
                        LassoRate::Gamma { shape, rate } => (math::exp(a[3]), Some((shape, rate))),
                        LassoRate::Prior { .. } => (math::exp(a[3]), None),
                    };
                    let mut jacobian: f64 = a.iter().sum();
                    if let LassoRate::Prior { distribution } = rate {
                        // The law is of lambda: its density at lambda, and d lambda / d ln
                        // lambda^2 = lambda / 2 in place of lambda^2.
                        let (family, parameters) = reference_scale(distribution);
                        jacobian += -0.5 * a[3]
                            - std::f64::consts::LN_2
                            - reference::reference_positive_scale_nll(
                                family,
                                &parameters,
                                lambda2.sqrt(),
                            );
                    }
                    reference::reference_bayesian_group_lasso_nll(
                        &beta,
                        &groups,
                        &units,
                        prior.weights(),
                        &tau2,
                        lambda2,
                        hyper,
                    ) - jacobian
                }
            };
            assert!(
                (value - expected).abs() < 1e-10 * expected.abs().max(1.0),
                "{}: {value} against {expected}",
                prior.family().name()
            );
        }
    }

    /// Integrating the group LASSO's scale out gives the normalized multivariate Laplace
    /// `C_m (w lambda)^m exp(-w lambda ||u beta||)`.
    #[test]
    fn the_group_lassos_scale_integrates_to_the_group_laplace() {
        use mantra_reference::population_prior as reference;
        let prior = lasso(LassoRate::Fixed { lambda: 2.5 });
        let (beta, _) = point(&prior);
        let units = prior.units().to_vec();
        for (g, members) in [vec![0usize, 1], vec![2], vec![3, 4, 5]].iter().enumerate() {
            let scaled: Vec<f64> = members.iter().map(|&k| units[k] * beta[k]).collect();
            let unit_jacobian: f64 = members.iter().map(|&k| math::ln(units[k])).sum();
            let rate = prior.weights()[g] * 2.5;
            let integrated =
                reference::reference_group_lasso_scale_mixture_log_density(&scaled, rate)
                    + unit_jacobian;
            let closed =
                reference::reference_group_laplace_log_density(&scaled, rate) + unit_jacobian;
            assert!(
                (integrated - closed).abs() < 1e-7,
                "group {g}: {integrated} against {closed}"
            );
        }
    }

    /// The exact conditional draws leave the centred density's conditional invariant: their first
    /// two moments of `tau_g^2` match a quadrature of the conditional.
    #[test]
    fn the_conditional_scale_draws_have_the_conditionals_moments() {
        use mantra_reference::population_prior as reference;
        let prior = lasso(LassoRate::Fixed { lambda: 2.5 });
        let (beta, a) = point(&prior);
        let draws = 40_000;
        let mut sums = vec![0.0; prior.groups()];
        for draw in 0..draws {
            let mut rng = KeyedRng::new(7, Some("shrinkage-test"), draw, "tau", "conditional");
            let next = prior
                .conditional_auxiliary(&beta, &a, &mut rng)
                .expect("draw")
                .0;
            for (sum, value) in sums.iter_mut().zip(&next) {
                *sum += math::exp(*value);
            }
        }
        let members = [vec![0usize, 1], vec![2], vec![3, 4, 5]];
        for (g, members) in members.iter().enumerate() {
            let norm2: f64 = members
                .iter()
                .map(|&k| (prior.units()[k] * beta[k]).powi(2))
                .sum();
            let rate = prior.weights()[g] * 2.5;
            let (mean, sd) =
                reference::reference_group_lasso_conditional_scale_moments(norm2, rate);
            let monte_carlo = sums[g] / draws as f64;
            let error = 5.0 * sd / (draws as f64).sqrt();
            assert!(
                (monte_carlo - mean).abs() < error,
                "group {g}: {monte_carlo} against {mean} +- {error}"
            );
        }
    }

    /// Prior draws have the centred density's law: the mean of `ln tau_g^2` and of the squared
    /// standardized coefficients.
    #[test]
    fn prior_draws_standardize_to_unit_normals() {
        for prior in priors() {
            let draws = 20_000;
            let mut sum = 0.0;
            for draw in 0..draws {
                let mut rng = KeyedRng::new(11, Some("shrinkage-test"), draw, "prior", "draw");
                let (beta, a) = prior.draw(&mut rng).expect("draw");
                let sd = prior.standard_deviations(&a).expect("sd");
                sum += beta
                    .iter()
                    .zip(&sd)
                    .map(|(b, s)| (b / s).powi(2))
                    .sum::<f64>()
                    / beta.len() as f64;
            }
            let mean = sum / draws as f64;
            assert!(
                (mean - 1.0).abs() < 0.03,
                "{}: {mean}",
                prior.family().name()
            );
        }
    }

    #[test]
    fn a_prior_refuses_what_it_cannot_be() {
        let family = ShrinkageFamily::BayesianGroupLasso {
            rate: LassoRate::Fixed { lambda: 1.0 },
        };
        assert!(ShrinkagePrior::new(family, vec![], vec![], None).is_err());
        assert!(ShrinkagePrior::new(family, vec![0, 2], vec![1.0, 1.0], None).is_err());
        assert!(ShrinkagePrior::new(family, vec![0], vec![0.0], None).is_err());
        assert!(ShrinkagePrior::new(family, vec![0], vec![1.0], Some(vec![-1.0])).is_err());
        let bad = ShrinkageFamily::RegularizedHorseshoe {
            global: ScaleDistribution::HalfCauchy { scale: 0.0 },
            local: ScaleDistribution::HalfCauchy { scale: 1.0 },
            slab: HorseshoeSlab::Fixed { scale: 1.0 },
        };
        assert!(ShrinkagePrior::new(bad, vec![0], vec![1.0], None).is_err());
    }
}
