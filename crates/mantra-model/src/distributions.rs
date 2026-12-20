//! The built-in distribution library (issue #82): Stan-named families expressed as typed
//! likelihood expression trees.
//!
//! A `distribution` endpoint likelihood names a [`DistributionFamily`] and binds each of the
//! family's parameters (Stan's names and parametrisation) to the endpoint's `prediction` through a
//! link, to a `residual` parameter, or to a `constant`. [`build`] turns that into the same
//! `observed_nll` / `censored_nll` / `fisher_weight` / `expected_observation` slots a hand-written
//! `custom` likelihood fills, so every derivative, information, fit and geometry path that already
//! consumes `custom` consumes a library family unchanged.
//!
//! Every negative log-likelihood is the **full** density or mass (normalising constants included),
//! so values are comparable across families and against external references. Data that lies outside
//! a family's support is a record error, not a silently wrong value: each support condition is a
//! data-only `select` whose losing branch is `ln(-1)`, which the evaluator reports as a domain error
//! (and whose winning branch is `ln(1) = 0`, adding nothing).

use crate::{
    ExpectedInformationSupport, Expression, ParameterDomain, ParameterRole, SelectComparison,
};
use mantra_types::math;
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::rc::Rc;

pub mod hidden_markov;
pub mod mixed;
pub mod observed_lag;

/// A distribution family, named as Stan names it where Stan has it.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum DistributionFamily {
    Normal,
    StudentT,
    Cauchy,
    DoubleExponential,
    Logistic,
    Gumbel,
    SkewNormal,
    Lognormal,
    Gamma,
    /// `gamma` reparametrised by its mean `mu` and shape `alpha` (rate `alpha / mu`): the
    /// constant-coefficient-of-variation residual model.
    GammaMean,
    InvGamma,
    ChiSquare,
    Exponential,
    Weibull,
    /// Proportional-hazards Weibull, `h(t) = lambda k t^(k-1)`: the rate-like `lambda` is the
    /// scale of the hazard, and `k = 1` is the exponential model. (Not a Stan family; `weibull`
    /// above is the accelerated-failure-time form.)
    WeibullPh,
    /// Gompertz, `h(t) = lambda exp(gamma t)` with `gamma > 0` (a proper distribution): the
    /// hazard grows exponentially in time. Not a Stan family.
    Gompertz,
    /// Log-logistic with scale `alpha` (the median) and shape `beta`, `F(t) = 1/(1 + (t/alpha)^-beta)`;
    /// for `beta > 1` the hazard rises and then falls. Not a Stan family (scipy's `fisk`).
    LogLogistic,
    Frechet,
    Rayleigh,
    Pareto,
    Beta,
    BetaProportion,
    Poisson,
    #[serde(rename = "neg_binomial_2")]
    NegBinomial2,
    Binomial,
    Bernoulli,
    BetaBinomial,
    Geometric,
    /// `y - 1 ~ Binomial(n, theta)`, so `y` takes values `1..=n + 1` (the shifted binomial of a CUB
    /// rating model).
    ShiftedBinomial,
    DiscreteUniform,
    /// Ordinal logistic regression with cutpoints parametrised by their first value `c1` and
    /// positive increments `d2, d3, ...`: `K` categories take `c1` plus `K - 2` increments.
    OrderedLogistic,
}

impl DistributionFamily {
    pub const ALL: [DistributionFamily; 31] = [
        Self::Normal,
        Self::StudentT,
        Self::Cauchy,
        Self::DoubleExponential,
        Self::Logistic,
        Self::Gumbel,
        Self::SkewNormal,
        Self::Lognormal,
        Self::Gamma,
        Self::GammaMean,
        Self::InvGamma,
        Self::ChiSquare,
        Self::Exponential,
        Self::Weibull,
        Self::WeibullPh,
        Self::Gompertz,
        Self::LogLogistic,
        Self::Frechet,
        Self::Rayleigh,
        Self::Pareto,
        Self::Beta,
        Self::BetaProportion,
        Self::Poisson,
        Self::NegBinomial2,
        Self::Binomial,
        Self::Bernoulli,
        Self::BetaBinomial,
        Self::Geometric,
        Self::ShiftedBinomial,
        Self::DiscreteUniform,
        Self::OrderedLogistic,
    ];

    /// The wire name (`snake_case`, identical to the serialised form).
    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::StudentT => "student_t",
            Self::Cauchy => "cauchy",
            Self::DoubleExponential => "double_exponential",
            Self::Logistic => "logistic",
            Self::Gumbel => "gumbel",
            Self::SkewNormal => "skew_normal",
            Self::Lognormal => "lognormal",
            Self::Gamma => "gamma",
            Self::GammaMean => "gamma_mean",
            Self::InvGamma => "inv_gamma",
            Self::ChiSquare => "chi_square",
            Self::Exponential => "exponential",
            Self::Weibull => "weibull",
            Self::WeibullPh => "weibull_ph",
            Self::Gompertz => "gompertz",
            Self::LogLogistic => "log_logistic",
            Self::Frechet => "frechet",
            Self::Rayleigh => "rayleigh",
            Self::Pareto => "pareto",
            Self::Beta => "beta",
            Self::BetaProportion => "beta_proportion",
            Self::Poisson => "poisson",
            Self::NegBinomial2 => "neg_binomial_2",
            Self::Binomial => "binomial",
            Self::Bernoulli => "bernoulli",
            Self::BetaBinomial => "beta_binomial",
            Self::Geometric => "geometric",
            Self::ShiftedBinomial => "shifted_binomial",
            Self::DiscreteUniform => "discrete_uniform",
            Self::OrderedLogistic => "ordered_logistic",
        }
    }

    /// Whether observations are integer-valued (counts, categories).
    pub fn is_discrete(self) -> bool {
        matches!(
            self,
            Self::Poisson
                | Self::NegBinomial2
                | Self::Binomial
                | Self::Bernoulli
                | Self::BetaBinomial
                | Self::Geometric
                | Self::ShiftedBinomial
                | Self::DiscreteUniform
                | Self::OrderedLogistic
        )
    }
}

/// How a family parameter's value is obtained from the endpoint prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParameterLink {
    /// `parameter = prediction`.
    #[default]
    Identity,
    /// `parameter = exp(prediction)`: maps the real line into `(0, inf)`.
    Log,
    /// `parameter = expit(prediction)`: maps the real line into `(0, 1)`.
    Logit,
}

/// Where one family parameter's value comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ParameterBinding {
    /// The endpoint prediction, through `link`.
    Prediction {
        #[serde(default)]
        link: ParameterLink,
    },
    /// The endpoint prediction plus covariate terms on the previous observation (issue #82, stage 6):
    /// `parameter = link^-1(prediction + sum_i coefficient_i * g_i(source_i))`. Legal only inside an
    /// `observed_lag_likelihood` transition branch, where the record has a lag.
    Lagged {
        #[serde(default)]
        link: ParameterLink,
        terms: Vec<LagTerm>,
    },
    /// The endpoint prediction plus a constant or fitted shift: `parameter = link^-1(prediction +
    /// shift)`. A hidden state's emission uses it to sit at its own offset from the shared
    /// prediction (issue #82, stage 7); `shift` is a `real` residual parameter or a constant.
    Shifted {
        #[serde(default)]
        link: ParameterLink,
        shift: TermCoefficient,
    },
    /// A fitted `role: residual` population parameter.
    Residual { id: SemanticId },
    /// A fixed model constant (required for `n`, `y_min`, `lower`, `upper`, which shape the support).
    Constant { value: f64 },
}

/// The data a lag term reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LagSource {
    /// The previous observed value.
    Lag,
    /// The time elapsed since it.
    Dt,
}

/// A transform applied to a lag term's source before its coefficient multiplies it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LagTransform {
    #[default]
    Identity,
    /// `ln(source)`; a non-positive source is a record error.
    Log,
    /// `ln(1 + source)`, for a count or a gap that may be zero; a source at or below -1 is a record error.
    Log1p,
}

/// A lag term's coefficient.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum TermCoefficient {
    /// A fitted `role: residual` parameter with a `real` domain.
    Residual { id: SemanticId },
    /// A fixed coefficient.
    Constant { value: f64 },
}

/// One covariate term of a [`ParameterBinding::Lagged`] parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LagTerm {
    pub source: LagSource,
    #[serde(default)]
    pub transform: LagTransform,
    pub coefficient: TermCoefficient,
}

/// The admissible set of one family parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamDomain {
    Real,
    Positive,
    /// The open interval `(0, 1)`.
    Unit,
    /// A positive integer constant.
    PositiveInteger,
    /// An integer constant (any sign).
    Integer,
}

impl ParamDomain {
    fn describe(self) -> &'static str {
        match self {
            Self::Real => "a real number",
            Self::Positive => "positive",
            Self::Unit => "in (0, 1)",
            Self::PositiveInteger => "a positive integer",
            Self::Integer => "an integer",
        }
    }

    fn admits_value(self, value: f64) -> bool {
        value.is_finite()
            && match self {
                Self::Real => true,
                Self::Positive => value > 0.0,
                Self::Unit => value > 0.0 && value < 1.0,
                Self::PositiveInteger => value >= 1.0 && value.fract() == 0.0,
                Self::Integer => value.fract() == 0.0,
            }
    }

    /// Whether every value a residual parameter declared with `declared` can take satisfies this
    /// domain. A residual `nonnegative` parameter is log-charted and never sits exactly at zero, so
    /// it counts as positive here, as it does for the built-in scale kinds.
    pub fn admits_declared(self, declared: &ParameterDomain) -> bool {
        match self {
            Self::Real => true,
            Self::Positive => match declared {
                ParameterDomain::Positive | ParameterDomain::Nonnegative => true,
                ParameterDomain::Bounded { lower, .. } => *lower >= 0.0,
                ParameterDomain::GreaterThan { lower } => *lower >= 0.0,
                ParameterDomain::Real | ParameterDomain::LessThan { .. } => false,
            },
            Self::Unit => {
                matches!(declared, ParameterDomain::Bounded { lower, upper } if *lower >= 0.0 && *upper <= 1.0)
            }
            Self::PositiveInteger | Self::Integer => false,
        }
    }
}

/// One family parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamSpec {
    pub name: String,
    pub domain: ParamDomain,
    /// A parameter that shapes the support (`n`, `y_min`, `lower`, `upper`) must be a constant.
    pub constant_only: bool,
}

fn spec(name: &str, domain: ParamDomain) -> ParamSpec {
    ParamSpec {
        name: name.into(),
        domain,
        constant_only: false,
    }
}

fn constant_spec(name: &str, domain: ParamDomain) -> ParamSpec {
    ParamSpec {
        name: name.into(),
        domain,
        constant_only: true,
    }
}

impl DistributionFamily {
    /// The parameters, in canonical order (the order residual coordinates are laid out in). For
    /// `ordered_logistic` the cutpoint count is read off `provided`: `c1` and `d2..d{K-1}`.
    pub fn param_specs(
        self,
        provided: &BTreeMap<String, ParameterBinding>,
    ) -> Result<Vec<ParamSpec>> {
        use ParamDomain::*;
        Ok(match self {
            Self::Normal | Self::Cauchy | Self::DoubleExponential | Self::Logistic => {
                vec![spec("mu", Real), spec("sigma", Positive)]
            }
            Self::Lognormal => vec![spec("mu", Real), spec("sigma", Positive)],
            Self::StudentT => vec![
                spec("nu", Positive),
                spec("mu", Real),
                spec("sigma", Positive),
            ],
            Self::Gumbel => vec![spec("mu", Real), spec("beta", Positive)],
            Self::SkewNormal => vec![
                spec("xi", Real),
                spec("omega", Positive),
                spec("alpha", Real),
            ],
            Self::Gamma | Self::InvGamma => vec![spec("alpha", Positive), spec("beta", Positive)],
            Self::GammaMean => vec![spec("mu", Positive), spec("alpha", Positive)],
            Self::ChiSquare => vec![spec("nu", Positive)],
            Self::Exponential => vec![spec("beta", Positive)],
            Self::Weibull | Self::Frechet => vec![spec("alpha", Positive), spec("sigma", Positive)],
            Self::WeibullPh => vec![spec("lambda", Positive), spec("k", Positive)],
            Self::Gompertz => vec![spec("lambda", Positive), spec("gamma", Positive)],
            Self::LogLogistic => vec![spec("alpha", Positive), spec("beta", Positive)],
            Self::Rayleigh => vec![spec("sigma", Positive)],
            Self::Pareto => vec![constant_spec("y_min", Positive), spec("alpha", Positive)],
            Self::Beta => vec![spec("alpha", Positive), spec("beta", Positive)],
            Self::BetaProportion => vec![spec("mu", Unit), spec("kappa", Positive)],
            Self::Poisson => vec![spec("lambda", Positive)],
            Self::NegBinomial2 => vec![spec("mu", Positive), spec("phi", Positive)],
            Self::Binomial | Self::ShiftedBinomial => {
                vec![constant_spec("n", PositiveInteger), spec("theta", Unit)]
            }
            Self::Bernoulli => vec![spec("theta", Unit)],
            Self::BetaBinomial => vec![
                constant_spec("n", PositiveInteger),
                spec("alpha", Positive),
                spec("beta", Positive),
            ],
            Self::Geometric => vec![spec("p", Unit)],
            Self::DiscreteUniform => vec![
                constant_spec("lower", Integer),
                constant_spec("upper", Integer),
            ],
            Self::OrderedLogistic => {
                let increments = provided
                    .keys()
                    .filter_map(|k| k.strip_prefix('d')?.parse::<usize>().ok())
                    .max()
                    .unwrap_or(1);
                let mut specs = vec![spec("eta", Real), spec("c1", Real)];
                specs.extend((2..=increments).map(|j| spec(&format!("d{j}"), Positive)));
                specs
            }
        })
    }
}

impl DistributionFamily {
    /// What a parameter of the family means, in the family's own parametrisation (issue #407):
    /// `sd`, `mean`, a dispersion with its variance law, a cutpoint construction. The review
    /// reads it wherever the family sits (an endpoint, a mixture component, a hidden state's
    /// emission, a lag branch), so a nested `normal`'s `sigma` is an SD at every depth. `None`
    /// for a name the family does not have; never inferred from an author's identifier.
    pub fn parameter_meaning(self, name: &str) -> Option<&'static str> {
        let meaning = match (self, name) {
            (Self::Normal, "mu") => "mean",
            (Self::Normal, "sigma") => "sd",
            (Self::StudentT, "nu") => "degrees of freedom",
            (Self::StudentT | Self::Cauchy, "mu") => "location",
            (Self::StudentT | Self::Cauchy, "sigma") => "scale",
            (Self::DoubleExponential, "mu") => "location (median)",
            (Self::DoubleExponential, "sigma") => "scale (mean absolute deviation)",
            (Self::Logistic, "mu") => "location (mean)",
            (Self::Logistic, "sigma") => "scale",
            (Self::Gumbel, "mu") => "location (mode)",
            (Self::Gumbel, "beta") => "scale",
            (Self::SkewNormal, "xi") => "location",
            (Self::SkewNormal, "omega") => "scale",
            (Self::SkewNormal, "alpha") => "skewness shape",
            (Self::Lognormal, "mu") => "mean_of_log",
            (Self::Lognormal, "sigma") => "sd_of_log",
            (Self::Gamma, "alpha") => "shape",
            (Self::Gamma, "beta") => "rate (mean = alpha / beta)",
            (Self::GammaMean, "mu") => "mean",
            (Self::GammaMean, "alpha") => "shape (coefficient of variation = 1 / sqrt(alpha))",
            (Self::InvGamma, "alpha") => "shape",
            (Self::InvGamma, "beta") => "scale",
            (Self::ChiSquare, "nu") => "degrees of freedom",
            (Self::Exponential, "beta") => "rate (mean = 1 / beta)",
            (Self::Weibull | Self::Frechet, "alpha") => "shape",
            (Self::Weibull | Self::Frechet, "sigma") => "scale",
            (Self::WeibullPh, "lambda") => "hazard scale (h(t) = lambda k t^(k-1))",
            (Self::WeibullPh, "k") => "shape",
            (Self::Gompertz, "lambda") => "baseline hazard (h(t) = lambda exp(gamma t))",
            (Self::Gompertz, "gamma") => "hazard growth rate",
            (Self::LogLogistic, "alpha") => "scale (median)",
            (Self::LogLogistic, "beta") => "shape",
            (Self::Rayleigh, "sigma") => "scale",
            (Self::Pareto, "y_min") => "minimum of the support",
            (Self::Pareto, "alpha") => "shape",
            (Self::Beta | Self::BetaBinomial, "alpha" | "beta") => "shape",
            (Self::BetaProportion, "mu") => "mean",
            (Self::BetaProportion, "kappa") => "precision (variance = mu (1 - mu) / (1 + kappa))",
            (Self::Poisson, "lambda") => "mean (rate)",
            (Self::NegBinomial2, "mu") => "mean",
            (Self::NegBinomial2, "phi") => "dispersion (variance = mu + mu^2 / phi)",
            (Self::Binomial | Self::BetaBinomial, "n") => "number of trials",
            (Self::Binomial, "theta") => "success probability",
            (Self::ShiftedBinomial, "n") => "number of trials (y - 1 ~ Binomial(n, theta))",
            (Self::ShiftedBinomial, "theta") => "success probability",
            (Self::Bernoulli, "theta") => "probability that y = 1",
            (Self::Geometric, "p") => "success probability",
            (Self::DiscreteUniform, "lower") => "lowest value of the support",
            (Self::DiscreteUniform, "upper") => "highest value of the support",
            (Self::OrderedLogistic, "eta") => "linear predictor (P(y <= k) = expit(c_k - eta))",
            (Self::OrderedLogistic, "c1") => "first cutpoint",
            (Self::OrderedLogistic, d)
                if d.strip_prefix('d')
                    .and_then(|j| j.parse::<usize>().ok())
                    .is_some_and(|j| j >= 2) =>
            {
                "cutpoint increment (c_k = c_(k-1) + d_k)"
            }
            _ => return None,
        };
        Some(meaning)
    }
}

/// Everything a family contributes to a compiled likelihood.
#[derive(Debug, Clone, PartialEq)]
pub struct BuiltDistribution {
    pub observed_nll: Expression,
    /// `-ln P(Y < lloq)` for a left-censored record; `None` where the CDF has no closed form here
    /// (in which case every censoring direction is rejected).
    pub censored_nll: Option<Expression>,
    /// `-ln P(Y > uloq)` for a right-censored record.
    pub right_censored_nll: Option<Expression>,
    /// `-ln P(lloq < Y < uloq)` for an interval-censored record.
    pub interval_censored_nll: Option<Expression>,
    /// `E[Y]`, where it exists in closed form; `None` for families whose mean may be undefined.
    pub expected_observation: Option<Expression>,
    /// The Fisher weight for the prediction, or why none is available.
    pub fisher_weight: std::result::Result<Expression, &'static str>,
    /// The residual parameter ids in canonical family-parameter order.
    pub residual_ids: Vec<SemanticId>,
    /// Whether any parameter is bound to the prediction.
    pub uses_prediction: bool,
    /// Whether any parameter carries a lag term.
    pub uses_lag: bool,
}

impl BuiltDistribution {
    pub fn expected_information(&self) -> ExpectedInformationSupport {
        match self.fisher_weight {
            Ok(_) => ExpectedInformationSupport::ClosedForm,
            Err(reason) => ExpectedInformationSupport::Unsupported(reason),
        }
    }
}

// ---- expression builder -------------------------------------------------------------------------

#[derive(Clone)]
struct E(Expression);

fn c(value: f64) -> E {
    E(Expression::Constant { value })
}

fn boxed(e: E) -> Box<Expression> {
    Box::new(e.0)
}

impl Add for E {
    type Output = E;
    fn add(self, rhs: E) -> E {
        E(Expression::Add {
            args: vec![self.0, rhs.0],
        })
    }
}
impl Sub for E {
    type Output = E;
    fn sub(self, rhs: E) -> E {
        E(Expression::Subtract {
            left: boxed(self),
            right: boxed(rhs),
        })
    }
}
impl Mul for E {
    type Output = E;
    fn mul(self, rhs: E) -> E {
        E(Expression::Multiply {
            args: vec![self.0, rhs.0],
        })
    }
}
impl Div for E {
    type Output = E;
    fn div(self, rhs: E) -> E {
        E(Expression::Divide {
            numerator: boxed(self),
            denominator: boxed(rhs),
        })
    }
}
impl Neg for E {
    type Output = E;
    fn neg(self) -> E {
        E(Expression::Negate { arg: boxed(self) })
    }
}

impl E {
    fn ln(self) -> E {
        E(Expression::Log { arg: boxed(self) })
    }
    fn exp(self) -> E {
        E(Expression::Exp { arg: boxed(self) })
    }
    fn log1p(self) -> E {
        E(Expression::Log1p { arg: boxed(self) })
    }
    fn expm1(self) -> E {
        E(Expression::Expm1 { arg: boxed(self) })
    }
    fn lgamma(self) -> E {
        E(Expression::Lgamma { arg: boxed(self) })
    }
    fn trigamma(self) -> E {
        E(Expression::Trigamma { arg: boxed(self) })
    }
    /// `ln P(self, x)`, computed directly in log space, the way `Cdf` construction needs it (issue
    /// #82, stage 8e): `self.lgamma_p(x).ln()` (composed from the value-space `LgammaP` leaf) would
    /// underflow to a domain error deep in `P`'s own vanishing tail (see `Expression::LnLgammaP`'s
    /// doc comment). The value-space `LgammaP`/`LgammaQ`/`LgammaIx` leaves remain in the grammar
    /// (exercised directly by `lib.rs`'s own tests) for any future use that needs the raw
    /// probability rather than its log; nothing in this module currently does, so no `E` convenience
    /// method wraps them here.
    fn ln_lgamma_p(self, x: E) -> E {
        E(Expression::LnLgammaP {
            a: boxed(self),
            x: boxed(x),
        })
    }
    /// `ln Q(self, x)`; see `ln_lgamma_p`.
    fn ln_lgamma_q(self, x: E) -> E {
        E(Expression::LnLgammaQ {
            a: boxed(self),
            x: boxed(x),
        })
    }
    /// `ln I_self(a, b)`; see `ln_lgamma_p`.
    fn ln_lgamma_ix(self, a: E, b: E) -> E {
        E(Expression::LnLgammaIx {
            x: boxed(self),
            a: boxed(a),
            b: boxed(b),
        })
    }
    fn sqrt(self) -> E {
        E(Expression::Sqrt { arg: boxed(self) })
    }
    fn abs(self) -> E {
        E(Expression::Abs { arg: boxed(self) })
    }
    fn sin(self) -> E {
        E(Expression::Sin { arg: boxed(self) })
    }
    fn atan(self) -> E {
        E(Expression::Atan { arg: boxed(self) })
    }
    fn softplus(self) -> E {
        E(Expression::Softplus { arg: boxed(self) })
    }
    fn expit(self) -> E {
        E(Expression::Expit { arg: boxed(self) })
    }
    /// `ln(self)` for a probability. Reached through a logit link (`expit(eta)`), it is
    /// `-softplus(-eta)`, finite at every finite `eta`, where `ln(expit(eta))` is `-inf` once
    /// `expit` rounds to 0 and `0 * ln 0` is NaN (issue #443).
    fn ln_probability(self) -> E {
        match self.0 {
            Expression::Expit { arg } => -(-E(*arg)).softplus(),
            other => E(other).ln(),
        }
    }
    /// `ln(1 - self)` for a probability: `-softplus(eta)` through a logit link; see
    /// `ln_probability`.
    fn ln_complement(self) -> E {
        match self.0 {
            Expression::Expit { arg } => -E(*arg).softplus(),
            other => (c(1.0) - E(other)).ln(),
        }
    }
    fn log_ndtr(self) -> E {
        E(Expression::LogNdtr { arg: boxed(self) })
    }
    fn lbeta(self, other: E) -> E {
        E(Expression::Lbeta {
            left: boxed(self),
            right: boxed(other),
        })
    }
    fn pow(self, exponent: E) -> E {
        E(Expression::Pow {
            base: boxed(self),
            exponent: boxed(exponent),
        })
    }
    fn min(self, other: E) -> E {
        E(Expression::Min {
            left: boxed(self),
            right: boxed(other),
        })
    }
    fn max(self, other: E) -> E {
        E(Expression::Max {
            left: boxed(self),
            right: boxed(other),
        })
    }
    fn sq(self) -> E {
        self.clone() * self
    }
    fn recip(self) -> E {
        c(1.0) / self
    }
}

/// The standard Laplace CDF, `0.5 e^z` for `z < 0` and `1 - 0.5 e^-z` otherwise, written without a
/// branch.
fn laplace_cdf(z: E) -> E {
    c(0.5) * z.clone().min(c(0.0)).exp()
        + E(Expression::Relu {
            arg: boxed(c(0.5) - c(0.5) * (-z.max(c(0.0))).exp()),
        })
}

thread_local! {
    /// While set, [`y`] yields this constant instead of the observation leaf, so a family's density
    /// formula can be evaluated at a fixed value (the mass a hurdle removes).
    static POINT: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

fn y() -> E {
    match POINT.with(std::cell::Cell::get) {
        Some(value) => c(value),
        None => E(Expression::Observation),
    }
}

/// Runs `build` with the observation replaced by the constant `value`.
fn at_point<T>(value: f64, build: impl FnOnce() -> T) -> T {
    let previous = POINT.with(|point| point.replace(Some(value)));
    let out = build();
    POINT.with(|point| point.set(previous));
    out
}

fn uloq() -> E {
    E(Expression::Uloq)
}

/// `ln F(x)` and `ln S(x) = ln(1 - F(x))` of a family, each in a form that stays accurate in the tail
/// it serves. Every censoring direction is built from these two, so a family that supplies them
/// gets left, right and interval censoring together.
#[derive(Clone)]
struct Cdf {
    log_cdf: Rc<dyn Fn(E) -> E>,
    log_sf: Rc<dyn Fn(E) -> E>,
}

impl Cdf {
    fn new(log_cdf: impl Fn(E) -> E + 'static, log_sf: impl Fn(E) -> E + 'static) -> Self {
        Self {
            log_cdf: Rc::new(log_cdf),
            log_sf: Rc::new(log_sf),
        }
    }

    /// A family whose CDF is `G((x) -> z)` for a standard `G`, with `ln G` and `ln(1 - G)` given.
    fn standardised(
        to_z: impl Fn(E) -> E + 'static,
        log_cdf_z: fn(E) -> E,
        log_sf_z: fn(E) -> E,
    ) -> Self {
        let to_z = Rc::new(to_z);
        let for_cdf = Rc::clone(&to_z);
        Self::new(move |x| log_cdf_z(for_cdf(x)), move |x| log_sf_z(to_z(x)))
    }

    /// `-ln P(Y < x)`.
    fn left(&self, x: E) -> E {
        -(self.log_cdf)(x)
    }

    /// `-ln P(Y > x)`.
    fn right(&self, x: E) -> E {
        -(self.log_sf)(x)
    }

    /// `-ln P(lower < Y < upper)`, formed as `ln F(u) + ln(1 - F(l)/F(u))` so it is finite whenever
    /// the interval has mass. Far in the upper tail (`F(lower)` within rounding of 1) the mass is a
    /// difference of nearly equal CDFs and loses relative precision; documented in the library docs.
    fn interval(&self, lower: E, upper: E) -> E {
        let log_upper = (self.log_cdf)(upper);
        let log_lower = (self.log_cdf)(lower);
        -(log_upper.clone() + (-((log_lower - log_upper).exp())).log1p())
    }
}

fn lloq() -> E {
    E(Expression::Lloq)
}

fn ln_2pi() -> f64 {
    math::ln(2.0 * std::f64::consts::PI)
}

/// `ln(-1)` when `lhs cmp rhs` fails and `ln(1) = 0` otherwise: a data-only support condition that
/// adds nothing when satisfied and is reported as a domain error (a record error) when violated.
fn require(cmp: SelectComparison, lhs: E, rhs: E) -> E {
    E(Expression::Select {
        cmp,
        smoothing: None,
        lhs: boxed(lhs),
        rhs: boxed(rhs),
        then: boxed(c(1.0)),
        otherwise: boxed(c(-1.0)),
    })
    .ln()
}

/// A data-only support condition `lhs cmp rhs`.
type Cond = (SelectComparison, E, E);

fn cond_ge(lhs: E, rhs: E) -> Cond {
    (SelectComparison::Ge, lhs, rhs)
}

fn cond_gt(lhs: E, rhs: E) -> Cond {
    (SelectComparison::Gt, lhs, rhs)
}

/// Observations must be integers, to within `3e-7` (`|sin(pi y)| <= 1e-6`).
fn cond_integer() -> Cond {
    cond_ge(c(1e-6), (c(std::f64::consts::PI) * y()).sin().abs())
}

/// `x` must be an integer, to within `3e-7` — the censoring-threshold analogue of `cond_integer()`
/// (which checks the *observed* `y()`), applied instead to a `Cdf`'s own argument (bound to `lloq`
/// or `uloq` when a censored record is scored). The elementary step-function CDFs below (issue #82,
/// stage 8b: `bernoulli`, `geometric`, `discrete_uniform`) are exact only at an integer boundary —
/// the grammar has no `floor`, so a non-integer threshold would otherwise be silently misread as
/// its own distinct (wrong) point on the family's true step function rather than rejected.
fn require_integer_threshold(x: E) -> E {
    require(
        SelectComparison::Ge,
        c(1e-6),
        (c(std::f64::consts::PI) * x).sin().abs(),
    )
}

/// A value-branching `select`: `then` when `lhs cmp rhs` holds (decided on plain values, per
/// `Expression::Select`'s doc comment), `otherwise` otherwise — used to build the elementary
/// step-function CDFs below, as opposed to `require`'s domain-error use of the same primitive.
fn select_value(cmp: SelectComparison, lhs: E, rhs: E, then: E, otherwise: E) -> E {
    E(Expression::Select {
        cmp,
        smoothing: None,
        lhs: boxed(lhs),
        rhs: boxed(rhs),
        then: boxed(then),
        otherwise: boxed(otherwise),
    })
}

/// The support conditions, added to the observed nll as data-only error terms.
fn support_terms(family: DistributionFamily, p: &Params) -> Vec<E> {
    support_conditions(family, p)
        .into_iter()
        .map(|(cmp, lhs, rhs)| require(cmp, lhs, rhs))
        .collect()
}

fn sum(mut terms: Vec<E>) -> E {
    match terms.len() {
        0 => c(0.0),
        1 => terms.pop().unwrap(),
        _ => E(Expression::Add {
            args: terms.into_iter().map(|t| t.0).collect(),
        }),
    }
}

/// The bound value of parameter `name` as an expression, plus (for a constant) its numeric value.
struct Params {
    exprs: BTreeMap<String, E>,
    constants: BTreeMap<String, f64>,
}

impl Params {
    fn p(&self, name: &str) -> E {
        self.exprs[name].clone()
    }
    fn k(&self, name: &str) -> f64 {
        self.constants[name]
    }
}

/// `-ln f` for the standard location-scale kernels, `z = (y - mu) / sigma`.
fn z_of(mu: &E, sigma: &E) -> E {
    (y() - mu.clone()) / sigma.clone()
}

fn lchoose(n: E, k: E) -> E {
    (n.clone() + c(1.0)).lgamma() - (k.clone() + c(1.0)).lgamma() - (n - k + c(1.0)).lgamma()
}

/// `-ln(1 - exp(-x))` for `x > 0`, stable for small and large `x`.
fn neg_log_one_minus_exp_neg(x: E) -> E {
    -((-x).expm1().ln_neg())
}

impl E {
    /// `ln(-v)` for a value known to be negative (`expm1(-x) < 0`).
    fn ln_neg(self) -> E {
        (-self).ln()
    }
}

// ---- the library --------------------------------------------------------------------------------

/// Builds the likelihood slots of `family` under `bindings`, validating the binding set, constants
/// and links. Residual-parameter *declared domains* are checked by the caller, which owns the
/// parameter table (see `admits_declared`).
pub fn build(
    family: DistributionFamily,
    bindings: &BTreeMap<String, ParameterBinding>,
) -> Result<BuiltDistribution> {
    let Bound {
        params,
        residual_ids,
        prediction_bound,
        uses_lag,
    } = bind(family, bindings)?;
    let (density_nll, cdf, expected_observation) = formulas(family, &params);
    let (censored_nll, right_censored_nll, interval_censored_nll) = match cdf {
        Some(cdf) => (
            Some(cdf.left(lloq()).0),
            Some(cdf.right(uloq()).0),
            Some(cdf.interval(lloq(), uloq()).0),
        ),
        None => (None, None, None),
    };
    let mut terms = vec![density_nll];
    terms.extend(support_terms(family, &params));
    let observed_nll = if terms.len() == 1 {
        terms.pop().unwrap()
    } else {
        sum(terms)
    };
    let fisher_weight = fisher(family, &params, &prediction_bound);
    Ok(BuiltDistribution {
        observed_nll: observed_nll.0,
        censored_nll,
        right_censored_nll,
        interval_censored_nll,
        expected_observation: expected_observation.map(|e| e.0),
        fisher_weight: fisher_weight.map(|e| e.0),
        residual_ids,
        uses_prediction: !prediction_bound.is_empty(),
        uses_lag,
    })
}

/// A family's parameter bindings resolved into expressions.
struct Bound {
    params: Params,
    residual_ids: Vec<SemanticId>,
    prediction_bound: Vec<(String, ParameterLink)>,
    /// Whether any parameter reads a lag term.
    uses_lag: bool,
}

/// The location `mu` and scale `sigma` of a `normal` emission as expressions of the prediction
/// and the emission's residual parameters (issue #386: a within-state correlation of two
/// members). `None` for any other family.
pub fn normal_location_scale(
    family: DistributionFamily,
    bindings: &BTreeMap<String, ParameterBinding>,
) -> Result<Option<(Expression, Expression)>> {
    if family != DistributionFamily::Normal {
        return Ok(None);
    }
    let bound = bind(family, bindings)?;
    Ok(Some((bound.params.p("mu").0, bound.params.p("sigma").0)))
}

/// Validates `bindings` against `family`'s parameters and turns each into an expression.
fn bind(
    family: DistributionFamily,
    bindings: &BTreeMap<String, ParameterBinding>,
) -> Result<Bound> {
    let specs = family.param_specs(bindings)?;
    let expected: BTreeSet<&str> = specs.iter().map(|s| s.name.as_str()).collect();
    for key in bindings.keys() {
        if !expected.contains(key.as_str()) {
            return Err(MantraError::Validation(format!(
                "distribution {}: unknown parameter {key}; its parameters are {}",
                family.name(),
                specs
                    .iter()
                    .map(|s| s.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
    }
    let mut params = Params {
        exprs: BTreeMap::new(),
        constants: BTreeMap::new(),
    };
    let mut residual_ids = Vec::new();
    let mut prediction_bound: Vec<(String, ParameterLink)> = Vec::new();
    let mut uses_lag = false;
    for spec in &specs {
        let binding = bindings.get(&spec.name).ok_or_else(|| {
            MantraError::Validation(format!(
                "distribution {}: parameter {} is not bound; bind it to the prediction, a \
residual parameter or a constant",
                family.name(),
                spec.name
            ))
        })?;
        let expr = match binding {
            ParameterBinding::Prediction { .. }
            | ParameterBinding::Lagged { .. }
            | ParameterBinding::Shifted { .. } => {
                let (link, terms): (&ParameterLink, &[LagTerm]) = match binding {
                    ParameterBinding::Prediction { link }
                    | ParameterBinding::Shifted { link, .. } => (link, &[]),
                    ParameterBinding::Lagged { link, terms } => (link, terms),
                    _ => unreachable!("matched a prediction-based binding"),
                };
                if spec.constant_only {
                    return Err(MantraError::Validation(format!(
                        "distribution {}: parameter {} shapes the support and must be a constant",
                        family.name(),
                        spec.name
                    )));
                }
                match (link, spec.domain) {
                    (ParameterLink::Log, ParamDomain::Positive)
                    | (ParameterLink::Identity, _)
                    | (ParameterLink::Logit, ParamDomain::Unit) => {}
                    (link, domain) => {
                        return Err(MantraError::Validation(format!(
                            "distribution {}: the {link:?} link cannot bind parameter {}, which \
must be {}",
                            family.name(),
                            spec.name,
                            domain.describe()
                        )))
                    }
                }
                prediction_bound.push((spec.name.clone(), *link));
                let mut linear = E(Expression::Prediction);
                if let ParameterBinding::Lagged { .. } = binding {
                    if terms.is_empty() {
                        return Err(MantraError::Validation(format!(
                            "distribution {}: parameter {} is bound `lagged` with no terms; bind \
it to `prediction` instead",
                            family.name(),
                            spec.name
                        )));
                    }
                    uses_lag = true;
                }
                if let ParameterBinding::Shifted { shift, .. } = binding {
                    let shift = match shift {
                        TermCoefficient::Residual { id } => {
                            residual_ids.push(id.clone());
                            E(Expression::Fixed { id: id.clone() })
                        }
                        TermCoefficient::Constant { value } => {
                            if !value.is_finite() {
                                return Err(MantraError::Validation(format!(
                                    "distribution {}: a `shifted` binding's shift must be finite",
                                    family.name()
                                )));
                            }
                            c(*value)
                        }
                    };
                    linear = linear + shift;
                }
                for term in terms {
                    let source = E(match term.source {
                        LagSource::Lag => Expression::Lag,
                        LagSource::Dt => Expression::Dt,
                    });
                    let x = match term.transform {
                        LagTransform::Identity => source,
                        LagTransform::Log => source.ln(),
                        LagTransform::Log1p => source.log1p(),
                    };
                    let coefficient = match &term.coefficient {
                        TermCoefficient::Residual { id } => {
                            residual_ids.push(id.clone());
                            E(Expression::Fixed { id: id.clone() })
                        }
                        TermCoefficient::Constant { value } => {
                            if !value.is_finite() {
                                return Err(MantraError::Validation(format!(
                                    "distribution {}: a lag-term coefficient must be finite",
                                    family.name()
                                )));
                            }
                            c(*value)
                        }
                    };
                    linear = linear + coefficient * x;
                }
                match link {
                    ParameterLink::Identity => linear,
                    ParameterLink::Log => linear.exp(),
                    ParameterLink::Logit => linear.expit(),
                }
            }
            ParameterBinding::Residual { id } => {
                if spec.constant_only {
                    return Err(MantraError::Validation(format!(
                        "distribution {}: parameter {} shapes the support and must be a constant",
                        family.name(),
                        spec.name
                    )));
                }
                residual_ids.push(id.clone());
                E(Expression::Fixed { id: id.clone() })
            }
            ParameterBinding::Constant { value } => {
                if !spec.domain.admits_value(*value) {
                    return Err(MantraError::Validation(format!(
                        "distribution {}: constant {value} for parameter {} must be {}",
                        family.name(),
                        spec.name,
                        spec.domain.describe()
                    )));
                }
                params.constants.insert(spec.name.clone(), *value);
                c(*value)
            }
        };
        params.exprs.insert(spec.name.clone(), expr);
    }
    if family == DistributionFamily::OrderedLogistic && !bindings.contains_key("d2") {
        return Err(MantraError::Validation(
            "distribution ordered_logistic needs at least three categories: bind eta, c1, d2 (and \
d3, ... for more)"
                .into(),
        ));
    }
    if family == DistributionFamily::DiscreteUniform && params.k("lower") >= params.k("upper") {
        return Err(MantraError::Validation(
            "distribution discrete_uniform needs lower < upper".into(),
        ));
    }

    Ok(Bound {
        params,
        residual_ids,
        prediction_bound,
        uses_lag,
    })
}

type Formulas = (E, Option<Cdf>, Option<E>);

#[allow(clippy::too_many_lines)]
fn formulas(family: DistributionFamily, p: &Params) -> Formulas {
    use DistributionFamily as F;
    let pi = std::f64::consts::PI;
    match family {
        F::Normal => {
            let (mu, sigma) = (p.p("mu"), p.p("sigma"));
            let z = z_of(&mu, &sigma);
            let nll = c(0.5) * z.clone().sq() + sigma.clone().ln() + c(0.5 * ln_2pi());
            let (m, sg) = (mu.clone(), sigma);
            let cdf = Cdf::standardised(
                move |x| (x - m.clone()) / sg.clone(),
                E::log_ndtr,
                |z| (-z).log_ndtr(),
            );
            (nll, Some(cdf), Some(mu))
        }
        F::StudentT => {
            let (nu, mu, sigma) = (p.p("nu"), p.p("mu"), p.p("sigma"));
            let z = z_of(&mu, &sigma);
            let half_nu_plus_one = (nu.clone() + c(1.0)) / c(2.0);
            let nll = -half_nu_plus_one.clone().lgamma()
                + (nu.clone() / c(2.0)).lgamma()
                + c(0.5) * (nu.clone() * c(pi)).ln()
                + sigma.clone().ln()
                + half_nu_plus_one * (z.sq() / nu.clone()).log1p();
            // F(t) = I_u(nu/2, nu/2), u = (t/sqrt(nu+t^2) + 1)/2 -- a smooth, sign-free function of
            // t (issue #82, stage 8d): the more direct `I_x(nu/2,1/2)` form needs an explicit
            // `sign(t)` factor, which would read the *parameter* mu (t = (x-mu)/sigma) inside a
            // branch condition and so is not available (`select` compares only data); this
            // algebraically equivalent form has no branch to avoid in the first place. Verified
            // against `scipy.stats.t.cdf` to machine precision as part of this stage's evidence.
            let student_t_u = |nu: E, t: E| (t.clone() / (nu + t.sq()).sqrt() + c(1.0)) / c(2.0);
            let (m_cdf, s_cdf, n_cdf) = (mu.clone(), sigma.clone(), nu.clone());
            let (m_sf, s_sf, n_sf) = (mu.clone(), sigma.clone(), nu.clone());
            let cdf = Cdf::new(
                move |x| {
                    let t = (x - m_cdf.clone()) / s_cdf.clone();
                    let half_nu = n_cdf.clone() / c(2.0);
                    let u = student_t_u(n_cdf.clone(), t);
                    u.ln_lgamma_ix(half_nu.clone(), half_nu)
                },
                move |x| {
                    let t = (x - m_sf.clone()) / s_sf.clone();
                    let half_nu = n_sf.clone() / c(2.0);
                    // S(t) = 1 - F(t) = I_{u(-t)}(nu/2, nu/2) by the a=b beta symmetry.
                    let u = student_t_u(n_sf.clone(), -t);
                    u.ln_lgamma_ix(half_nu.clone(), half_nu)
                },
            );
            (nll, Some(cdf), Some(mu))
        }
        F::Cauchy => {
            let (mu, sigma) = (p.p("mu"), p.p("sigma"));
            let z = z_of(&mu, &sigma);
            let nll = c(pi).ln() + sigma.clone().ln() + z.sq().log1p();
            let cdf = Cdf::standardised(
                move |x| (x - mu.clone()) / sigma.clone(),
                |z| (c(0.5) + z.atan() / c(std::f64::consts::PI)).ln(),
                |z| (c(0.5) - z.atan() / c(std::f64::consts::PI)).ln(),
            );
            (nll, Some(cdf), None)
        }
        F::DoubleExponential => {
            let (mu, sigma) = (p.p("mu"), p.p("sigma"));
            let nll = (c(2.0) * sigma.clone()).ln() + (y() - mu.clone()).abs() / sigma.clone();
            let m = mu.clone();
            let cdf = Cdf::standardised(
                move |x| (x - m.clone()) / sigma.clone(),
                |z| laplace_cdf(z).ln(),
                |z| laplace_cdf(-z).ln(),
            );
            (nll, Some(cdf), Some(mu))
        }
        F::Logistic => {
            let (mu, sigma) = (p.p("mu"), p.p("sigma"));
            let z = z_of(&mu, &sigma);
            let nll = sigma.clone().ln() + z.clone() + c(2.0) * (-z).softplus();
            let m = mu.clone();
            let cdf = Cdf::standardised(
                move |x| (x - m.clone()) / sigma.clone(),
                |z| -(-z).softplus(),
                |z| -z.softplus(),
            );
            (nll, Some(cdf), Some(mu))
        }
        F::Gumbel => {
            let (mu, beta) = (p.p("mu"), p.p("beta"));
            let z = z_of(&mu, &beta);
            let nll = beta.clone().ln() + z.clone() + (-z).exp();
            let (m, b) = (mu.clone(), beta.clone());
            let cdf = Cdf::standardised(
                move |x| (x - m.clone()) / b.clone(),
                |z| -(-z).exp(),
                |z| -neg_log_one_minus_exp_neg((-z).exp()),
            );
            let mean = mu + c(0.577_215_664_901_532_9) * beta;
            (nll, Some(cdf), Some(mean))
        }
        F::SkewNormal => {
            let (xi, omega, alpha) = (p.p("xi"), p.p("omega"), p.p("alpha"));
            let z = z_of(&xi, &omega);
            let nll = omega.clone().ln() + c(0.5) * z.clone().sq() + c(0.5 * ln_2pi())
                - c(std::f64::consts::LN_2)
                - (alpha.clone() * z).log_ndtr();
            let delta = alpha.clone() / (c(1.0) + alpha.clone().sq()).sqrt();
            let mean = xi.clone() + omega.clone() * delta * c((2.0 / pi).sqrt());
            let (xi_cdf, omega_cdf, alpha_cdf) = (xi.clone(), omega.clone(), alpha.clone());
            let (xi_sf, omega_sf, alpha_sf) = (xi, omega, alpha);
            // ln F(z) is the `ln_skew_normal_cdf` leaf (Phi - 2 Owen's T, evaluated region by
            // region to avoid cancellation), and by reflection S(z) = F(-z; -alpha).
            let cdf = Cdf::new(
                move |x| {
                    E(Expression::LnSkewNormalCdf {
                        z: boxed((x - xi_cdf.clone()) / omega_cdf.clone()),
                        alpha: boxed(alpha_cdf.clone()),
                    })
                },
                move |x| {
                    E(Expression::LnSkewNormalCdf {
                        z: boxed(-((x - xi_sf.clone()) / omega_sf.clone())),
                        alpha: boxed(-alpha_sf.clone()),
                    })
                },
            );
            (nll, Some(cdf), Some(mean))
        }
        F::Lognormal => {
            let (mu, sigma) = (p.p("mu"), p.p("sigma"));
            let ln_y = y().ln();
            let z = (ln_y.clone() - mu.clone()) / sigma.clone();
            let nll = ln_y + sigma.clone().ln() + c(0.5 * ln_2pi()) + c(0.5) * z.sq();
            let (m, sg) = (mu.clone(), sigma.clone());
            let cdf = Cdf::standardised(
                move |x| (x.ln() - m.clone()) / sg.clone(),
                E::log_ndtr,
                |z| (-z).log_ndtr(),
            );
            let mean = (mu + c(0.5) * sigma.sq()).exp();
            (nll, Some(cdf), Some(mean))
        }
        F::Gamma => {
            let (alpha, beta) = (p.p("alpha"), p.p("beta"));
            let nll = alpha.clone().lgamma()
                - alpha.clone() * beta.clone().ln()
                - (alpha.clone() - c(1.0)) * y().ln()
                + beta.clone() * y();
            let (a, b) = (alpha.clone(), beta.clone());
            let (a2, b2) = (alpha.clone(), beta.clone());
            let cdf = Cdf::new(
                move |x| a.clone().ln_lgamma_p(b.clone() * x),
                move |x| a2.clone().ln_lgamma_q(b2.clone() * x),
            );
            (nll, Some(cdf), Some(alpha / beta))
        }
        F::GammaMean => {
            let (mu, alpha) = (p.p("mu"), p.p("alpha"));
            let beta = alpha.clone() / mu.clone();
            let nll = alpha.clone().lgamma()
                - alpha.clone() * beta.clone().ln()
                - (alpha.clone() - c(1.0)) * y().ln()
                + beta.clone() * y();
            let (a, b) = (alpha.clone(), beta.clone());
            let cdf = Cdf::new(
                move |x| a.clone().ln_lgamma_p(b.clone() * x),
                move |x| alpha.clone().ln_lgamma_q(beta.clone() * x),
            );
            (nll, Some(cdf), Some(mu))
        }
        F::InvGamma => {
            let (alpha, beta) = (p.p("alpha"), p.p("beta"));
            let nll = alpha.clone().lgamma() - alpha.clone() * beta.clone().ln()
                + (alpha.clone() + c(1.0)) * y().ln()
                + beta.clone() / y();
            // X ~ InvGamma(alpha, beta) <=> 1/X ~ Gamma(alpha, rate=beta), so
            // P(X < x) = P(1/X > 1/x) = Q(alpha, beta/x) and P(X > x) = P(alpha, beta/x).
            let (a, b) = (alpha.clone(), beta.clone());
            let cdf = Cdf::new(
                move |x| a.clone().ln_lgamma_q(b.clone() / x),
                move |x| alpha.clone().ln_lgamma_p(beta.clone() / x),
            );
            (nll, Some(cdf), None)
        }
        F::ChiSquare => {
            let nu = p.p("nu");
            let half = nu.clone() / c(2.0);
            let nll = half.clone().lgamma() + half.clone() * c(std::f64::consts::LN_2)
                - (half.clone() - c(1.0)) * y().ln()
                + y() / c(2.0);
            // Chi-square(nu) = Gamma(shape=nu/2, rate=1/2).
            let h = half.clone();
            let cdf = Cdf::new(
                move |x| h.clone().ln_lgamma_p(x / c(2.0)),
                move |x| half.clone().ln_lgamma_q(x / c(2.0)),
            );
            (nll, Some(cdf), Some(nu))
        }
        F::Exponential => {
            let beta = p.p("beta");
            let nll = -beta.clone().ln() + beta.clone() * y();
            let b = beta.clone();
            let cdf = Cdf::new(
                {
                    let b = b.clone();
                    move |x| -neg_log_one_minus_exp_neg(b.clone() * x)
                },
                move |x| -(b.clone() * x),
            );
            (nll, Some(cdf), Some(beta.recip()))
        }
        F::Weibull => {
            let (alpha, sigma) = (p.p("alpha"), p.p("sigma"));
            let nll = -alpha.clone().ln() + alpha.clone() * sigma.clone().ln()
                - (alpha.clone() - c(1.0)) * y().ln()
                + (y() / sigma.clone()).pow(alpha.clone());
            let (a, sg) = (alpha.clone(), sigma.clone());
            let cumulative_hazard = move |x: E| (x / sg.clone()).pow(a.clone());
            let cdf = Cdf::new(
                {
                    let h = cumulative_hazard.clone();
                    move |x| -neg_log_one_minus_exp_neg(h(x))
                },
                move |x| -cumulative_hazard(x),
            );
            let mean = sigma * (c(1.0) + alpha.recip()).lgamma().exp();
            (nll, Some(cdf), Some(mean))
        }
        F::WeibullPh => {
            let (lambda, k) = (p.p("lambda"), p.p("k"));
            let cumulative_hazard = {
                let (lambda, k) = (lambda.clone(), k.clone());
                move |x: E| lambda.clone() * x.pow(k.clone())
            };
            let nll = -lambda.clone().ln() - k.clone().ln() - (k.clone() - c(1.0)) * y().ln()
                + cumulative_hazard(y());
            let cdf = Cdf::new(
                {
                    let h = cumulative_hazard.clone();
                    move |x| -neg_log_one_minus_exp_neg(h(x))
                },
                move |x| -cumulative_hazard(x),
            );
            let mean = lambda.pow(-k.clone().recip()) * (c(1.0) + k.recip()).lgamma().exp();
            (nll, Some(cdf), Some(mean))
        }
        F::Gompertz => {
            let (lambda, gamma) = (p.p("lambda"), p.p("gamma"));
            let cumulative_hazard = {
                let (lambda, gamma) = (lambda.clone(), gamma.clone());
                move |x: E| lambda.clone() * (gamma.clone() * x).expm1() / gamma.clone()
            };
            let nll = -lambda.ln() - gamma * y() + cumulative_hazard(y());
            let cdf = Cdf::new(
                {
                    let h = cumulative_hazard.clone();
                    move |x| -neg_log_one_minus_exp_neg(h(x))
                },
                move |x| -cumulative_hazard(x),
            );
            // The mean needs the exponential integral E1, which the grammar does not have.
            (nll, Some(cdf), None)
        }
        F::LogLogistic => {
            let (alpha, beta) = (p.p("alpha"), p.p("beta"));
            let log_odds = {
                let (alpha, beta) = (alpha.clone(), beta.clone());
                move |x: E| beta.clone() * (x.ln() - alpha.clone().ln())
            };
            let nll = -beta.clone().ln() + beta.clone() * alpha.ln() - (beta - c(1.0)) * y().ln()
                + c(2.0) * log_odds(y()).softplus();
            let cdf = Cdf::new(
                {
                    let u = log_odds.clone();
                    move |x| -(-u(x)).softplus()
                },
                move |x| -log_odds(x).softplus(),
            );
            // The mean exists only for `beta > 1`, so no closed form is offered.
            (nll, Some(cdf), None)
        }
        F::Frechet => {
            let (alpha, sigma) = (p.p("alpha"), p.p("sigma"));
            let nll = -alpha.clone().ln()
                + sigma.clone().ln()
                + (c(1.0) + alpha.clone()) * (y().ln() - sigma.clone().ln())
                + (y() / sigma.clone()).pow(-alpha.clone());
            let upper_tail_rate = move |x: E| (x / sigma.clone()).pow(-alpha.clone());
            let cdf = Cdf::new(
                {
                    let t = upper_tail_rate.clone();
                    move |x| -t(x)
                },
                move |x| -neg_log_one_minus_exp_neg(upper_tail_rate(x)),
            );
            (nll, Some(cdf), None)
        }
        F::Rayleigh => {
            let sigma = p.p("sigma");
            let nll =
                c(2.0) * sigma.clone().ln() - y().ln() + y().sq() / (c(2.0) * sigma.clone().sq());
            let sg = sigma.clone();
            let cumulative_hazard = move |x: E| x.sq() / (c(2.0) * sg.clone().sq());
            let cdf = Cdf::new(
                {
                    let h = cumulative_hazard.clone();
                    move |x| -neg_log_one_minus_exp_neg(h(x))
                },
                move |x| -cumulative_hazard(x),
            );
            let mean = sigma * c((pi / 2.0).sqrt());
            (nll, Some(cdf), Some(mean))
        }
        F::Pareto => {
            let (y_min, alpha) = (p.p("y_min"), p.p("alpha"));
            let nll = -alpha.clone().ln() - alpha.clone() * y_min.clone().ln()
                + (alpha.clone() + c(1.0)) * y().ln();
            let cumulative_hazard = move |x: E| alpha.clone() * (x / y_min.clone()).ln();
            let cdf = Cdf::new(
                {
                    let h = cumulative_hazard.clone();
                    move |x| -neg_log_one_minus_exp_neg(h(x))
                },
                move |x| -cumulative_hazard(x),
            );
            (nll, Some(cdf), None)
        }
        F::Beta => {
            let (alpha, beta) = (p.p("alpha"), p.p("beta"));
            let nll = alpha.clone().lbeta(beta.clone())
                - (alpha.clone() - c(1.0)) * y().ln()
                - (beta.clone() - c(1.0)) * (c(1.0) - y()).ln();
            let (a, b, a2, b2) = (alpha.clone(), beta.clone(), alpha.clone(), beta.clone());
            let cdf = Cdf::new(
                move |x| x.ln_lgamma_ix(a.clone(), b.clone()),
                move |x| (c(1.0) - x).ln_lgamma_ix(b2.clone(), a2.clone()),
            );
            (nll, Some(cdf), Some(alpha.clone() / (alpha + beta)))
        }
        F::BetaProportion => {
            let (mu, kappa) = (p.p("mu"), p.p("kappa"));
            let alpha = mu.clone() * kappa.clone();
            let beta = (c(1.0) - mu.clone()) * kappa;
            let nll = alpha.clone().lbeta(beta.clone())
                - (alpha.clone() - c(1.0)) * y().ln()
                - (beta.clone() - c(1.0)) * (c(1.0) - y()).ln();
            let (a, b, a2, b2) = (alpha.clone(), beta.clone(), alpha, beta);
            let cdf = Cdf::new(
                move |x| x.ln_lgamma_ix(a.clone(), b.clone()),
                move |x| (c(1.0) - x).ln_lgamma_ix(b2.clone(), a2.clone()),
            );
            (nll, Some(cdf), Some(mu))
        }
        F::Poisson => {
            let lambda = p.p("lambda");
            let nll = lambda.clone() - y() * lambda.clone().ln() + (y() + c(1.0)).lgamma();
            let lambda_for_cdf = lambda.clone();
            let lambda_for_sf = lambda.clone();
            // P(N <= k) = Q(k+1, lambda) (the standard Poisson/incomplete-gamma identity), so
            // P(Y < x) = P(Y <= x-1) = Q(x, lambda) and P(Y > x) = 1 - Q(x+1, lambda) = P(x+1, lambda),
            // both exact only at an integer `x` (checked by `require_integer_threshold`).
            let cdf = Cdf::new(
                move |x| {
                    let x = x.clone() + require_integer_threshold(x);
                    x.ln_lgamma_q(lambda_for_cdf.clone())
                },
                move |x| {
                    let x = x.clone() + require_integer_threshold(x);
                    (x + c(1.0)).ln_lgamma_p(lambda_for_sf.clone())
                },
            );
            (nll, Some(cdf), Some(lambda))
        }
        F::NegBinomial2 => {
            let (mu, phi) = (p.p("mu"), p.p("phi"));
            let log_pmf =
                (y() + phi.clone()).lgamma() - phi.clone().lgamma() - (y() + c(1.0)).lgamma()
                    + phi.clone() * (phi.clone() / (phi.clone() + mu.clone())).ln()
                    + y() * (mu.clone() / (phi.clone() + mu.clone())).ln();
            // P(Y <= k) = I_prob(phi, k+1), prob = phi/(phi+mu) (the standard negative-binomial/
            // incomplete-beta identity), so P(Y < x) = I_prob(phi, x) and
            // P(Y > x) = 1 - I_prob(phi, x+1) = I_{1-prob}(x+1, phi), both exact only at an
            // integer `x`.
            let prob = phi.clone() / (phi.clone() + mu.clone());
            let (phi_cdf, prob_cdf) = (phi.clone(), prob.clone());
            let (phi_sf, prob_sf) = (phi.clone(), prob);
            let cdf = Cdf::new(
                move |x| {
                    let x = x.clone() + require_integer_threshold(x);
                    prob_cdf.clone().ln_lgamma_ix(phi_cdf.clone(), x)
                },
                move |x| {
                    let x = x.clone() + require_integer_threshold(x);
                    (c(1.0) - prob_sf.clone()).ln_lgamma_ix(x + c(1.0), phi_sf.clone())
                },
            );
            (-log_pmf, Some(cdf), Some(mu))
        }
        F::Binomial => {
            let (n, theta) = (p.p("n"), p.p("theta"));
            let log_pmf = lchoose(n.clone(), y())
                + y() * theta.clone().ln_probability()
                + (n.clone() - y()) * theta.clone().ln_complement();
            // P(Y <= k) = I_{1-theta}(n-k, k+1) (the standard binomial/incomplete-beta identity), so
            // P(Y < x) = I_{1-theta}(n-x+1, x) and P(Y > x) = I_theta(x+1, n-x), both exact only at
            // an integer `x`.
            let (n_cdf, theta_cdf) = (n.clone(), theta.clone());
            let (n_sf, theta_sf) = (n.clone(), theta.clone());
            let cdf = Cdf::new(
                move |x| {
                    let x = x.clone() + require_integer_threshold(x);
                    (c(1.0) - theta_cdf.clone()).ln_lgamma_ix(n_cdf.clone() - x.clone() + c(1.0), x)
                },
                move |x| {
                    let x = x.clone() + require_integer_threshold(x);
                    theta_sf
                        .clone()
                        .ln_lgamma_ix(x.clone() + c(1.0), n_sf.clone() - x)
                },
            );
            (-log_pmf, Some(cdf), Some(n * theta))
        }
        F::Bernoulli => {
            let theta = p.p("theta");
            let log_pmf = y() * theta.clone().ln_probability()
                + (c(1.0) - y()) * theta.clone().ln_complement();
            let (theta_for_cdf, theta_for_sf) = (theta.clone(), theta.clone());
            let cdf = Cdf::new(
                move |x| bernoulli_log_cdf(theta_for_cdf.clone(), x),
                move |x| bernoulli_log_sf(theta_for_sf.clone(), x),
            );
            (-log_pmf, Some(cdf), Some(theta))
        }
        F::BetaBinomial => {
            let (n, alpha, beta) = (p.p("n"), p.p("alpha"), p.p("beta"));
            let pmf = {
                let (n, alpha, beta) = (n.clone(), alpha.clone(), beta.clone());
                move || {
                    lchoose(n.clone(), y())
                        + (y() + alpha.clone()).lbeta(n.clone() - y() + beta.clone())
                        - alpha.clone().lbeta(beta.clone())
                }
            };
            let cdf = finite_support_cdf(0, p.k("n") as i64, pmf.clone());
            (-pmf(), cdf, Some(n * alpha.clone() / (alpha + beta)))
        }
        F::Geometric => {
            let prob = p.p("p");
            let log_pmf = prob.clone().ln_probability() + y() * prob.clone().ln_complement();
            let prob_for_cdf = prob.clone();
            let prob_for_sf = prob.clone();
            let cdf = Cdf::new(
                move |x| geometric_log_cdf(prob_for_cdf.clone(), x),
                move |x| geometric_log_sf(prob_for_sf.clone(), x),
            );
            (-log_pmf, Some(cdf), Some((c(1.0) - prob.clone()) / prob))
        }
        F::ShiftedBinomial => {
            let (n, theta) = (p.p("n"), p.p("theta"));
            let pmf = {
                let (n, theta) = (n.clone(), theta.clone());
                move || {
                    let k = y() - c(1.0);
                    lchoose(n.clone(), k.clone())
                        + k.clone() * theta.clone().ln_probability()
                        + (n.clone() - k) * theta.clone().ln_complement()
                }
            };
            let cdf = finite_support_cdf(1, p.k("n") as i64 + 1, pmf.clone());
            (-pmf(), cdf, Some(c(1.0) + n * theta))
        }
        F::DiscreteUniform => {
            let (lower, upper) = (p.p("lower"), p.p("upper"));
            let nll = (upper.clone() - lower.clone() + c(1.0)).ln();
            let (lower_cdf, upper_cdf) = (lower.clone(), upper.clone());
            let (lower_sf, upper_sf) = (lower.clone(), upper.clone());
            let cdf = Cdf::new(
                move |x| discrete_uniform_log_cdf(lower_cdf.clone(), upper_cdf.clone(), x),
                move |x| discrete_uniform_log_sf(lower_sf.clone(), upper_sf.clone(), x),
            );
            (nll, Some(cdf), Some((lower + upper) / c(2.0)))
        }
        F::OrderedLogistic => ordered_logistic(p),
    }
}

/// `ln P(Y < x)` for `bernoulli(theta)` (support `{0, 1}`), at an integer `x` (checked by
/// `require_integer_threshold`): `0` for `x <= 0`, `1 - theta` for `x == 1`, `1` for `x >= 2`.
fn bernoulli_log_cdf(theta: E, x: E) -> E {
    let x = x.clone() + require_integer_threshold(x);
    let value = select_value(
        SelectComparison::Ge,
        c(0.0),
        x.clone(),
        c(0.0),
        select_value(SelectComparison::Ge, x, c(2.0), c(1.0), c(1.0) - theta),
    );
    value.ln()
}

/// `ln P(Y > x)` for `bernoulli(theta)`: `1` for `x < 0`, `theta` for `x == 0`, `0` for `x >= 1`.
fn bernoulli_log_sf(theta: E, x: E) -> E {
    let x = x.clone() + require_integer_threshold(x);
    let value = select_value(
        SelectComparison::Gt,
        c(0.0),
        x.clone(),
        c(1.0),
        select_value(SelectComparison::Ge, x, c(1.0), c(0.0), theta),
    );
    value.ln()
}

/// `ln P(Y < x)` for `geometric(prob)` (support `y >= 0` integer, `y` failures before the first
/// success): `1 - (1-prob)^x` for `x >= 0` (exact at every integer `x`, including `x = 0`, where it
/// is `0`), `0` for `x < 0` (the direct formula would otherwise go negative there).
fn geometric_log_cdf(prob: E, x: E) -> E {
    let x = x.clone() + require_integer_threshold(x);
    let formula = c(1.0) - (c(1.0) - prob).pow(x.clone());
    select_value(SelectComparison::Gt, c(0.0), x, c(0.0), formula).ln()
}

/// `ln P(Y > x)` for `geometric(prob)`: `(1-prob)^(x+1)` for `x >= -1` (exact at every integer
/// `x >= 0`, and at `x = -1`, where it is `1`), `1` for `x < -1`.
fn geometric_log_sf(prob: E, x: E) -> E {
    let x = x.clone() + require_integer_threshold(x);
    let formula = (c(1.0) - prob).pow(x.clone() + c(1.0));
    select_value(SelectComparison::Gt, c(-1.0), x, c(1.0), formula).ln()
}

/// `ln P(Y < x)` for `discrete_uniform(lower, upper)`: the pmf is uniform over the integers
/// `lower..=upper`, so `P(Y < x) = clamp((x - lower) / (upper - lower + 1), 0, 1)` is exact at
/// every integer `x` and the clamp handles both tails without a separate branch.
fn discrete_uniform_log_cdf(lower: E, upper: E, x: E) -> E {
    let x = x.clone() + require_integer_threshold(x);
    let count = upper - lower.clone() + c(1.0);
    ((x - lower) / count).max(c(0.0)).min(c(1.0)).ln()
}

/// `ln P(Y > x)` for `discrete_uniform(lower, upper)`: `clamp((upper - x) / (upper-lower+1), 0, 1)`.
fn discrete_uniform_log_sf(lower: E, upper: E, x: E) -> E {
    let x = x.clone() + require_integer_threshold(x);
    let count = upper.clone() - lower + c(1.0);
    ((upper - x) / count).max(c(0.0)).min(c(1.0)).ln()
}

fn ordered_logistic(p: &Params) -> Formulas {
    let eta = p.p("eta");
    let mut cutpoints = vec![p.p("c1")];
    let mut j = 2;
    while let Some(d) = p.exprs.get(&format!("d{j}")) {
        let previous = cutpoints.last().unwrap().clone();
        cutpoints.push(previous + d.clone());
        j += 1;
    }
    let k = cutpoints.len() + 1; // categories
                                 // nll by category, chosen on the data by a chain of data-only selects (only the taken branch
                                 // is evaluated, so an unattainable neighbouring category never contributes).
    let mut categories: Vec<E> = Vec::with_capacity(k);
    // Each category's log probability in a form finite at every finite linear predictor (issue
    // #443): an end category's `ln expit(u) = -softplus(-u)`, and an interior one's
    // `ln(expit(u) - expit(l)) = ln(-expm1(l - u)) - softplus(-u) - softplus(l)` (`u > l`), where
    // the difference of two `expit`s both rounding to 0 or 1 gave `ln 0`.
    categories.push(
        -(cutpoints[0].clone() - eta.clone())
            .expit()
            .ln_probability(),
    );
    for m in 1..k - 1 {
        let upper = cutpoints[m].clone() - eta.clone();
        let lower = cutpoints[m - 1].clone() - eta.clone();
        categories.push(
            -((-(lower.clone() - upper.clone()).expm1()).ln()
                - (-upper).softplus()
                - lower.softplus()),
        );
    }
    categories.push(
        -(eta.clone() - cutpoints[k - 2].clone())
            .expit()
            .ln_probability(),
    );
    let mut nll = categories.pop().unwrap();
    for (index, category) in categories.into_iter().enumerate().rev() {
        nll = E(Expression::Select {
            cmp: SelectComparison::Eq,
            smoothing: None,
            lhs: boxed(y()),
            rhs: boxed(c((index + 1) as f64)),
            then: boxed(category),
            otherwise: boxed(nll),
        });
    }
    // P(Y < x) = P(Y <= x-1) = expit(c_{x-1} - eta) for 2 <= x <= K, `0` below and `1` above;
    // P(Y > x) = expit(eta - c_x) for 1 <= x <= K-1, `1` below and `0` above. Each is a chain of
    // data-only selects over the (compile-time) category count, in log form (`-softplus`).
    let kf = k as f64;
    // E[Y] = sum_m m P(Y = m) = 1 + sum_{m=1}^{K-1} P(Y > m) = 1 + sum_m expit(eta - c_m), exact
    // (issue #422): an ordered item's expected category, never its linear predictor.
    let mut mean = c(1.0);
    for cut in &cutpoints {
        mean = mean + (eta.clone() - cut.clone()).expit();
    }
    let (cut_cdf, eta_cdf) = (cutpoints.clone(), eta.clone());
    let (cut_sf, eta_sf) = (cutpoints, eta);
    let cdf = Cdf::new(
        move |x| {
            let x = x.clone() + require_integer_threshold(x);
            let mut value = c(0.0);
            for m in (1..k).rev() {
                let log_f = -(eta_cdf.clone() - cut_cdf[m - 1].clone()).softplus();
                value = select_value(
                    SelectComparison::Eq,
                    x.clone(),
                    c((m + 1) as f64),
                    log_f,
                    value,
                );
            }
            let above = select_value(SelectComparison::Ge, x.clone(), c(kf + 1.0), c(0.0), value);
            select_value(SelectComparison::Ge, c(1.0), x.clone(), ln_zero(x), above)
        },
        move |x| {
            let x = x.clone() + require_integer_threshold(x);
            let mut value = ln_zero(x.clone());
            for m in (1..k).rev() {
                let log_s = -(cut_sf[m - 1].clone() - eta_sf.clone()).softplus();
                value = select_value(SelectComparison::Eq, x.clone(), c(m as f64), log_s, value);
            }
            select_value(SelectComparison::Gt, c(1.0), x, c(0.0), value)
        },
    );
    (nll, Some(cdf), Some(mean))
}

/// `ln 0` as a data-dependent value: a censoring threshold outside the support carries no
/// probability, which is a record error exactly as for `bernoulli`'s step-function CDF.
fn ln_zero(x: E) -> E {
    select_value(SelectComparison::Eq, x.clone(), x, c(0.0), c(1.0)).ln()
}

/// Most support points a finite-sum CDF unrolls into the expression graph.
const FINITE_SUPPORT_CDF_LIMIT: i64 = 512;

/// `Cdf` of a discrete family on the integers `lower..=upper`, from its own log-pmf (`log_pmf`
/// reads the observation leaf): `ln P(Y < x) = ln sum_{k < x} pmf(k)` and
/// `ln P(Y > x) = ln sum_{k > x} pmf(k)`, each formed as a shifted log-sum-exp so a tail whose pmf
/// underflows in natural scale stays finite. `x` outside the support that carries no mass is a
/// record error. `None` (censoring rejected explicitly) when the support exceeds
/// `FINITE_SUPPORT_CDF_LIMIT` points, since each is a node of the compiled graph.
fn finite_support_cdf(
    lower: i64,
    upper: i64,
    log_pmf: impl Fn() -> E + Clone + 'static,
) -> Option<Cdf> {
    if upper - lower + 1 > FINITE_SUPPORT_CDF_LIMIT {
        return None;
    }
    let terms: Rc<Vec<(f64, E)>> = Rc::new(
        (lower..=upper)
            .map(|k| (k as f64, at_point(k as f64, &log_pmf)))
            .collect(),
    );
    // `ln sum_{k in mask} exp(l_k)` over the terms whose `keep(k)` holds on the data value `x`.
    fn masked_log_sum(terms: &[(f64, E)], x: &E, keep_below: bool) -> E {
        let pick = |k: f64, l: &E, otherwise: E| {
            let (cmp, lhs, rhs) = if keep_below {
                (SelectComparison::Gt, x.clone(), c(k))
            } else {
                (SelectComparison::Gt, c(k), x.clone())
            };
            select_value(cmp, lhs, rhs, l.clone(), otherwise)
        };
        let mut shift = c(-1e300);
        for (k, l) in terms {
            shift = shift.max(pick(*k, l, c(-1e300)));
        }
        let mut sum = c(0.0);
        for (k, l) in terms {
            sum = sum + pick(*k, &(l.clone() - shift.clone()).exp(), c(0.0));
        }
        shift + sum.ln()
    }
    let below = Rc::clone(&terms);
    let above = terms;
    Some(Cdf::new(
        move |x| {
            let x = x.clone() + require_integer_threshold(x);
            select_value(
                SelectComparison::Ge,
                c(lower as f64),
                x.clone(),
                ln_zero(x.clone()),
                masked_log_sum(&below, &x, true),
            )
        },
        move |x| {
            let x = x.clone() + require_integer_threshold(x);
            select_value(
                SelectComparison::Ge,
                x.clone(),
                c(upper as f64),
                ln_zero(x.clone()),
                masked_log_sum(&above, &x, false),
            )
        },
    ))
}

/// The conditions a value must satisfy to lie in the family's support.
fn support_conditions(family: DistributionFamily, p: &Params) -> Vec<Cond> {
    use DistributionFamily as F;
    match family {
        F::Normal
        | F::StudentT
        | F::Cauchy
        | F::DoubleExponential
        | F::Logistic
        | F::Gumbel
        | F::SkewNormal => vec![],
        F::Lognormal
        | F::Gamma
        | F::GammaMean
        | F::InvGamma
        | F::ChiSquare
        | F::Weibull
        | F::WeibullPh
        | F::Gompertz
        | F::LogLogistic
        | F::Frechet
        | F::Rayleigh => vec![cond_gt(y(), c(0.0))],
        F::Exponential => vec![cond_ge(y(), c(0.0))],
        F::Pareto => vec![cond_ge(y(), c(p.k("y_min")))],
        F::Beta | F::BetaProportion => vec![cond_gt(y(), c(0.0)), cond_gt(c(1.0), y())],
        F::Poisson | F::NegBinomial2 | F::Geometric => {
            vec![cond_ge(y(), c(0.0)), cond_integer()]
        }
        F::Binomial | F::BetaBinomial => vec![
            cond_ge(y(), c(0.0)),
            cond_ge(c(p.k("n")), y()),
            cond_integer(),
        ],
        F::Bernoulli => vec![cond_ge(y(), c(0.0)), cond_ge(c(1.0), y()), cond_integer()],
        F::ShiftedBinomial => vec![
            cond_ge(y(), c(1.0)),
            cond_ge(c(p.k("n") + 1.0), y()),
            cond_integer(),
        ],
        F::DiscreteUniform => vec![
            cond_ge(y(), c(p.k("lower"))),
            cond_ge(c(p.k("upper")), y()),
            cond_integer(),
        ],
        F::OrderedLogistic => {
            let mut categories = 2.0;
            while p.exprs.contains_key(&format!("d{}", categories as usize)) {
                categories += 1.0;
            }
            // `categories` counts c1..c_{K-1} plus one: K categories.
            vec![
                cond_ge(y(), c(1.0)),
                cond_ge(c(categories), y()),
                cond_integer(),
            ]
        }
    }
}

/// Fisher information of the prediction-bound parameter `name`, where a closed form is known.
fn parameter_information(family: DistributionFamily, name: &str, p: &Params) -> Option<E> {
    use DistributionFamily as F;
    let info = match (family, name) {
        (F::Normal | F::Lognormal | F::DoubleExponential, "mu") => p.p("sigma").sq().recip(),
        (F::Normal | F::Lognormal, "sigma") => c(2.0) / p.p("sigma").sq(),
        (F::StudentT, "mu") => {
            let nu = p.p("nu");
            (nu.clone() + c(1.0)) / ((nu + c(3.0)) * p.p("sigma").sq())
        }
        (F::Cauchy, "mu") => c(0.5) / p.p("sigma").sq(),
        (F::Logistic, "mu") => (c(3.0) * p.p("sigma").sq()).recip(),
        (F::Gumbel, "mu") => p.p("beta").sq().recip(),
        (F::Gamma, "beta") => p.p("alpha") / p.p("beta").sq(),
        (F::InvGamma, "beta") => p.p("alpha") / p.p("beta").sq(),
        (F::GammaMean, "mu") => p.p("alpha") / p.p("mu").sq(),
        (F::Exponential, "beta") => p.p("beta").sq().recip(),
        (F::Weibull | F::Frechet, "sigma") => p.p("alpha").sq() / p.p("sigma").sq(),
        (F::Rayleigh, "sigma") => c(4.0) / p.p("sigma").sq(),
        // `lambda * y^k ~ Exp(1)` (Weibull-PH) and `H(T) ~ Exp(1)` (Gompertz), so the score in
        // `lambda` is `(1 - Exp(1)) / lambda` with variance `1 / lambda^2`.
        (F::WeibullPh | F::Gompertz, "lambda") => p.p("lambda").sq().recip(),
        // The log-logistic score in the scale is `(beta / alpha)(2 F(Y) - 1)`, `F(Y) ~ U(0, 1)`.
        (F::LogLogistic, "alpha") => p.p("beta").sq() / (c(3.0) * p.p("alpha").sq()),
        (F::Pareto, "alpha") => p.p("alpha").sq().recip(),
        (F::Poisson, "lambda") => p.p("lambda").recip(),
        // Var(ln Y) for Y ~ Gamma(shape=a) is trigamma(a) regardless of rate, and chi-square(nu) =
        // Gamma(shape=nu/2, rate=1/2); the nll's score in nu is `0.5 * (digamma(nu/2) + ln2 - ln y)`,
        // an unbiased estimator of 0 (E[ln Y] = digamma(nu/2) + ln2), so its variance is
        // `0.25 * trigamma(nu/2)`.
        (F::ChiSquare, "nu") => c(0.25) * (p.p("nu") / c(2.0)).trigamma(),
        // Beta(alpha,beta): the nll's score in alpha is `digamma(alpha)-digamma(alpha+beta)-ln(y)`,
        // an unbiased estimator of 0 (E[ln Y] = digamma(alpha)-digamma(alpha+beta)); its variance is
        // Var(ln Y) = trigamma(alpha) - trigamma(alpha+beta) (standard Beta-distribution identity).
        // Symmetric in beta.
        (F::Beta, "alpha") => {
            let (alpha, beta) = (p.p("alpha"), p.p("beta"));
            alpha.clone().trigamma() - (alpha + beta).trigamma()
        }
        (F::Beta, "beta") => {
            let (alpha, beta) = (p.p("alpha"), p.p("beta"));
            beta.clone().trigamma() - (alpha + beta).trigamma()
        }
        // BetaProportion(mu,kappa), alpha=mu*kappa, beta=(1-mu)*kappa: the nll's score in mu is
        // `kappa*(digamma(alpha)-digamma(beta)-ln(y)+ln(1-y))`, an unbiased estimator of 0; its
        // variance is `kappa^2 * Var(ln Y - ln(1-Y)) = kappa^2 * (trigamma(alpha)+trigamma(beta))`
        // (Cov(ln Y, ln(1-Y)) = -trigamma(alpha+beta) cancels the cross term exactly).
        (F::BetaProportion, "mu") => {
            let (mu, kappa) = (p.p("mu"), p.p("kappa"));
            let alpha = mu.clone() * kappa.clone();
            let beta = (c(1.0) - mu) * kappa.clone();
            kappa.sq() * (alpha.trigamma() + beta.trigamma())
        }
        (F::NegBinomial2, "mu") => {
            let (mu, phi) = (p.p("mu"), p.p("phi"));
            phi.clone() / (mu.clone() * (mu + phi))
        }
        (F::Binomial | F::ShiftedBinomial, "theta") => {
            let theta = p.p("theta");
            p.p("n") / (theta.clone() * (c(1.0) - theta))
        }
        (F::Bernoulli, "theta") => {
            let theta = p.p("theta");
            (theta.clone() * (c(1.0) - theta)).recip()
        }
        (F::Geometric, "p") => {
            let prob = p.p("p");
            (prob.clone().sq() * (c(1.0) - prob)).recip()
        }
        _ => return None,
    };
    Some(info)
}

/// The Fisher weight for the prediction: `I(param) * (d param / d prediction)^2`.
fn fisher(
    family: DistributionFamily,
    p: &Params,
    prediction_bound: &[(String, ParameterLink)],
) -> std::result::Result<E, &'static str> {
    let [(name, link)] = prediction_bound else {
        return Err(if prediction_bound.is_empty() {
            "the prediction is not bound to any parameter"
        } else {
            "the prediction is bound to more than one parameter"
        });
    };
    let info = parameter_information(family, name, p).ok_or(
        "no closed-form Fisher information is known for this family and prediction-bound parameter",
    )?;
    let value = p.p(name);
    let jacobian = match link {
        ParameterLink::Identity => c(1.0),
        ParameterLink::Log => value,
        ParameterLink::Logit => value.clone() * (c(1.0) - value),
    };
    Ok(info * jacobian.sq())
}

/// Checks that each residual-bound parameter exists, has `role: residual`, and declares a domain
/// inside the family parameter's admissible set.
pub fn validate_residual_bindings(
    family: DistributionFamily,
    bindings: &BTreeMap<String, ParameterBinding>,
    parameters: &[crate::PopulationParameter],
) -> Result<()> {
    let specs = family.param_specs(bindings)?;
    for spec in specs {
        if let Some(ParameterBinding::Shifted {
            shift: TermCoefficient::Residual { id },
            ..
        }) = bindings.get(&spec.name)
        {
            let parameter = parameters.iter().find(|p| p.id == *id).ok_or_else(|| {
                MantraError::Validation(format!(
                    "distribution {} parameter {} has a shift referencing undeclared parameter {}",
                    family.name(),
                    spec.name,
                    id.0
                ))
            })?;
            if parameter.role != ParameterRole::Residual {
                return Err(MantraError::Validation(format!(
                    "shift {} must have role 'residual'",
                    id.0
                )));
            }
            // Any domain is legal: the shift is just a number added to the prediction, and its own
            // chart (log for a positive shift, identity for a real one) carries the derivatives.
            continue;
        }
        if let Some(ParameterBinding::Shifted { .. }) = bindings.get(&spec.name) {
            continue;
        }
        if let Some(ParameterBinding::Lagged { terms, .. }) = bindings.get(&spec.name) {
            for term in terms {
                let TermCoefficient::Residual { id } = &term.coefficient else {
                    continue;
                };
                let parameter = parameters.iter().find(|p| p.id == *id).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "distribution {} parameter {} has a lag term referencing undeclared \
parameter {}",
                        family.name(),
                        spec.name,
                        id.0
                    ))
                })?;
                if parameter.role != ParameterRole::Residual {
                    return Err(MantraError::Validation(format!(
                        "lag-term coefficient {} must have role 'residual'",
                        id.0
                    )));
                }
                if parameter.domain != ParameterDomain::Real {
                    return Err(MantraError::Validation(format!(
                        "lag-term coefficient {} is a real number and must declare domain 'real', \
not {:?}",
                        id.0, parameter.domain
                    )));
                }
            }
            continue;
        }
        // A support-shaping parameter bound to a residual is reported by `build`, with the reason.
        let Some(ParameterBinding::Residual { id }) =
            bindings.get(&spec.name).filter(|_| !spec.constant_only)
        else {
            continue;
        };
        let parameter = parameters.iter().find(|p| p.id == *id).ok_or_else(|| {
            MantraError::Validation(format!(
                "distribution {} parameter {} references undeclared parameter {}",
                family.name(),
                spec.name,
                id.0
            ))
        })?;
        if parameter.role != ParameterRole::Residual {
            return Err(MantraError::Validation(format!(
                "distribution {} parameter {} is bound to {}, which must have role 'residual'",
                family.name(),
                spec.name,
                id.0
            )));
        }
        if !spec.domain.admits_declared(&parameter.domain) {
            return Err(MantraError::Validation(format!(
                "distribution {} parameter {} must be {}, but residual parameter {} declares \
domain {:?}",
                family.name(),
                spec.name,
                spec.domain.describe(),
                id.0,
                parameter.domain
            )));
        }
    }
    Ok(())
}

/// The residual parameter ids a distribution binds, in canonical family-parameter order (the
/// order `resolve_likelihood` lays residual coordinates out in): a `residual` binding's id, or a
/// `lagged` binding's coefficient ids in term order.
pub fn residual_ids(
    family: DistributionFamily,
    bindings: &BTreeMap<String, ParameterBinding>,
) -> Vec<SemanticId> {
    let mut ids = Vec::new();
    for spec in family.param_specs(bindings).unwrap_or_default() {
        match bindings.get(&spec.name) {
            Some(ParameterBinding::Residual { id }) => ids.push(id.clone()),
            Some(ParameterBinding::Shifted {
                shift: TermCoefficient::Residual { id },
                ..
            }) => ids.push(id.clone()),
            Some(ParameterBinding::Lagged { terms, .. }) => {
                for term in terms {
                    if let TermCoefficient::Residual { id } = &term.coefficient {
                        ids.push(id.clone());
                    }
                }
            }
            _ => {}
        }
    }
    ids
}

/// True when any binding carries a lag term.
pub fn has_lagged_binding(bindings: &BTreeMap<String, ParameterBinding>) -> bool {
    bindings
        .values()
        .any(|binding| matches!(binding, ParameterBinding::Lagged { .. }))
}

/// The canonical-order binding list of a validated distribution, resolved against `residual_ids`.
pub(crate) fn compiled_bindings(
    family: DistributionFamily,
    bindings: &BTreeMap<String, ParameterBinding>,
) -> Vec<crate::CompiledBinding> {
    compiled_bindings_at(family, bindings, &residual_ids(family, bindings), 0)
}

/// [`compiled_bindings`] with residual indices measured in `ids` (a wider residual layout that
/// contains this distribution's own ids) and shifted by `offset`.
pub(crate) fn compiled_bindings_at(
    family: DistributionFamily,
    bindings: &BTreeMap<String, ParameterBinding>,
    ids: &[SemanticId],
    offset: usize,
) -> Vec<crate::CompiledBinding> {
    let index_of = |id: &SemanticId| offset + ids.iter().position(|r| r == id).unwrap();
    family
        .param_specs(bindings)
        .unwrap_or_default()
        .iter()
        .map(|spec| match &bindings[&spec.name] {
            ParameterBinding::Prediction { link } => crate::CompiledBinding::Prediction(*link),
            ParameterBinding::Shifted { link, shift } => crate::CompiledBinding::Shifted {
                link: *link,
                shift: match shift {
                    TermCoefficient::Residual { id } => {
                        crate::CompiledLagCoefficient::Residual(index_of(id))
                    }
                    TermCoefficient::Constant { value } => {
                        crate::CompiledLagCoefficient::Constant(*value)
                    }
                },
            },
            ParameterBinding::Lagged { link, terms } => crate::CompiledBinding::Lagged {
                link: *link,
                terms: terms
                    .iter()
                    .map(|term| crate::CompiledLagTerm {
                        source: term.source,
                        transform: term.transform,
                        coefficient: match &term.coefficient {
                            TermCoefficient::Residual { id } => {
                                crate::CompiledLagCoefficient::Residual(index_of(id))
                            }
                            TermCoefficient::Constant { value } => {
                                crate::CompiledLagCoefficient::Constant(*value)
                            }
                        },
                    })
                    .collect(),
            },
            ParameterBinding::Residual { id } => crate::CompiledBinding::Residual(index_of(id)),
            ParameterBinding::Constant { value } => crate::CompiledBinding::Constant(*value),
        })
        .collect()
}

#[cfg(test)]
mod censoring_tests {
    //! Issue #82, stage 8b: the "free" elementary-CDF censoring wins (`bernoulli`, `geometric`,
    //! `discrete_uniform`) need no incomplete-gamma/-beta machinery, so they get their own compact
    //! closed-form checks here rather than waiting on the full scipy-grid validation slice
    //! (`validation/likelihood_library/`, regenerated separately by `just validation`).
    use super::*;
    use crate::{special_functions, CensoringLimits};

    fn eval(expression: &Expression, limits: CensoringLimits) -> f64 {
        crate::evaluate_likelihood_expression(
            expression,
            &BTreeMap::new(),
            &BTreeMap::new(),
            0.3, // arbitrary prediction; only relevant where a parameter binds to it
            None,
            limits,
        )
        .unwrap()
    }

    fn eval_err(expression: &Expression, limits: CensoringLimits) -> bool {
        crate::evaluate_likelihood_expression(
            expression,
            &BTreeMap::new(),
            &BTreeMap::new(),
            0.3,
            None,
            limits,
        )
        .is_err()
    }

    #[test]
    fn bernoulli_censoring_matches_the_closed_form_step_function() {
        let bindings = BTreeMap::from([(
            "theta".to_string(),
            ParameterBinding::Constant { value: 0.3 },
        )]);
        let built = build(DistributionFamily::Bernoulli, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();

        // P(Y < 1) = 1 - theta = 0.7.
        assert!(
            (eval(&left, CensoringLimits::new(Some(1.0), None)) - (-math::ln(0.7_f64))).abs()
                < 1e-12
        );
        // P(Y > 0) = theta = 0.3.
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(0.0))) - (-math::ln(0.3_f64))).abs()
                < 1e-12
        );
        // A non-integer threshold is an explicit record error, not a silently interpolated value.
        assert!(eval_err(&left, CensoringLimits::new(Some(0.5), None)));
    }

    #[test]
    fn geometric_censoring_matches_the_closed_form_step_function() {
        let bindings =
            BTreeMap::from([("p".to_string(), ParameterBinding::Constant { value: 0.25 })]);
        let built = build(DistributionFamily::Geometric, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();

        // P(Y < 3) = 1 - (1-p)^3 = 1 - 0.75^3 = 0.578125.
        let expected_left = 1.0 - 0.75_f64.powi(3);
        assert!(
            (eval(&left, CensoringLimits::new(Some(3.0), None)) - (-math::ln(expected_left))).abs()
                < 1e-12
        );
        // P(Y > 3) = (1-p)^4 = 0.75^4 = 0.31640625.
        let expected_right = 0.75_f64.powi(4);
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(3.0))) - (-math::ln(expected_right)))
                .abs()
                < 1e-12
        );
        assert!(eval_err(&left, CensoringLimits::new(Some(2.5), None)));
    }

    #[test]
    fn every_parameter_of_every_family_has_a_meaning_and_no_other_name_does() {
        // A family added to `ALL` without meanings fails here (issue #407): the review reads
        // these, never an author's identifier.
        let cutpoints: BTreeMap<String, ParameterBinding> = ["d2", "d3"]
            .into_iter()
            .map(|d| (d.to_string(), ParameterBinding::Constant { value: 1.0 }))
            .collect();
        for family in DistributionFamily::ALL {
            for spec in family.param_specs(&cutpoints).unwrap() {
                assert!(
                    family.parameter_meaning(&spec.name).is_some(),
                    "{family:?}.{} has no meaning",
                    spec.name
                );
            }
            assert_eq!(family.parameter_meaning("not_a_parameter"), None);
        }
        assert_eq!(
            DistributionFamily::Normal.parameter_meaning("sigma"),
            Some("sd")
        );
        assert_eq!(
            DistributionFamily::Lognormal.parameter_meaning("sigma"),
            Some("sd_of_log")
        );
        assert_eq!(
            DistributionFamily::OrderedLogistic.parameter_meaning("d1"),
            None
        );
        assert!(DistributionFamily::NegBinomial2
            .parameter_meaning("phi")
            .unwrap()
            .contains("mu^2 / phi"));
    }

    #[test]
    fn discrete_uniform_censoring_matches_the_closed_form_ramp() {
        let bindings = BTreeMap::from([
            (
                "lower".to_string(),
                ParameterBinding::Constant { value: 1.0 },
            ),
            (
                "upper".to_string(),
                ParameterBinding::Constant { value: 10.0 },
            ),
        ]);
        let built = build(DistributionFamily::DiscreteUniform, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();
        let interval = built.interval_censored_nll.unwrap();

        // Uniform over {1, ..., 10}: P(Y < 4) = (4-1)/10 = 0.3.
        assert!(
            (eval(&left, CensoringLimits::new(Some(4.0), None)) - (-math::ln(0.3_f64))).abs()
                < 1e-12
        );
        // P(Y > 7) = (10-7)/10 = 0.3.
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(7.0))) - (-math::ln(0.3_f64))).abs()
                < 1e-12
        );
        // P(4 < Y < 8)... i.e. interval contribution for lloq=4, uloq=8: P(4<=Y<8) here reads as
        // -[ln F(8) + ln(1 - F(4)/F(8))] = -ln(F(8) - F(4)) = -ln(0.7 - 0.3) = -ln(0.4).
        assert!(
            (eval(&interval, CensoringLimits::new(Some(4.0), Some(8.0))) - (-math::ln(0.4_f64)))
                .abs()
                < 1e-9
        );
        assert!(eval_err(&left, CensoringLimits::new(Some(3.5), None)));
    }

    /// Reference values below are `scipy.stats`/`scipy.special` (`gamma`, `invgamma`, `chi2`,
    /// `poisson`, `gammainc`/`gammaincc`) at the same parameters, computed independently of this
    /// crate — issue #82, stage 8c.
    #[test]
    fn gamma_censoring_matches_scipy() {
        let bindings = BTreeMap::from([
            (
                "alpha".to_string(),
                ParameterBinding::Constant { value: 2.5 },
            ),
            (
                "beta".to_string(),
                ParameterBinding::Constant { value: 1.5 },
            ),
        ]);
        let built = build(DistributionFamily::Gamma, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();
        // scipy.stats.gamma(2.5, scale=1/1.5): cdf(3) = 0.8909358420502275, sf(3) = 0.10906415794977249.
        assert!(
            (eval(&left, CensoringLimits::new(Some(3.0), None))
                - (-math::ln(0.890_935_842_050_227_5_f64)))
            .abs()
                < 1e-10
        );
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(3.0)))
                - (-math::ln(0.109_064_157_949_772_49_f64)))
            .abs()
                < 1e-10
        );
    }

    #[test]
    fn gamma_mean_censoring_matches_scipy() {
        let bindings = BTreeMap::from([
            ("mu".to_string(), ParameterBinding::Constant { value: 4.0 }),
            (
                "alpha".to_string(),
                ParameterBinding::Constant { value: 2.5 },
            ),
        ]);
        let built = build(DistributionFamily::GammaMean, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        // scipy.stats.gamma(2.5, scale=1/(2.5/4.0)).cdf(5) = 0.7173527034059329.
        assert!(
            (eval(&left, CensoringLimits::new(Some(5.0), None))
                - (-math::ln(0.717_352_703_405_932_9_f64)))
            .abs()
                < 1e-10
        );
    }

    #[test]
    fn inv_gamma_censoring_matches_scipy() {
        let bindings = BTreeMap::from([
            (
                "alpha".to_string(),
                ParameterBinding::Constant { value: 3.0 },
            ),
            (
                "beta".to_string(),
                ParameterBinding::Constant { value: 2.0 },
            ),
        ]);
        let built = build(DistributionFamily::InvGamma, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();
        // scipy.stats.invgamma(3.0, scale=2.0): cdf(1.5) = 0.8493685561506752, sf(1.5) = 0.15063144384932478.
        assert!(
            (eval(&left, CensoringLimits::new(Some(1.5), None))
                - (-math::ln(0.849_368_556_150_675_2_f64)))
            .abs()
                < 1e-10
        );
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(1.5)))
                - (-math::ln(0.150_631_443_849_324_78_f64)))
            .abs()
                < 1e-9
        );
    }

    #[test]
    fn chi_square_censoring_matches_scipy() {
        let bindings =
            BTreeMap::from([("nu".to_string(), ParameterBinding::Constant { value: 5.0 })]);
        let built = build(DistributionFamily::ChiSquare, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();
        // scipy.stats.chi2(5): cdf(3) = 0.3000141641213724, sf(3) = 0.6999858358786276.
        assert!(
            (eval(&left, CensoringLimits::new(Some(3.0), None))
                - (-math::ln(0.300_014_164_121_372_4_f64)))
            .abs()
                < 1e-9
        );
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(3.0)))
                - (-math::ln(0.699_985_835_878_627_6_f64)))
            .abs()
                < 1e-9
        );
    }

    #[test]
    fn chi_square_fisher_weight_matches_trigamma() {
        // Only a prediction-bound parameter gets a Fisher weight, so `nu` must be prediction-bound
        // here (unlike the constant-bound censoring check above, which needs no Fisher weight).
        let bindings = BTreeMap::from([(
            "nu".to_string(),
            ParameterBinding::Prediction {
                link: ParameterLink::Log,
            },
        )]);
        let built = build(DistributionFamily::ChiSquare, &bindings).unwrap();
        let fisher_weight = built.fisher_weight.unwrap();
        let nu = 5.0_f64;
        // The Fisher weight is for the *prediction*, so the log link's Jacobian (d nu / d
        // prediction = nu) is squared in: I(prediction) = I(nu) * nu^2.
        let expected = 0.25 * special_functions::polygamma(1, nu / 2.0) * nu * nu;
        let value = crate::evaluate_likelihood_expression(
            &fisher_weight,
            &BTreeMap::new(),
            &BTreeMap::new(),
            math::ln(nu), // prediction = ln(nu) under the log link
            None,
            CensoringLimits::NONE,
        )
        .unwrap();
        assert!((value - expected).abs() < 1e-9);
    }

    #[test]
    fn poisson_censoring_matches_scipy_and_requires_an_integer_threshold() {
        let bindings = BTreeMap::from([(
            "lambda".to_string(),
            ParameterBinding::Constant { value: 4.0 },
        )]);
        let built = build(DistributionFamily::Poisson, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();
        // scipy.stats.poisson(4): P(Y<3) = cdf(2) = 0.2381033055535443, P(Y>3) = sf(3) = 0.566529879633291.
        assert!(
            (eval(&left, CensoringLimits::new(Some(3.0), None))
                - (-math::ln(0.238_103_305_553_544_3_f64)))
            .abs()
                < 1e-10
        );
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(3.0)))
                - (-math::ln(0.566_529_879_633_291_f64)))
            .abs()
                < 1e-9
        );
        assert!(eval_err(&left, CensoringLimits::new(Some(2.5), None)));
    }

    /// Reference values below are `scipy.stats`/`scipy.special` at the same parameters, computed
    /// independently of this crate — issue #82, stage 8d.
    #[test]
    fn beta_censoring_and_fisher_weight_match_scipy_and_trigamma() {
        let bindings = BTreeMap::from([
            (
                "alpha".to_string(),
                ParameterBinding::Constant { value: 2.0 },
            ),
            (
                "beta".to_string(),
                ParameterBinding::Constant { value: 5.0 },
            ),
        ]);
        let built = build(DistributionFamily::Beta, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();
        // scipy.stats.beta(2,5): cdf(0.3) = 0.5798250000000003, sf(0.3) = 0.4201749999999998.
        assert!(
            (eval(&left, CensoringLimits::new(Some(0.3), None))
                - (-math::ln(0.579_825_000_000_000_3_f64)))
            .abs()
                < 1e-10
        );
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(0.3)))
                - (-math::ln(0.420_174_999_999_999_8_f64)))
            .abs()
                < 1e-10
        );

        // Fisher weight: I(alpha) = trigamma(alpha) - trigamma(alpha+beta), on a prediction-bound
        // alpha (only a prediction-bound parameter gets a Fisher weight); the log link's Jacobian
        // (d alpha / d prediction = alpha) is squared in.
        let bindings_pred = BTreeMap::from([
            (
                "alpha".to_string(),
                ParameterBinding::Prediction {
                    link: ParameterLink::Log,
                },
            ),
            (
                "beta".to_string(),
                ParameterBinding::Constant { value: 5.0 },
            ),
        ]);
        let built_pred = build(DistributionFamily::Beta, &bindings_pred).unwrap();
        let fisher_weight = built_pred.fisher_weight.unwrap();
        let alpha = 2.0_f64;
        let beta_param = 5.0_f64;
        let expected = (special_functions::polygamma(1, alpha)
            - special_functions::polygamma(1, alpha + beta_param))
            * alpha
            * alpha;
        let value = crate::evaluate_likelihood_expression(
            &fisher_weight,
            &BTreeMap::new(),
            &BTreeMap::new(),
            math::ln(alpha),
            None,
            CensoringLimits::NONE,
        )
        .unwrap();
        assert!((value - expected).abs() < 1e-9);
    }

    #[test]
    fn beta_proportion_censoring_and_fisher_weight_match_scipy() {
        let bindings = BTreeMap::from([
            ("mu".to_string(), ParameterBinding::Constant { value: 0.4 }),
            (
                "kappa".to_string(),
                ParameterBinding::Constant { value: 10.0 },
            ),
        ]);
        let built = build(DistributionFamily::BetaProportion, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        // scipy.stats.beta(mu*kappa, (1-mu)*kappa).cdf(0.3) = 0.27034090199999994.
        assert!(
            (eval(&left, CensoringLimits::new(Some(0.3), None))
                - (-math::ln(0.270_340_901_999_999_94_f64)))
            .abs()
                < 1e-10
        );

        let bindings_pred = BTreeMap::from([
            (
                "mu".to_string(),
                ParameterBinding::Prediction {
                    link: ParameterLink::Logit,
                },
            ),
            (
                "kappa".to_string(),
                ParameterBinding::Constant { value: 10.0 },
            ),
        ]);
        let built_pred = build(DistributionFamily::BetaProportion, &bindings_pred).unwrap();
        let fisher_weight = built_pred.fisher_weight.unwrap();
        let mu = 0.4_f64;
        // kappa = 10.0. Var(mu) = kappa^2 * (trigamma(mu*kappa) + trigamma((1-mu)*kappa)) = 46.514591147423054;
        // the logit link's Jacobian (d mu / d prediction = mu*(1-mu)) is squared in.
        let info_mu = 46.514_591_147_423_054;
        let jacobian = mu * (1.0 - mu);
        let expected = info_mu * jacobian * jacobian;
        let prediction = math::ln(mu / (1.0 - mu)); // logit(mu)
        let value = crate::evaluate_likelihood_expression(
            &fisher_weight,
            &BTreeMap::new(),
            &BTreeMap::new(),
            prediction,
            None,
            CensoringLimits::NONE,
        )
        .unwrap();
        assert!((value - expected).abs() < 1e-6);
    }

    #[test]
    fn student_t_censoring_matches_scipy_on_both_sides_of_the_location() {
        let bindings = BTreeMap::from([
            ("nu".to_string(), ParameterBinding::Constant { value: 5.0 }),
            ("mu".to_string(), ParameterBinding::Constant { value: 1.0 }),
            (
                "sigma".to_string(),
                ParameterBinding::Constant { value: 2.0 },
            ),
        ]);
        let built = build(DistributionFamily::StudentT, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();
        // scipy.stats.t(5): at x=3.5 (t=1.25, above mu): cdf=0.8666918885237438, sf=0.13330811147625618.
        assert!(
            (eval(&left, CensoringLimits::new(Some(3.5), None))
                - (-math::ln(0.866_691_888_523_743_8_f64)))
            .abs()
                < 1e-9
        );
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(3.5)))
                - (-math::ln(0.133_308_111_476_256_18_f64)))
            .abs()
                < 1e-9
        );
        // At x=-2.0 (t=-1.5, below mu): cdf=0.09695184012123657, sf=0.9030481598787634. This side
        // of `mu` is exactly the case a parameter-dependent `select` on sign(t) could not reach
        // (mu is a fitted parameter, so `t`'s sign is not data-only) -- the branch-free identity
        // this CDF uses has no such restriction.
        assert!(
            (eval(&left, CensoringLimits::new(Some(-2.0), None))
                - (-math::ln(0.096_951_840_121_236_57_f64)))
            .abs()
                < 1e-9
        );
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(-2.0)))
                - (-math::ln(0.903_048_159_878_763_4_f64)))
            .abs()
                < 1e-9
        );
    }

    #[test]
    fn binomial_censoring_matches_scipy_and_requires_an_integer_threshold() {
        let bindings = BTreeMap::from([
            ("n".to_string(), ParameterBinding::Constant { value: 10.0 }),
            (
                "theta".to_string(),
                ParameterBinding::Constant { value: 0.3 },
            ),
        ]);
        let built = build(DistributionFamily::Binomial, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();
        // scipy.stats.binom(10, 0.3): P(Y<4) = cdf(3) = 0.6496107184000002, P(Y>6) = sf(6) = 0.010592078399999996.
        assert!(
            (eval(&left, CensoringLimits::new(Some(4.0), None))
                - (-math::ln(0.649_610_718_400_000_2_f64)))
            .abs()
                < 1e-9
        );
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(6.0)))
                - (-math::ln(0.010_592_078_399_999_996_f64)))
            .abs()
                < 1e-8
        );
        assert!(eval_err(&left, CensoringLimits::new(Some(3.5), None)));
    }

    #[test]
    fn neg_binomial_2_censoring_matches_scipy_and_requires_an_integer_threshold() {
        let bindings = BTreeMap::from([
            ("mu".to_string(), ParameterBinding::Constant { value: 3.0 }),
            ("phi".to_string(), ParameterBinding::Constant { value: 4.0 }),
        ]);
        let built = build(DistributionFamily::NegBinomial2, &bindings).unwrap();
        let left = built.censored_nll.unwrap();
        let right = built.right_censored_nll.unwrap();
        // scipy.stats.nbinom(phi, phi/(phi+mu)): P(Y<2) = cdf(1) = 0.28940322484679, P(Y>5) = sf(5) = 0.13467680844490562.
        assert!(
            (eval(&left, CensoringLimits::new(Some(2.0), None))
                - (-math::ln(0.289_403_224_846_79_f64)))
            .abs()
                < 1e-9
        );
        assert!(
            (eval(&right, CensoringLimits::new(None, Some(5.0)))
                - (-math::ln(0.134_676_808_444_905_62_f64)))
            .abs()
                < 1e-8
        );
        assert!(eval_err(&left, CensoringLimits::new(Some(2.5), None)));
    }
}
