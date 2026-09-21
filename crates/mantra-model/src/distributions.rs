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
                ParameterDomain::Real => false,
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
    (2.0 * std::f64::consts::PI).ln()
}

/// `ln(-1)` when `lhs cmp rhs` fails and `ln(1) = 0` otherwise: a data-only support condition that
/// adds nothing when satisfied and is reported as a domain error (a record error) when violated.
fn require(cmp: SelectComparison, lhs: E, rhs: E) -> E {
    E(Expression::Select {
        cmp,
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
                + sigma.ln()
                + half_nu_plus_one * (z.sq() / nu).log1p();
            (nll, None, Some(mu))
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
            let delta = alpha.clone() / (c(1.0) + alpha.sq()).sqrt();
            let mean = xi + omega * delta * c((2.0 / pi).sqrt());
            (nll, None, Some(mean))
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
            (nll, None, Some(alpha / beta))
        }
        F::GammaMean => {
            let (mu, alpha) = (p.p("mu"), p.p("alpha"));
            let beta = alpha.clone() / mu.clone();
            let nll = alpha.clone().lgamma()
                - alpha.clone() * beta.clone().ln()
                - (alpha - c(1.0)) * y().ln()
                + beta * y();
            (nll, None, Some(mu))
        }
        F::InvGamma => {
            let (alpha, beta) = (p.p("alpha"), p.p("beta"));
            let nll = alpha.clone().lgamma() - alpha.clone() * beta.clone().ln()
                + (alpha + c(1.0)) * y().ln()
                + beta / y();
            (nll, None, None)
        }
        F::ChiSquare => {
            let nu = p.p("nu");
            let half = nu.clone() / c(2.0);
            let nll = half.clone().lgamma() + half.clone() * c(std::f64::consts::LN_2)
                - (half - c(1.0)) * y().ln()
                + y() / c(2.0);
            (nll, None, Some(nu))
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
            (nll, None, Some(alpha.clone() / (alpha + beta)))
        }
        F::BetaProportion => {
            let (mu, kappa) = (p.p("mu"), p.p("kappa"));
            let alpha = mu.clone() * kappa.clone();
            let beta = (c(1.0) - mu.clone()) * kappa;
            let nll = alpha.clone().lbeta(beta.clone())
                - (alpha - c(1.0)) * y().ln()
                - (beta - c(1.0)) * (c(1.0) - y()).ln();
            (nll, None, Some(mu))
        }
        F::Poisson => {
            let lambda = p.p("lambda");
            let nll = lambda.clone() - y() * lambda.clone().ln() + (y() + c(1.0)).lgamma();
            (nll, None, Some(lambda))
        }
        F::NegBinomial2 => {
            let (mu, phi) = (p.p("mu"), p.p("phi"));
            let log_pmf =
                (y() + phi.clone()).lgamma() - phi.clone().lgamma() - (y() + c(1.0)).lgamma()
                    + phi.clone() * (phi.clone() / (phi.clone() + mu.clone())).ln()
                    + y() * (mu.clone() / (phi.clone() + mu.clone())).ln();
            (-log_pmf, None, Some(mu))
        }
        F::Binomial => {
            let (n, theta) = (p.p("n"), p.p("theta"));
            let log_pmf = lchoose(n.clone(), y())
                + y() * theta.clone().ln()
                + (n.clone() - y()) * (c(1.0) - theta.clone()).ln();
            (-log_pmf, None, Some(n * theta))
        }
        F::Bernoulli => {
            let theta = p.p("theta");
            let log_pmf = y() * theta.clone().ln() + (c(1.0) - y()) * (c(1.0) - theta.clone()).ln();
            (-log_pmf, None, Some(theta))
        }
        F::BetaBinomial => {
            let (n, alpha, beta) = (p.p("n"), p.p("alpha"), p.p("beta"));
            let log_pmf = lchoose(n.clone(), y())
                + (y() + alpha.clone()).lbeta(n.clone() - y() + beta.clone())
                - alpha.clone().lbeta(beta.clone());
            (-log_pmf, None, Some(n * alpha.clone() / (alpha + beta)))
        }
        F::Geometric => {
            let prob = p.p("p");
            let log_pmf = prob.clone().ln() + y() * (c(1.0) - prob.clone()).ln();
            (-log_pmf, None, Some((c(1.0) - prob.clone()) / prob))
        }
        F::ShiftedBinomial => {
            let (n, theta) = (p.p("n"), p.p("theta"));
            let k = y() - c(1.0);
            let log_pmf = lchoose(n.clone(), k.clone())
                + k.clone() * theta.clone().ln()
                + (n.clone() - k) * (c(1.0) - theta.clone()).ln();
            (-log_pmf, None, Some(c(1.0) + n * theta))
        }
        F::DiscreteUniform => {
            let (lower, upper) = (p.p("lower"), p.p("upper"));
            let nll = (upper.clone() - lower.clone() + c(1.0)).ln();
            (nll, None, Some((lower + upper) / c(2.0)))
        }
        F::OrderedLogistic => ordered_logistic(p),
    }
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
    categories.push(-(cutpoints[0].clone() - eta.clone()).expit().ln());
    for m in 1..k - 1 {
        let upper = (cutpoints[m].clone() - eta.clone()).expit();
        let lower = (cutpoints[m - 1].clone() - eta.clone()).expit();
        categories.push(-(upper - lower).ln());
    }
    categories.push(-(eta.clone() - cutpoints[k - 2].clone()).expit().ln());
    let mut nll = categories.pop().unwrap();
    for (index, category) in categories.into_iter().enumerate().rev() {
        nll = E(Expression::Select {
            cmp: SelectComparison::Eq,
            lhs: boxed(y()),
            rhs: boxed(c((index + 1) as f64)),
            then: boxed(category),
            otherwise: boxed(nll),
        });
    }
    (nll, None, None)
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
            if parameter.domain != ParameterDomain::Real {
                return Err(MantraError::Validation(format!(
                    "shift {} is a real number and must declare domain 'real', not {:?}",
                    id.0, parameter.domain
                )));
            }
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
