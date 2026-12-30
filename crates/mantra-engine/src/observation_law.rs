//! The numeric conditional law `p(Y | pred)` of one record, evaluated from the declared observed
//! log-density (issue #67).
//!
//! Residual diagnostics beyond Gaussian ones need quantities the per-family likelihood expressions do
//! not carry: an exact conditional variance, a cumulative distribution function (`F(y-)`, `F(y)`),
//! the saturated log-likelihood behind the deviance residual, and a Kullback-Leibler divergence. This
//! module derives all of them from one primitive — the record's own `observed_nll` at an explicit
//! prediction — so the same code serves every library `distribution`, `mixed_likelihood`,
//! `observed_lag_likelihood` and user-defined likelihood without a per-family table that could drift
//! from the density that is actually fitted.
//!
//! * Discrete laws are enumerated over their support (the mass must sum to one; an unnormalised
//!   likelihood is an explicit error, never silently renormalised).
//! * Continuous laws are integrated on a fixed trapezoid grid over a located bracket, in `ln y` for a
//!   positive-support law and in `y` otherwise. The bracket is found from the density itself.
//!
//! The Gaussian error kinds are closed form and never reach the numeric path.
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_model::{
    evaluate_likelihood_expression_for_record, CompiledCustomLikelihood, CompiledMixedSource,
    CustomSupport, LikelihoodFamily, LikelihoodRecord, ResidualError,
};
use mantra_types::{CensoringLimits, ObservedLag, SemanticId};

/// Whether a record's observation is integer-valued or continuous.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    Discrete,
    Continuous,
}

/// Why a quantity could not be produced. Carried into the report, never turned into a number.
pub type Unavailable = String;

const MAX_DISCRETE_TERMS: usize = 400_000;
/// How far from zero a discrete law's first support point is looked for.
const MAX_SUPPORT_START: i64 = 4096;
const MASS_TOLERANCE: f64 = 1e-6;
const GRID_POINTS: usize = 4001;

/// Discrete law over `lo, lo + 1, ...`.
#[derive(Debug, Clone)]
pub struct PmfTable {
    pub lo: i64,
    pub probs: Vec<f64>,
}

impl PmfTable {
    pub fn hi(&self) -> i64 {
        self.lo + self.probs.len() as i64 - 1
    }

    /// `P(Y <= y)` for integer-valued `y`.
    pub fn cdf(&self, y: i64) -> f64 {
        if y < self.lo {
            return 0.0;
        }
        let end = ((y.min(self.hi()) - self.lo) as usize) + 1;
        self.probs[..end].iter().sum::<f64>().min(1.0)
    }

    /// `P(Y < y)` for integer-valued `y`.
    pub fn cdf_left(&self, y: i64) -> f64 {
        self.cdf(y - 1)
    }

    pub fn mean(&self) -> f64 {
        self.probs
            .iter()
            .enumerate()
            .map(|(i, p)| (self.lo + i as i64) as f64 * p)
            .sum()
    }

    pub fn variance(&self) -> f64 {
        let mean = self.mean();
        self.probs
            .iter()
            .enumerate()
            .map(|(i, p)| ((self.lo + i as i64) as f64 - mean).powi(2) * p)
            .sum()
    }
}

/// The saturated (mean-matched) law of an observation `y`: the member of the family whose mean is
/// `y`, or the point mass at `y` when `y` is an edge of a discrete support.
enum Saturated {
    Prediction(f64),
    PointMass,
}

pub struct ObservationLaw<'a> {
    residual: &'a ResidualError,
    prediction: f64,
    lag: Option<ObservedLag>,
    /// The record's actual event time (issue #303), for a density that reads `time`.
    time: Option<f64>,
    /// The record's anchored-clock slots (issue #303), for a density that reads a clock.
    clocks: Option<&'a BTreeMap<SemanticId, f64>>,
    /// The amounts at the record a `state` leaf reads (issue #197).
    state: Option<&'a BTreeMap<SemanticId, f64>>,
    /// The declared record values the record carries (issue #329).
    record_values: Option<&'a BTreeMap<SemanticId, f64>>,
}

/// Whether a family's outcomes are discrete, where the tag alone says so.
pub fn is_discrete_family(family: &LikelihoodFamily) -> Option<bool> {
    Some(match family {
        LikelihoodFamily::Poisson
        | LikelihoodFamily::NegativeBinomial
        | LikelihoodFamily::BernoulliLogit => true,
        LikelihoodFamily::ExponentialTte | LikelihoodFamily::GeometricDistance => false,
        LikelihoodFamily::Distribution(f) => f.is_discrete(),
        // Unknown from the tag alone; decided from the density in `support`.
        LikelihoodFamily::MixedLikelihood
        | LikelihoodFamily::ObservedLagLikelihood
        | LikelihoodFamily::UserDefined => return None,
        LikelihoodFamily::HiddenMarkovLikelihood
        | LikelihoodFamily::HiddenMarkovMember
        | LikelihoodFamily::KalmanInnovation
        | LikelihoodFamily::TimeToEvent => return None,
    })
}

impl<'a> ObservationLaw<'a> {
    pub fn new(residual: &'a ResidualError, prediction: f64, lag: Option<ObservedLag>) -> Self {
        Self {
            residual,
            prediction,
            lag,
            time: None,
            clocks: None,
            state: None,
            record_values: None,
        }
    }

    /// The record's actual event time (issue #303).
    pub fn with_time(mut self, time: Option<f64>) -> Self {
        self.time = time;
        self
    }

    /// The law at a record, reading its lag, time, clocks and record values (issues #303, #329),
    /// never its observation.
    pub fn at_record(
        residual: &'a ResidualError,
        prediction: f64,
        record: &LikelihoodRecord<'a>,
    ) -> Self {
        Self {
            residual,
            prediction,
            lag: record.lag,
            time: record.time,
            clocks: record.clocks,
            state: record.state,
            record_values: record.record_values,
        }
    }

    /// This law's record data as a likelihood evaluation context with observation `y`.
    fn record(&self, y: Option<f64>) -> LikelihoodRecord<'a> {
        LikelihoodRecord::new(y, CensoringLimits::NONE)
            .with_lag(self.lag)
            .with_time(self.time)
            .with_clocks(self.clocks)
            .with_state(self.state)
            .with_record_values(self.record_values)
    }

    fn custom(&self) -> Result<&'a CompiledCustomLikelihood, Unavailable> {
        match self.residual {
            ResidualError::Custom(custom) => {
                if matches!(
                    custom.family,
                    LikelihoodFamily::HiddenMarkovLikelihood | LikelihoodFamily::HiddenMarkovMember
                ) {
                    return Err(
                        "a hidden-Markov likelihood has no per-record law (use `mantra decode`)"
                            .into(),
                    );
                }
                if custom.geometric.is_some() {
                    return Err(
                        "a geometric_distance record is scored against the whole predicted \
curve, not one prediction (use `mantra geometric-residuals`)"
                            .into(),
                    );
                }
                if custom.aggregate.is_some() {
                    return Err(
                        "an aggregate likelihood scores a summary, not one observation".into(),
                    );
                }
                // The record is placed at its event time: its value is no draw at a fixed time
                // (issue #387).
                if matches!(custom.family, LikelihoodFamily::TimeToEvent) {
                    return Err(
                        "a time_to_event record is placed at its event time, so it has no \
law of a value at the record's time"
                            .into(),
                    );
                }
                Ok(custom)
            }
            _ => Err("a Gaussian error kind is closed form".into()),
        }
    }

    /// `ln p(y | prediction)` at an explicit prediction, `None` outside the support.
    fn log_pdf_at(&self, prediction: f64, y: f64) -> Option<f64> {
        let custom = self.custom().ok()?;
        let params: BTreeMap<_, _> = custom
            .parameter_ids
            .iter()
            .cloned()
            .zip(custom.parameter_values.iter().copied())
            .collect();
        let record = self.record(Some(y));
        let nll = evaluate_likelihood_expression_for_record(
            &custom.observed_nll,
            &BTreeMap::new(),
            &params,
            prediction,
            &record,
        )
        .ok()?;
        let ll = -nll;
        ll.is_finite().then_some(ll)
    }

    /// Whether the record is integer-valued. Decided from the tag where the tag knows, otherwise
    /// from whether the mass on the integers sums to one.
    pub fn support(&self) -> Result<Support, Unavailable> {
        let custom = self.custom()?;
        if let Some(discrete) = is_discrete_family(&custom.family) {
            return Ok(if discrete {
                Support::Discrete
            } else {
                Support::Continuous
            });
        }
        // Issue #415: a declared support decides; a mixture whose distribution components agree
        // has theirs.
        if let Some(declared) = custom.declared_support {
            return Ok(match declared {
                CustomSupport::Continuous => Support::Continuous,
                CustomSupport::Discrete => Support::Discrete,
            });
        }
        if let Some(mixed) = &custom.mixed {
            let discrete: Vec<bool> = mixed
                .components
                .iter()
                .filter_map(|component| match &component.source {
                    CompiledMixedSource::Distribution { family, .. } => Some(family.is_discrete()),
                    CompiledMixedSource::PointMass(_) => None,
                })
                .collect();
            if !discrete.is_empty() && discrete.iter().all(|d| *d == discrete[0]) {
                return Ok(if discrete[0] {
                    Support::Discrete
                } else {
                    Support::Continuous
                });
            }
        }
        // Otherwise from the density: a mass function sums to one over the integers. So does a
        // smooth density whose scale exceeds about one, over the integers and over every shifted
        // lattice alike, so a density that also sums to one over the half-integers is ambiguous
        // and refused by name rather than guessed (issue #415).
        match self.table_at(self.prediction) {
            Ok(table) => {
                let shifted = ((table.lo - 2)..=(table.hi() + 2))
                    .map(|k| {
                        self.log_pdf_at(self.prediction, k as f64 + 0.5)
                            .map_or(0.0, math::exp)
                    })
                    .sum::<f64>();
                if (shifted - 1.0).abs() <= MASS_TOLERANCE {
                    Err(format!(
                        "the density sums to one over the integers and over the half-integers \
(mass {shifted:.8}), so whether the observation is continuous or integer-valued cannot be read from \
it; declare the custom likelihood's `support` (issue #415)"
                    ))
                } else {
                    Ok(Support::Discrete)
                }
            }
            Err(_) => Ok(Support::Continuous),
        }
    }

    fn table_at(&self, prediction: f64) -> Result<PmfTable, Unavailable> {
        let pmf = |k: i64| self.log_pdf_at(prediction, k as f64).map_or(0.0, math::exp);
        // The built-in Bernoulli-logit density is written for `y in {0, 1}` without a support
        // guard, so enumerating the integers would sum a non-density: its support is declared here.
        if matches!(
            self.custom().map(|c| &c.family),
            Ok(LikelihoodFamily::BernoulliLogit)
        ) {
            return Ok(PmfTable {
                lo: 0,
                probs: vec![pmf(0), pmf(1)],
            });
        }
        let mut lo = None;
        for k in -2..=2 {
            if pmf(k) > 0.0 {
                lo = Some(k);
                break;
            }
        }
        // Issue #422: a support that starts away from zero (a score item coded 10..14, a
        // shifted count) is found by scanning outward, then walking down to its first point; the
        // first branch above is unchanged, so every law with mass near zero enumerates as before.
        let lo = match lo {
            Some(lo) => lo,
            None => {
                let found = (3..=MAX_SUPPORT_START)
                    .flat_map(|k| [-k, k])
                    .find(|&k| pmf(k) > 0.0)
                    .ok_or_else(|| {
                        Unavailable::from(format!(
                            "no mass on the integers within {MAX_SUPPORT_START} of zero"
                        ))
                    })?;
                let mut lo = found;
                while pmf(lo - 1) > 0.0 {
                    lo -= 1;
                }
                lo
            }
        };
        let mut probs = Vec::new();
        let mut total = 0.0;
        let mut zero_run = 0;
        for k in lo.. {
            let p = pmf(k);
            probs.push(p);
            total += p;
            if p == 0.0 {
                zero_run += 1;
            } else {
                zero_run = 0;
            }
            // Stop once the remaining tail is at rounding level: either the mass has reached one, or
            // the pmf is decreasing below 1e-18 after the bulk (so the tail cannot matter).
            let decreasing = probs.len() >= 2 && p < probs[probs.len() - 2];
            if total >= 1.0 - 1e-15 || zero_run >= 6 || (total > 0.5 && decreasing && p < 1e-18) {
                break;
            }
            if probs.len() >= MAX_DISCRETE_TERMS {
                break;
            }
        }
        while probs.last() == Some(&0.0) {
            probs.pop();
        }
        if (total - 1.0).abs() > MASS_TOLERANCE {
            return Err(format!(
                "the density does not sum to one over the integers (mass {total:.8})"
            ));
        }
        Ok(PmfTable { lo, probs })
    }

    /// The enumerated law of a discrete record at the record's own prediction.
    pub fn pmf_table(&self) -> Result<PmfTable, Unavailable> {
        match self.support()? {
            Support::Discrete => self.table_at(self.prediction),
            Support::Continuous => Err("the record is continuous".into()),
        }
    }

    /// `(F(y-), F(y))` of an integer-valued observation.
    pub fn pit_interval(&self, y: f64) -> Result<(f64, f64), Unavailable> {
        if (y - y.round()).abs() > 1e-9 {
            return Err(format!("observation {y} is not an integer"));
        }
        let table = self.pmf_table()?;
        let k = y.round() as i64;
        Ok((table.cdf_left(k), table.cdf(k)))
    }

    /// The inverse CDF at `u` in `(0, 1)`: the draw a uniform variate `u` produces from this law.
    /// A user-authored likelihood declares no sampler, so simulation (and the simulation-based NPDE)
    /// draws from the density it does declare.
    pub fn quantile(&self, u: f64) -> Result<f64, Unavailable> {
        if !(u > 0.0 && u < 1.0) {
            return Err(format!("quantile level {u} is outside (0, 1)"));
        }
        match self.support()? {
            Support::Discrete => {
                let table = self.pmf_table()?;
                let mut cumulative = 0.0;
                for (i, p) in table.probs.iter().enumerate() {
                    cumulative += p;
                    if u <= cumulative {
                        return Ok((table.lo + i as i64) as f64);
                    }
                }
                Ok(table.hi() as f64)
            }
            Support::Continuous => self.integrator(self.prediction)?.quantile(u),
        }
    }

    /// The variance of `Y | prediction`.
    pub fn variance(&self) -> Result<f64, Unavailable> {
        match self.support()? {
            Support::Discrete => Ok(self.table_at(self.prediction)?.variance()),
            Support::Continuous => {
                let integrator = self.integrator(self.prediction)?;
                let moments = |inner: bool| {
                    let mass = integrator.integrate_within(inner, |_, _| 1.0);
                    let mean = integrator.integrate_within(inner, |y, _| y) / mass;
                    integrator.integrate_within(inner, |y, _| (y - mean).powi(2)) / mass
                };
                let (full, inner) = (moments(false), moments(true));
                // A variance that keeps changing as the tail is trimmed is not converging: an
                // infinite (or barely finite) variance, which a Pearson residual cannot use.
                if full.is_finite() && full > 0.0 && (full - inner).abs() <= 0.1 * full {
                    Ok(full)
                } else {
                    Err(
                        "the variance is infinite or not numerically convergent (heavy tail)"
                            .into(),
                    )
                }
            }
        }
    }

    fn expected_at(&self, prediction: f64) -> Option<f64> {
        let custom = self.custom().ok()?;
        custom.expected_observation.as_ref()?;
        let value = custom.expected_observation_for_record(prediction, &self.record(None));
        value.is_finite().then_some(value)
    }

    /// The saturated member of the family for observation `y`: the prediction that maximises
    /// `ln p(y | .)`, every residual parameter held fixed. For a natural exponential family in its
    /// mean parameter this is the member whose mean is `y`; it is defined for any density, and a
    /// deviance built on it can never be negative. A maximum at infinity (a support edge) is the
    /// point mass at `y` for a discrete law and an error for a continuous one.
    fn saturated(&self, y: f64, support: Support) -> Result<Saturated, Unavailable> {
        let f = |p: f64| self.log_pdf_at(p, y).unwrap_or(f64::NEG_INFINITY);
        let base = self.prediction;
        // Offsets from the fitted prediction: 0, then geometrically growing on both sides.
        let mut offsets = vec![0.0];
        let mut d = 0.05 * base.abs().max(1.0);
        while d < 1.0e4 * base.abs().max(1.0) {
            offsets.push(d);
            offsets.push(-d);
            d *= 1.5;
        }
        offsets.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let values: Vec<f64> = offsets.iter().map(|o| f(base + o)).collect();
        let (best, _) = values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        if !values[best].is_finite() {
            return Err("the observation is outside the support at every prediction".into());
        }
        let last = offsets.len() - 1;
        let boundary = |value: f64| -> Result<Saturated, Unavailable> {
            match support {
                Support::Discrete if value > -1e-9 => Ok(Saturated::PointMass),
                Support::Discrete => Err(
                    "the saturated likelihood is approached only at a boundary and is not one"
                        .into(),
                ),
                Support::Continuous => Err(
                    "the saturated likelihood is approached only at a boundary or at infinity"
                        .into(),
                ),
            }
        };
        // The maximum sits on the edge of the searched (finite) grid: a supremum at infinity.
        if best == 0 || best == last {
            return boundary(values[best]);
        }
        // A neighbouring sample outside the parameter's domain only says the domain ends between
        // the samples: walk to that boundary so the bracket is feasible, and remember its value so
        // a supremum that really is approached there (`lambda -> 0` for `y = 0`) is still found.
        let mut lo = base + offsets[best - 1];
        let mut hi = base + offsets[best + 1];
        let walk = |good: f64, bad: f64| {
            let (mut good, mut bad) = (good, bad);
            for _ in 0..200 {
                let mid = 0.5 * (good + bad);
                if mid == good || mid == bad {
                    break;
                }
                if f(mid).is_finite() {
                    good = mid;
                } else {
                    bad = mid;
                }
            }
            good
        };
        let mut boundary_value = f64::NEG_INFINITY;
        if !f(lo).is_finite() {
            lo = walk(base + offsets[best], lo);
            boundary_value = boundary_value.max(f(lo));
        }
        if !f(hi).is_finite() {
            hi = walk(base + offsets[best], hi);
            boundary_value = boundary_value.max(f(hi));
        }
        // Golden-section refinement of the bracket.
        let phi = 0.618_033_988_749_894_9;
        let (mut x1, mut x2) = (hi - phi * (hi - lo), lo + phi * (hi - lo));
        let (mut f1, mut f2) = (f(x1), f(x2));
        for _ in 0..120 {
            if f1 < f2 {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + phi * (hi - lo);
                f2 = f(x2);
            } else {
                hi = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi - phi * (hi - lo);
                f1 = f(x1);
            }
        }
        let mut p = 0.5 * (lo + hi);
        if f(p) < values[best] {
            p = base + offsets[best];
        }
        // The supremum is at the domain boundary when nothing interior beats it.
        if boundary_value.is_finite() && boundary_value >= f(p) - 1e-12 {
            return boundary(boundary_value);
        }
        if support == Support::Discrete && f(p) > -1e-12 {
            return Ok(Saturated::PointMass);
        }
        Ok(Saturated::Prediction(p))
    }

    /// `2 [ell(y | y) - ell(y | pred)]`, the squared unit deviance: the log-likelihood of the
    /// mean-matched (saturated) member of the family minus the fitted one, with every residual
    /// parameter held at its fitted value.
    pub fn unit_deviance(&self, y: f64) -> Result<f64, Unavailable> {
        let support = self.support()?;
        let fitted = self
            .log_pdf_at(self.prediction, y)
            .ok_or_else(|| Unavailable::from("the observation is outside the fitted support"))?;
        let saturated = match self.saturated(y, support)? {
            Saturated::PointMass => 0.0,
            Saturated::Prediction(p) => self
                .log_pdf_at(p, y)
                .ok_or_else(|| Unavailable::from("the saturated law has no density at y"))?,
        };
        let d = 2.0 * (saturated - fitted);
        if d >= -1e-9 * (1.0 + fitted.abs()) {
            Ok(d.max(0.0))
        } else {
            Err(format!(
                "the saturated likelihood is below the fitted one ({d:.3e}); the family has a \
                 dispersion coupled to the mean that a unit deviance cannot express"
            ))
        }
    }

    /// `2 KL(p_y || p_pred)`, where `p_y` is the mean-matched member of the family.
    pub fn twice_kl(&self, y: f64) -> Result<f64, Unavailable> {
        let support = self.support()?;
        let kl = match (self.saturated(y, support)?, support) {
            (Saturated::PointMass, _) => -self.log_pdf_at(self.prediction, y).ok_or_else(|| {
                Unavailable::from("the observation is outside the fitted support")
            })?,
            (Saturated::Prediction(p), Support::Discrete) => {
                let table = self.table_at(p)?;
                let mut kl = 0.0;
                for (i, &q) in table.probs.iter().enumerate() {
                    if q > 0.0 {
                        let k = (table.lo + i as i64) as f64;
                        let lp = self.log_pdf_at(self.prediction, k).ok_or_else(|| {
                            Unavailable::from(
                                "the fitted law has no mass where the saturated one does",
                            )
                        })?;
                        kl += q * (math::ln(q) - lp);
                    }
                }
                kl
            }
            (Saturated::Prediction(p), Support::Continuous) => {
                let integrator = self.integrator(p)?;
                let mass = integrator.integrate(|_, _| 1.0);
                let mut missing = false;
                let kl = integrator.integrate(|x, q| match self.log_pdf_at(self.prediction, x) {
                    Some(lp) => math::ln(q) - lp,
                    None => {
                        missing = true;
                        0.0
                    }
                });
                if missing {
                    return Err("the fitted law has no density where the saturated one does".into());
                }
                kl / mass
            }
        };
        if kl.is_finite() && kl > -1e-9 {
            Ok(2.0 * kl.max(0.0))
        } else {
            Err("the divergence is not finite".into())
        }
    }

    /// The trapezoid integrator over the located bracket of the density at `prediction`.
    fn integrator(&self, prediction: f64) -> Result<Integrator<'_>, Unavailable> {
        let positive = self.log_pdf_at(prediction, -1.0e-3).is_none()
            && self.log_pdf_at(prediction, 1.0e-3).is_some();
        let guess = self.expected_at(prediction).unwrap_or(prediction);
        Integrator::locate(self, prediction, guess, positive)
    }
}

/// Trapezoid rule for `int f(y) p(y) dy` in the variable `t`, with `u = u0 + scale sinh(t)` and
/// `y = u` (real-line support) or `y = exp(u)` (positive support). The `sinh` map resolves the
/// centre of the density and still reaches a polynomial tail, so neither a narrow peak nor a heavy
/// tail is lost to a uniform grid.
struct Integrator<'a> {
    law: &'a ObservationLaw<'a>,
    prediction: f64,
    positive: bool,
    u0: f64,
    scale: f64,
    t_lo: f64,
    h: f64,
    /// Extent at a looser density cut (1e-8 of the peak instead of 1e-16): trimming the tail to
    /// it must not move a convergent moment.
    t_inner: (f64, f64),
}

impl<'a> Integrator<'a> {
    fn to_y(&self, u: f64) -> f64 {
        if self.positive {
            math::exp(u)
        } else {
            u
        }
    }

    /// `(y, p(y), dy/dt)` at grid coordinate `t`.
    fn density(&self, t: f64) -> (f64, f64, f64) {
        let u = self.u0 + self.scale * math::sinh(t);
        let y = self.to_y(u);
        let dy_du = if self.positive { y } else { 1.0 };
        let p = self
            .law
            .log_pdf_at(self.prediction, y)
            .map_or(0.0, math::exp);
        (y, p, dy_du * self.scale * math::cosh(t))
    }

    fn locate(
        law: &'a ObservationLaw<'a>,
        prediction: f64,
        guess: f64,
        positive: bool,
    ) -> Result<Self, Unavailable> {
        let center = match (positive, guess.is_finite()) {
            (true, true) if guess > 0.0 => math::ln(guess),
            (false, true) => guess,
            _ => 0.0,
        };
        // Density in the `u` variable (the jacobian of `exp` included).
        let du = |u: f64| -> f64 {
            let y = if positive { math::exp(u) } else { u };
            law.log_pdf_at(prediction, y)
                .map_or(0.0, |lp| math::exp(lp + if positive { u } else { 0.0 }))
        };
        let base_step = if positive {
            0.5
        } else {
            (guess.abs() * 0.25).max(1.0)
        };
        // Coarse-to-fine and fine-to-coarse: a narrow peak needs a small step, a far-away one a
        // large step. Steps alternate `base * 4^k` for k = 0, -1, 1, -2, 2, ...
        for attempt in 0..40_i32 {
            let k = if attempt % 2 == 0 {
                -attempt / 2
            } else {
                (attempt + 1) / 2
            };
            let step = base_step * 4.0_f64.powi(k);
            let (mut peak, mut peak_u) = (0.0_f64, center);
            for j in -200..=200 {
                let u = center + j as f64 * step;
                let d = du(u);
                if d > peak {
                    peak = d;
                    peak_u = u;
                }
            }
            if peak <= 0.0 {
                continue;
            }
            // Hill-climb from the coarse maximum.
            let mut h = step;
            for _ in 0..60 {
                let (l, r) = (du(peak_u - h), du(peak_u + h));
                if l > peak && l >= r {
                    peak = l;
                    peak_u -= h;
                } else if r > peak {
                    peak = r;
                    peak_u += h;
                } else {
                    h *= 0.5;
                }
            }
            let step = h.max(step * 1e-6);
            // Scale: the offset at which the density has fallen to half its peak on both sides.
            let below_half = |w: f64| du(peak_u + w).max(du(peak_u - w)) < 0.5 * peak;
            let mut w = step;
            while below_half(w) && w > 1e-300 {
                w *= 0.5;
            }
            while !below_half(w) && w < 1e300 {
                w *= 2.0;
            }
            let (mut lo, mut hi) = (0.5 * w, w);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if below_half(mid) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let scale = hi;
            // Extent in `t`: until the (t-weighted) density is negligible for a run of steps.
            let weighted = |t: f64| du(peak_u + scale * math::sinh(t)) * scale * math::cosh(t);
            let reach = |sign: f64, cut: f64| {
                let mut t = 0.0;
                let mut quiet = 0;
                while t < 60.0 && quiet < 8 {
                    t += 0.25;
                    if weighted(sign * t) < peak * scale * cut {
                        quiet += 1;
                    } else {
                        quiet = 0;
                    }
                }
                t
            };
            let (t_lo, t_hi) = (-reach(-1.0, 1e-16), reach(1.0, 1e-16));
            let t_inner = (-reach(-1.0, 1e-8), reach(1.0, 1e-8));
            return Ok(Self {
                law,
                prediction,
                positive,
                u0: peak_u,
                scale,
                t_lo,
                h: (t_hi - t_lo) / (GRID_POINTS - 1) as f64,
                t_inner,
            });
        }
        Err("could not locate the density's support".into())
    }

    /// The inverse CDF at `u`, from the cumulative trapezoid over the grid, linearly interpolated
    /// in `y` between grid points.
    fn quantile(&self, u: f64) -> Result<f64, Unavailable> {
        let mut cumulative = Vec::with_capacity(GRID_POINTS);
        let mut points = Vec::with_capacity(GRID_POINTS);
        let mut total = 0.0;
        let mut previous: Option<(f64, f64)> = None;
        for i in 0..GRID_POINTS {
            let t = self.t_lo + i as f64 * self.h;
            let (y, p, dy_dt) = self.density(t);
            let flux = p * dy_dt;
            if let Some((_, before)) = previous {
                total += 0.5 * (before + flux) * self.h;
            }
            previous = Some((y, flux));
            cumulative.push(total);
            points.push(y);
        }
        if !(total.is_finite() && total > 0.0) {
            return Err("the density has no mass on the located support".into());
        }
        if (total - 1.0).abs() > 1e-3 {
            return Err(format!(
                "the density does not integrate to one (mass {total:.6}); an unnormalised \
                 likelihood cannot be sampled"
            ));
        }
        let target = u * total;
        let k = cumulative
            .partition_point(|c| *c < target)
            .clamp(1, GRID_POINTS - 1);
        let (c0, c1) = (cumulative[k - 1], cumulative[k]);
        let w = if c1 > c0 {
            (target - c0) / (c1 - c0)
        } else {
            0.0
        };
        Ok(points[k - 1] + w.clamp(0.0, 1.0) * (points[k] - points[k - 1]))
    }

    /// `int f(y, p(y)) p(y) dy`.
    fn integrate(&self, f: impl FnMut(f64, f64) -> f64) -> f64 {
        self.integrate_within(false, f)
    }

    /// The same integral, optionally restricted to the looser-cut extent `t_inner`.
    fn integrate_within(&self, inner: bool, mut f: impl FnMut(f64, f64) -> f64) -> f64 {
        let index = |t: f64| (((t - self.t_lo) / self.h).round().max(0.0)) as usize;
        let (first, last) = if inner {
            (index(self.t_inner.0), index(self.t_inner.1))
        } else {
            (0, GRID_POINTS - 1)
        };
        let mut sum = 0.0;
        for i in first..=last.min(GRID_POINTS - 1) {
            let t = self.t_lo + i as f64 * self.h;
            let (y, p, dy_dt) = self.density(t);
            if p > 0.0 {
                let w = if i == first || i == last { 0.5 } else { 1.0 };
                sum += w * f(y, p) * p * dy_dt;
            }
        }
        sum * self.h
    }
}
