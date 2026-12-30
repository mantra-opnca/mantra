//! Finite mixtures and value inflation (issue #82, stage 5).
//!
//! A `mixed_likelihood` endpoint likelihood is a finite mixture whose components are library
//! [`DistributionFamily`] distributions or point masses. Zero/value inflation is a point mass beside
//! a base distribution, a hurdle is a base distribution with values `exclude`d, and a CUB rating
//! model is a `shifted_binomial` beside a `discrete_uniform`.
//!
//! The weights are relative logits: with `logit_0 = 0` for the one component that carries no weight
//! (the reference), `w_k = exp(logit_k) / sum_j exp(logit_j)`. Two components reduce to
//! `pi = expit(logit)`, and K components need no sum-to-one constraint.
//!
//! The likelihood is `-logsumexp_k(ln w_k - nll_k(y))`. A component whose support does not contain
//! the record contributes zero mass rather than an error, so a gamma component beside a point mass at
//! zero is legal at `y = 0`; the record is a domain error only when *no* component supports it.

use super::{
    at_point, bind, c, formulas, lloq, sum, support_conditions, uloq, y, Bound, BuiltDistribution,
    Cdf, DistributionFamily, ParameterBinding, E,
};
use crate::{
    CensoringLimits, CompiledBinding, CompiledCustomLikelihood, CompiledMixed,
    CompiledMixedComponent, CompiledMixedSource, CompiledMixedWeight, DualNumber,
    ExpectedInformationSupport, Expression, ForwardValue, MixedExpectation, ParameterDomain,
    ParameterRole, PopulationParameter, SelectComparison,
};
use mantra_types::math;
use mantra_types::{MantraError, ObservedLag, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The log-weight of a component that has no mass at the record, standing in for `-inf` (a finite
/// constant, because the wire format carries only finite numbers). `exp` of it is exactly zero.
const NO_MASS: f64 = -1e200;

/// How the prediction enters a weight's linear predictor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PredictionTransform {
    /// `logit = intercept + slope * prediction`.
    #[default]
    Identity,
    /// `logit = intercept + slope * ln(prediction)` (a positive prediction is required).
    Log,
}

/// The relative logit `logit` of one component's weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum MixedWeight {
    /// A fitted `role: residual` parameter with a `real` domain, used directly as `logit`.
    Residual { id: SemanticId },
    /// A fixed `logit`.
    Constant { value: f64 },
    /// `logit` linear in the (transformed) prediction, so the mixing probability can rise or fall
    /// with the individual prediction. Both coefficients are `real` residual parameters.
    LinearInPrediction {
        intercept: SemanticId,
        slope: SemanticId,
        #[serde(default)]
        transform: PredictionTransform,
    },
}

/// One component of a mixture. Exactly one component omits `weight`; it is the reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MixedComponent {
    /// A library distribution. `exclude` (discrete families only) removes those values and
    /// renormalises, which makes the component a hurdle's positive part.
    Distribution {
        family: DistributionFamily,
        parameters: BTreeMap<String, ParameterBinding>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        exclude: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight: Option<MixedWeight>,
    },
    /// All the component's mass at one value.
    PointMass {
        value: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight: Option<MixedWeight>,
    },
}

impl MixedComponent {
    fn weight(&self) -> Option<&MixedWeight> {
        match self {
            Self::Distribution { weight, .. } | Self::PointMass { weight, .. } => weight.as_ref(),
        }
    }
}

/// The residual parameter ids of a mixture, in the order residual coordinates are laid out: for each
/// component its distribution parameters (canonical family order), then its weight parameters.
pub fn residual_ids(components: &[MixedComponent]) -> Vec<SemanticId> {
    let mut ids = Vec::new();
    for component in components {
        if let MixedComponent::Distribution {
            family, parameters, ..
        } = component
        {
            ids.extend(super::residual_ids(*family, parameters));
        }
        match component.weight() {
            Some(MixedWeight::Residual { id }) => ids.push(id.clone()),
            Some(MixedWeight::LinearInPrediction {
                intercept, slope, ..
            }) => {
                ids.push(intercept.clone());
                ids.push(slope.clone());
            }
            Some(MixedWeight::Constant { .. }) | None => {}
        }
    }
    ids
}

/// Checks each residual-bound coordinate exists, has `role: residual` and a compatible domain.
pub fn validate_residual_bindings(
    components: &[MixedComponent],
    parameters: &[PopulationParameter],
) -> Result<()> {
    for component in components {
        if let MixedComponent::Distribution {
            family,
            parameters: bindings,
            ..
        } = component
        {
            super::validate_residual_bindings(*family, bindings, parameters)?;
        }
        let ids: Vec<&SemanticId> = match component.weight() {
            Some(MixedWeight::Residual { id }) => vec![id],
            Some(MixedWeight::LinearInPrediction {
                intercept, slope, ..
            }) => vec![intercept, slope],
            Some(MixedWeight::Constant { .. }) | None => vec![],
        };
        for id in ids {
            let parameter = parameters.iter().find(|p| p.id == *id).ok_or_else(|| {
                MantraError::Validation(format!(
                    "mixture weight references undeclared parameter {}",
                    id.0
                ))
            })?;
            if parameter.role != ParameterRole::Residual {
                return Err(MantraError::Validation(format!(
                    "mixture weight parameter {} must have role 'residual'",
                    id.0
                )));
            }
            if parameter.domain != ParameterDomain::Real {
                return Err(MantraError::Validation(format!(
                    "mixture weight parameter {} is a relative logit on the whole real line and \
must declare domain 'real', not {:?}",
                    id.0, parameter.domain
                )));
            }
        }
    }
    Ok(())
}

/// A mixture compiled to likelihood slots, plus what a sampler needs.
pub struct BuiltMixed {
    pub built: BuiltDistribution,
    pub compiled: CompiledMixed,
    expected_information: ExpectedInformationSupport,
}

fn select(cmp: SelectComparison, lhs: E, rhs: E, then: E, otherwise: E) -> E {
    E(Expression::Select {
        cmp,
        smoothing: None,
        lhs: Box::new(lhs.0),
        rhs: Box::new(rhs.0),
        then: Box::new(then.0),
        otherwise: Box::new(otherwise.0),
    })
}

fn logsumexp(args: Vec<E>) -> E {
    E(Expression::Logsumexp {
        args: args.into_iter().map(|a| a.0).collect(),
    })
}

fn structure_error(message: impl Into<String>) -> MantraError {
    MantraError::Validation(format!("mixture: {}", message.into()))
}

fn check_structure(components: &[MixedComponent]) -> Result<()> {
    if components.len() < 2 {
        return Err(structure_error("needs at least two components"));
    }
    let references = components.iter().filter(|c| c.weight().is_none()).count();
    if references != 1 {
        return Err(structure_error(format!(
            "exactly one component must omit `weight` (the reference, logit = 0), found {references}"
        )));
    }
    if !components
        .iter()
        .any(|c| matches!(c, MixedComponent::Distribution { .. }))
    {
        return Err(structure_error(
            "needs at least one distribution component; point masses alone would ignore the prediction",
        ));
    }
    let discrete_flags: BTreeSet<bool> = components
        .iter()
        .filter_map(|component| match component {
            MixedComponent::Distribution { family, .. } => Some(family.is_discrete()),
            MixedComponent::PointMass { .. } => None,
        })
        .collect();
    if discrete_flags.len() > 1 {
        return Err(structure_error(
            "cannot mix discrete and continuous distributions: a mass and a density are not \
comparable; use point masses for the atoms of a continuous mixture",
        ));
    }
    for component in components {
        if let MixedComponent::Distribution { parameters, .. } = component {
            if super::has_lagged_binding(parameters) {
                return Err(structure_error(
                    "a `lagged` parameter binding is legal only inside an \
`observed_lag_likelihood` transition",
                ));
            }
        }
    }
    let mut point_values: Vec<f64> = Vec::new();
    for component in components {
        match component {
            MixedComponent::PointMass { value, .. } => {
                if !value.is_finite() {
                    return Err(structure_error("a point mass value must be finite"));
                }
                if point_values.contains(value) {
                    return Err(structure_error(format!(
                        "two point masses sit at {value}; merge them into one component"
                    )));
                }
                point_values.push(*value);
            }
            MixedComponent::Distribution {
                family, exclude, ..
            } => {
                if !exclude.is_empty() && !family.is_discrete() {
                    return Err(structure_error(format!(
                        "`exclude` needs a discrete family; {} is continuous",
                        family.name()
                    )));
                }
                let mut seen = Vec::new();
                for v in exclude {
                    if !v.is_finite() || v.fract() != 0.0 || seen.contains(v) {
                        return Err(structure_error(
                            "`exclude` values must be distinct finite integers",
                        ));
                    }
                    seen.push(*v);
                }
            }
        }
        if let Some(MixedWeight::Constant { value }) = component.weight() {
            if !value.is_finite() {
                return Err(structure_error("a constant weight must be finite"));
            }
        }
    }
    Ok(())
}

/// The conditions of `family`'s support as one data-only indicator expression: `1` inside, `0`
/// outside.
fn support_indicator(family: DistributionFamily, p: &super::Params, exclude: &[f64]) -> E {
    let mut factors: Vec<E> = support_conditions(family, p)
        .into_iter()
        .map(|(cmp, lhs, rhs)| select(cmp, lhs, rhs, c(1.0), c(0.0)))
        .collect();
    for v in exclude {
        factors.push(select(SelectComparison::Eq, y(), c(*v), c(0.0), c(1.0)));
    }
    match factors.len() {
        0 => c(1.0),
        1 => factors.pop().unwrap(),
        _ => E(Expression::Multiply {
            args: factors.into_iter().map(|f| f.0).collect(),
        }),
    }
}

/// Whether `value` lies in the support of the bound family (evaluated numerically).
fn in_support(family: DistributionFamily, p: &super::Params, value: f64) -> Result<bool> {
    let indicator = support_indicator(family, p, &[]);
    let at = crate::evaluate_likelihood_expression(
        &indicator.0,
        &BTreeMap::new(),
        &BTreeMap::new(),
        1.0,
        Some(value),
        CensoringLimits::NONE,
    )?;
    Ok(at > 0.5)
}

pub fn build(components: &[MixedComponent]) -> Result<BuiltMixed> {
    check_structure(components)?;
    let ids = residual_ids(components);
    let mut seen = BTreeSet::new();
    for id in &ids {
        if !seen.insert(id) {
            return Err(structure_error(format!(
                "residual parameter {} is bound more than once; each residual coordinate must \
belong to one component or weight",
                id.0
            )));
        }
    }
    let position = |id: &SemanticId| ids.iter().position(|r| r == id).unwrap();

    let mut logits: Vec<E> = Vec::with_capacity(components.len());
    let mut compiled_components = Vec::with_capacity(components.len());
    let mut uses_prediction = false;
    for component in components {
        let weight = component.weight();
        let (logit, compiled_weight) = match weight {
            None => (c(0.0), CompiledMixedWeight::Reference),
            Some(MixedWeight::Residual { id }) => (
                E(Expression::Fixed { id: id.clone() }),
                CompiledMixedWeight::Residual(position(id)),
            ),
            Some(MixedWeight::Constant { value }) => {
                (c(*value), CompiledMixedWeight::Constant(*value))
            }
            Some(MixedWeight::LinearInPrediction {
                intercept,
                slope,
                transform,
            }) => {
                uses_prediction = true;
                let x = match transform {
                    PredictionTransform::Identity => E(Expression::Prediction),
                    PredictionTransform::Log => E(Expression::Prediction).ln(),
                };
                (
                    E(Expression::Fixed {
                        id: intercept.clone(),
                    }) + E(Expression::Fixed { id: slope.clone() }) * x,
                    CompiledMixedWeight::LinearInPrediction {
                        intercept: position(intercept),
                        slope: position(slope),
                        transform: *transform,
                    },
                )
            }
        };
        logits.push(logit);
        let (source, exclude) = match component {
            MixedComponent::PointMass { value, .. } => {
                (CompiledMixedSource::PointMass(*value), Vec::new())
            }
            MixedComponent::Distribution {
                family,
                parameters,
                exclude,
                ..
            } => {
                // Every parameter bound and none unknown, before the map is read by name.
                super::bind(*family, parameters)?;
                let specs = family.param_specs(parameters)?;
                let bindings = specs
                    .iter()
                    .map(|spec| match &parameters[&spec.name] {
                        ParameterBinding::Prediction { link } => CompiledBinding::Prediction(*link),
                        ParameterBinding::Lagged { .. } => {
                            unreachable!("check_structure rejects lagged bindings")
                        }
                        ParameterBinding::Shifted { link, shift } => CompiledBinding::Shifted {
                            link: *link,
                            shift: match shift {
                                super::TermCoefficient::Residual { id } => {
                                    crate::CompiledLagCoefficient::Residual(position(id))
                                }
                                super::TermCoefficient::Constant { value } => {
                                    crate::CompiledLagCoefficient::Constant(*value)
                                }
                            },
                        },
                        ParameterBinding::Residual { id } => {
                            CompiledBinding::Residual(position(id))
                        }
                        ParameterBinding::Constant { value } => CompiledBinding::Constant(*value),
                    })
                    .collect();
                (
                    CompiledMixedSource::Distribution {
                        family: *family,
                        bindings,
                    },
                    exclude.clone(),
                )
            }
        };
        compiled_components.push(CompiledMixedComponent {
            source,
            weight: compiled_weight,
            exclude,
        });
    }

    // Beside an atom, a continuous component has density but no mass at the atom's value: adding the
    // two would mix units, so the continuous components are switched off exactly there.
    let atoms: Vec<f64> = components
        .iter()
        .filter_map(|component| match component {
            MixedComponent::PointMass { value, .. } => Some(*value),
            MixedComponent::Distribution { .. } => None,
        })
        .collect();
    let expectation = expectation_of(components);
    let log_norm = logsumexp(logits.clone());
    let mut terms = Vec::with_capacity(components.len());
    let mut indicators = Vec::with_capacity(components.len());
    let mut means: Vec<Option<E>> = Vec::with_capacity(components.len());
    // A mixture's own CDF is the weight-average of its components' CDFs (issue #82, stage 8e), so
    // censoring is available for the whole mixture only when every component supplies one: a
    // `point_mass` always does (its CDF is a data-only step function at its own value); a
    // `distribution` component does when its family has a CDF (stage 8a-8d) *and* it has no
    // `exclude` list -- a hurdle's truncated CDF is not implemented (documented remaining gap:
    // it would need to sum the excluded masses below the threshold, the same shape of work as the
    // family CDFs themselves, not yet done).
    let mut component_cdfs: Vec<Option<Cdf>> = Vec::with_capacity(components.len());
    for (component, logit) in components.iter().zip(&logits) {
        let log_weight = logit.clone() - log_norm.clone();
        match component {
            MixedComponent::PointMass { value, .. } => {
                indicators.push(select(SelectComparison::Eq, y(), c(*value), c(1.0), c(0.0)));
                terms.push(select(
                    SelectComparison::Eq,
                    y(),
                    c(*value),
                    log_weight,
                    c(NO_MASS),
                ));
                means.push(Some(c(*value)));
                let v = *value;
                component_cdfs.push(Some(Cdf::new(
                    move |x: E| select(SelectComparison::Gt, x, c(v), c(0.0), c(NO_MASS)),
                    move |x: E| select(SelectComparison::Gt, c(v), x, c(0.0), c(NO_MASS)),
                )));
            }
            MixedComponent::Distribution {
                family,
                parameters,
                exclude,
                ..
            } => {
                let Bound {
                    params,
                    prediction_bound,
                    ..
                } = bind(*family, parameters)?;
                uses_prediction |= !prediction_bound.is_empty();
                for v in exclude {
                    if !in_support(*family, &params, *v)? {
                        return Err(structure_error(format!(
                            "`exclude` value {v} is outside the support of {}, so it removes nothing",
                            family.name()
                        )));
                    }
                }
                let (density, cdf, mean) = formulas(*family, &params);
                let mut off = exclude.clone();
                if !family.is_discrete() {
                    off.extend(&atoms);
                }
                let indicator = support_indicator(*family, &params, &off);
                let (nll, mean) = if exclude.is_empty() {
                    component_cdfs.push(cdf);
                    (density, mean)
                } else {
                    component_cdfs.push(None);
                    let masses: Vec<E> = exclude
                        .iter()
                        .map(|v| at_point(*v, || formulas(*family, &params).0).neg_exp())
                        .collect();
                    let removed = sum(masses.clone());
                    let kept = (-removed.clone()).log1p();
                    let removed_first_moment = sum(masses
                        .into_iter()
                        .zip(exclude)
                        .map(|(m, v)| m * c(*v))
                        .collect());
                    let mean = mean.map(|m| (m - removed_first_moment) / (c(1.0) - removed));
                    (density + kept, mean)
                };
                terms.push(select(
                    SelectComparison::Gt,
                    indicator.clone(),
                    c(0.0),
                    log_weight - nll,
                    c(NO_MASS),
                ));
                indicators.push(indicator);
                means.push(mean);
            }
        }
    }
    let censoring_cdf: Option<Cdf> = component_cdfs
        .into_iter()
        .collect::<Option<Vec<Cdf>>>()
        .map(|cdfs| {
            let log_weights: Vec<E> = logits
                .iter()
                .map(|logit| logit.clone() - log_norm.clone())
                .collect();
            let (cdfs_left, weights_left) = (cdfs, log_weights);
            let (cdfs_right, weights_right) = (cdfs_left.clone(), weights_left.clone());
            Cdf::new(
                move |x: E| {
                    logsumexp(
                        cdfs_left
                            .iter()
                            .zip(&weights_left)
                            .map(|(cdf, w)| w.clone() + (cdf.log_cdf)(x.clone()))
                            .collect(),
                    )
                },
                move |x: E| {
                    logsumexp(
                        cdfs_right
                            .iter()
                            .zip(&weights_right)
                            .map(|(cdf, w)| w.clone() + (cdf.log_sf)(x.clone()))
                            .collect(),
                    )
                },
            )
        });

    let union_supported = super::require(SelectComparison::Gt, sum(indicators), c(0.0));
    let observed_nll = -logsumexp(terms) + union_supported;
    let expected_observation = means
        .into_iter()
        .zip(&logits)
        .map(|(mean, logit)| mean.map(|m| (logit.clone() - log_norm.clone()).exp() * m))
        .collect::<Option<Vec<E>>>()
        .map(sum);

    let (censored_nll, right_censored_nll, interval_censored_nll) = match censoring_cdf {
        Some(cdf) => (
            Some(cdf.left(lloq()).0),
            Some(cdf.right(uloq()).0),
            Some(cdf.interval(lloq(), uloq()).0),
        ),
        None => (None, None, None),
    };

    Ok(BuiltMixed {
        built: BuiltDistribution {
            observed_nll: observed_nll.0,
            censored_nll,
            right_censored_nll,
            interval_censored_nll,
            expected_observation: expected_observation.map(|e| e.0),
            fisher_weight: Err("a mixture has no closed-form expected information"),
            residual_ids: ids,
            uses_prediction,
            uses_lag: false,
        },
        compiled: CompiledMixed {
            components: compiled_components,
            expectation: expectation.ok(),
        },
        expected_information: match expectation {
            Ok(_) => ExpectedInformationSupport::Enumerated,
            Err(reason) => ExpectedInformationSupport::Unsupported(reason),
        },
    })
}

impl BuiltMixed {
    pub fn expected_information(&self) -> ExpectedInformationSupport {
        self.expected_information
    }
}

/// How the exact expected score-squared of a mixture can be evaluated, or why it cannot.
fn expectation_of(
    components: &[MixedComponent],
) -> std::result::Result<MixedExpectation, &'static str> {
    let atoms: Vec<f64> = components
        .iter()
        .filter_map(|component| match component {
            MixedComponent::PointMass { value, .. } => Some(*value),
            MixedComponent::Distribution { .. } => None,
        })
        .collect();
    let families: Vec<(DistributionFamily, &BTreeMap<String, ParameterBinding>)> = components
        .iter()
        .filter_map(|component| match component {
            MixedComponent::Distribution {
                family, parameters, ..
            } => Some((*family, parameters)),
            MixedComponent::PointMass { .. } => None,
        })
        .collect();
    if families.iter().all(|(family, _)| family.is_discrete()) {
        let mut start = atoms.iter().fold(0.0_f64, |low, a| low.min(a.floor()));
        for (family, parameters) in &families {
            if *family == DistributionFamily::DiscreteUniform {
                if let Some(ParameterBinding::Constant { value }) = parameters.get("lower") {
                    start = start.min(*value);
                }
            }
        }
        return Ok(MixedExpectation::Enumerate {
            start: start as i64,
        });
    }
    use DistributionFamily as F;
    let unit = |f: F| matches!(f, F::Beta | F::BetaProportion);
    let positive = |f: F| {
        matches!(
            f,
            F::Lognormal
                | F::Gamma
                | F::GammaMean
                | F::InvGamma
                | F::ChiSquare
                | F::Exponential
                | F::Weibull
                | F::WeibullPh
                | F::Gompertz
                | F::LogLogistic
                | F::Frechet
                | F::Rayleigh
        )
    };
    if families.iter().all(|(f, _)| unit(*f)) {
        if atoms.iter().any(|a| *a > 0.0 && *a < 1.0) {
            return Err(
                "a point mass inside (0, 1) beside continuous components has no \
quadrature domain",
            );
        }
        Ok(MixedExpectation::Unit)
    } else if families.iter().all(|(f, _)| positive(*f)) {
        if atoms.iter().any(|a| *a > 0.0) {
            return Err(
                "a point mass above zero beside positive continuous components has no \
quadrature domain",
            );
        }
        Ok(MixedExpectation::PositiveLine)
    } else {
        Err(
            "expected information of a continuous mixture is evaluated only when every \
component lives on (0, 1) or on the positive half line",
        )
    }
}

/// Evaluates a compiled mixture's exact `(d nll / d pred, p(y))` with first-order forward-mode
/// duals, lifted once so the hundreds of evaluations an expectation needs do not rebuild them.
struct ScoreEvaluator<'a> {
    custom: &'a CompiledCustomLikelihood,
    parameters: BTreeMap<SemanticId, ForwardValue>,
    seed: ForwardValue,
    lag: Option<ObservedLag>,
}

impl<'a> ScoreEvaluator<'a> {
    fn new(
        custom: &'a CompiledCustomLikelihood,
        prediction: f64,
        lag: Option<ObservedLag>,
    ) -> Self {
        let mut seed = ForwardValue::constant(prediction, 1);
        seed.derivatives[0] = 1.0;
        Self {
            custom,
            parameters: custom
                .parameter_ids
                .iter()
                .cloned()
                .zip(
                    custom
                        .parameter_values
                        .iter()
                        .map(|value| ForwardValue::constant(*value, 1)),
                )
                .collect(),
            seed,
            lag,
        }
    }

    /// `(score, mass)` at `y`; `None` where `y` has no mass (the nll is a domain error).
    fn at(&self, y: f64) -> Option<(f64, f64)> {
        let nll = crate::evaluate_likelihood_expression_forward_with_lag(
            &self.custom.observed_nll,
            &BTreeMap::new(),
            &self.parameters,
            &self.seed,
            Some(y),
            CensoringLimits::NONE,
            self.lag,
        )
        .ok()?;
        let (mass, score) = (math::exp(-nll.value), nll.derivatives[0]);
        (mass.is_finite() && score.is_finite()).then_some((score, mass))
    }
}

/// The most integers a count enumeration visits before the support is judged unbounded.
const MAX_ENUMERATED: i64 = 2_000_000;
/// The tail mass at which a count enumeration stops.
const ENUMERATION_TAIL: f64 = 1e-12;
/// The relative change between trapezoid refinements at which quadrature stops.
const QUADRATURE_TOLERANCE: f64 = 1e-7;
/// How far the quadrature's total probability may sit from one before the scan is redone finer.
const MASS_TOLERANCE: f64 = 1e-6;

/// The exact `E[(d nll / d pred)^2]` of a compiled mixture at `prediction`: the Fisher information
/// of the prediction. Counts are summed over their support until the remaining mass is below
/// `1e-12`; continuous components are integrated after a change of variable (the trapezoid rule,
/// which converges geometrically for these smooth, decaying integrands) refined by halving until
/// the value moves by less than `1e-7` relatively; atoms contribute their mass times the squared
/// score. The quadrature also integrates the probability itself and refuses a result whose total
/// mass is not one, so a peak the scan missed is an error rather than a silently small weight.
/// Nothing here is estimated from data.
pub fn expected_score_squared(
    custom: &CompiledCustomLikelihood,
    prediction: f64,
    lag: Option<ObservedLag>,
) -> Result<f64> {
    // A mixture carries its atoms and expectation; an observed-lag likelihood has no atoms and a
    // single expectation for the union of its branches, evaluated conditional on the record's lag.
    let (atoms, expectation): (Vec<f64>, Option<MixedExpectation>) =
        if let Some(mixture) = custom.mixed.as_ref() {
            (
                mixture
                    .components
                    .iter()
                    .filter_map(|component| match component.source {
                        CompiledMixedSource::PointMass(value) => Some(value),
                        CompiledMixedSource::Distribution { .. } => None,
                    })
                    .collect(),
                mixture.expectation,
            )
        } else if let Some(lagged) = custom.observed_lag.as_ref() {
            (Vec::new(), lagged.expectation)
        } else {
            return Err(structure_error(
                "a likelihood compiled without a mixture or a lag has no enumerated expectation",
            ));
        };
    let evaluator = ScoreEvaluator::new(custom, prediction, lag);
    match expectation.ok_or_else(|| {
        structure_error("expected information is not evaluated for this likelihood")
    })? {
        MixedExpectation::Enumerate { start } => {
            let (mut total, mut information) = (0.0, 0.0);
            for atom in atoms.iter().filter(|a| a.fract() != 0.0) {
                if let Some((score, mass)) = evaluator.at(*atom) {
                    total += mass;
                    information += mass * score * score;
                }
            }
            let last_atom = atoms.iter().fold(f64::NEG_INFINITY, |m, a| m.max(*a));
            for k in start..start + MAX_ENUMERATED {
                let y = k as f64;
                if let Some((score, mass)) = evaluator.at(y) {
                    total += mass;
                    information += mass * score * score;
                }
                if y >= last_atom && 1.0 - total < ENUMERATION_TAIL {
                    return Ok(information);
                }
            }
            Err(MantraError::Numerical(
                "the count support did not close within the enumeration limit".into(),
            ))
        }
        MixedExpectation::Unit | MixedExpectation::PositiveLine => {
            let unit = expectation == Some(MixedExpectation::Unit);
            let (mut atom_mass, mut atom_information) = (0.0, 0.0);
            for atom in &atoms {
                if let Some((score, mass)) = evaluator.at(*atom) {
                    atom_mass += mass;
                    atom_information += mass * score * score;
                }
            }
            // `(probability, information)` density in the transformed variable `u`.
            let integrand = |u: f64| -> (f64, f64) {
                let (y, jacobian) = if unit {
                    let y = 1.0 / (1.0 + math::exp(-u));
                    (y, y * (1.0 - y))
                } else {
                    (math::exp(u), math::exp(u))
                };
                evaluator.at(y).map_or((0.0, 0.0), |(score, density)| {
                    (density * jacobian, density * score * score * jacobian)
                })
            };
            let span = 40.0;
            let mut coarse = 2.0;
            for _ in 0..3 {
                let count = (2.0 * span / coarse) as usize;
                let values: Vec<f64> = (0..=count)
                    .map(|j| integrand(-span + coarse * j as f64).0)
                    .collect();
                let peak = values.iter().fold(0.0_f64, |m, v| m.max(*v));
                if peak > 0.0 {
                    let first = values.iter().position(|v| *v > 1e-18 * peak).unwrap();
                    let last = values.iter().rposition(|v| *v > 1e-18 * peak).unwrap();
                    let lower = -span + coarse * first.saturating_sub(4) as f64;
                    let upper = -span + coarse * (last + 4).min(count) as f64;
                    let mut step = coarse;
                    let ends = (integrand(lower), integrand(upper));
                    let (mut mass, mut information) =
                        (0.5 * (ends.0 .0 + ends.1 .0), 0.5 * (ends.0 .1 + ends.1 .1));
                    let mut u = lower + step;
                    while u < upper {
                        let (m, i) = integrand(u);
                        mass += m;
                        information += i;
                        u += step;
                    }
                    (mass, information) = (mass * step, information * step);
                    for _ in 0..6 {
                        let (mut mid_mass, mut mid_information) = (0.0, 0.0);
                        let mut u = lower + step / 2.0;
                        while u < upper {
                            let (m, i) = integrand(u);
                            mid_mass += m;
                            mid_information += i;
                            u += step;
                        }
                        step /= 2.0;
                        let refined = (
                            0.5 * mass + mid_mass * step,
                            0.5 * information + mid_information * step,
                        );
                        let converged = (refined.1 - information).abs()
                            <= QUADRATURE_TOLERANCE * refined.1.abs()
                            && (refined.0 - mass).abs() <= QUADRATURE_TOLERANCE * refined.0.abs();
                        (mass, information) = refined;
                        if converged {
                            break;
                        }
                    }
                    // A window clipped at the scan boundary still has mass beyond it (a density
                    // singular at an end, `alpha < 1`, decays only like `e^{alpha u}` in `u`). Its
                    // integrand is asymptotically exponential there, so the remainder is the
                    // boundary value over the decay rate.
                    for (clipped, at, inward) in [
                        (lower <= -span, lower, coarse),
                        (upper >= span, upper, -coarse),
                    ] {
                        if !clipped {
                            continue;
                        }
                        let (edge, next) = (integrand(at), integrand(at + inward));
                        for (edge_value, next_value, total) in [
                            (edge.0, next.0, &mut mass),
                            (edge.1, next.1, &mut information),
                        ] {
                            if edge_value > 0.0 && next_value > 0.0 {
                                let rate = math::ln(next_value / edge_value) / inward.abs();
                                // The integrand grows inward, so `rate > 0` is a decaying tail.
                                if rate > 1e-3 {
                                    *total += edge_value / rate;
                                }
                            }
                        }
                    }
                    if (atom_mass + mass - 1.0).abs() < MASS_TOLERANCE {
                        return Ok(atom_information + information);
                    }
                }
                coarse /= 4.0;
            }
            Err(MantraError::Numerical(
                "the continuous part of the mixture did not integrate to its probability; its \
density is too concentrated for the quadrature scan"
                    .into(),
            ))
        }
    }
}

impl E {
    /// `exp(-self)`: the mass or density behind a negative log-likelihood.
    fn neg_exp(self) -> E {
        (-self).exp()
    }
}
