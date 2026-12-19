//! Prior policies (issue #383, `docs/population-priors.md` section 17): each derives a new declared
//! prior document from a base one by named, recorded steps, so that a changed prior policy is a
//! new declared analysis and never an edit hidden inside a fit. The derived document keeps the
//! base's provenance (its data ancestry still guards reuse of the events) and records the base's
//! digest and every step.
//!
//! The steps answer different questions and are kept apart:
//!
//! * `retain`: the base as declared.
//! * `weaken`: a Gaussian factor's precision on the named coordinates multiplied by a declared
//!   `precision_multiplier` in `(0, 1)`, correlations kept.
//! * `release`: the named parameters taken out of their factors. A Gaussian keeps the **marginal**
//!   of the remaining coordinates (the covariance's sub-block), never the precision's sub-block,
//!   which would condition on the released coordinate.
//! * `proper_weak_target`: declared proper factors added on parameters no factor covers.
//! * `skeptical_deviation`: a centred normal on a deviation parameter no factor covers, the
//!   reference relationship it departs from kept as declared.
//! * `hold`: the named parameters released from the prior and returned as a held-parameter
//!   request. Holding is a separate request, never an extremely small prior SD.
//! * `recenter`: a reference covariate value moved, which moves the typical value: on the chart,
//!   `t' = t + shift * b` for the typical value's coordinate `t` and the coefficient `b` of a power
//!   (or exponential) covariate model, so a Gaussian over `(t, b)` maps to the Gaussian with mean
//!   `A m` and covariance `A C A'`, `A = [[1, shift], [0, 1]]`. Never a relabelling of `b`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use mantra_model::held::{HeldParameterRequest, HeldTarget, HELD_PARAMETER_REQUEST_SCHEMA};
use mantra_types::{MantraError, Result, SemanticId};

use super::document::{
    NormalDispersion, PopulationPriorDocument, PopulationPriorFactor, PriorMeasure, ScalarFamily,
};

/// The schema id of a prior-policy request.
pub const PRIOR_POLICY_SCHEMA: &str = "mantra.prior-policy/v1alpha1";

/// The ordered steps that derive one prior from a base prior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorPolicyRequest {
    /// Always [`PRIOR_POLICY_SCHEMA`].
    pub schema_version: String,
    /// What the derived prior is called in reports; never read.
    pub label: String,
    /// Applied in order; at least one.
    pub steps: Vec<PriorPolicyStep>,
}

/// One step of a prior policy (the module documentation gives each one's question).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PriorPolicyStep {
    Retain,
    Weaken {
        parameters: Vec<String>,
        /// In `(0, 1)`: the precision is multiplied by it, the covariance divided.
        precision_multiplier: f64,
    },
    Release {
        parameters: Vec<String>,
    },
    ProperWeakTarget {
        factors: Vec<PopulationPriorFactor>,
    },
    SkepticalDeviation {
        /// A real-domain deviation parameter of the model.
        parameter: String,
        /// The normal's SD about zero, on the parameter's own value.
        sd: f64,
    },
    Hold {
        parameters: Vec<String>,
    },
    Recenter {
        /// The typical value whose reference moves, on its fit chart.
        typical: String,
        /// The covariate coefficient whose predictor is recentred.
        coefficient: String,
        /// The predictor's change at the new reference: `ln(new / old)` for a power model.
        shift: f64,
    },
}

impl PriorPolicyStep {
    pub fn word(&self) -> &'static str {
        match self {
            Self::Retain => "retain",
            Self::Weaken { .. } => "weaken",
            Self::Release { .. } => "release",
            Self::ProperWeakTarget { .. } => "proper_weak_target",
            Self::SkepticalDeviation { .. } => "skeptical_deviation",
            Self::Hold { .. } => "hold",
            Self::Recenter { .. } => "recenter",
        }
    }
}

/// What a derived prior records of its derivation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorPolicyRecord {
    pub label: String,
    /// The canonical SHA-256 of the base document.
    pub base_digest: String,
    pub steps: Vec<PriorPolicyStep>,
    /// The parameters a `hold` step took out of the prior: the analysis holds them by the
    /// held-parameter request returned beside the document.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held: Vec<String>,
}

/// The derived prior, and the held-parameter request a `hold` step makes.
#[derive(Debug, Clone, PartialEq)]
pub struct PriorPolicyOutcome {
    pub document: PopulationPriorDocument,
    pub held: Option<HeldParameterRequest>,
}

fn refused(message: impl Into<String>) -> MantraError {
    MantraError::Validation(format!("prior policy: {}", message.into()))
}

/// An error's message without a nested `prior policy: ` prefix.
fn strip(error: &MantraError) -> String {
    let text = error.to_string();
    match text.find("prior policy: ") {
        Some(at) => text[at + "prior policy: ".len()..].to_string(),
        None => text,
    }
}

/// Derives the prior `request` declares from `base`. Every step is checked against what the
/// working document holds when it runs; the result is validated as any declared prior is.
pub fn apply_prior_policy(
    base: &PopulationPriorDocument,
    request: &PriorPolicyRequest,
) -> Result<PriorPolicyOutcome> {
    if request.schema_version != PRIOR_POLICY_SCHEMA {
        return Err(refused(format!(
            "schema_version must be {PRIOR_POLICY_SCHEMA}, not {}",
            request.schema_version
        )));
    }
    if request.steps.is_empty() {
        return Err(refused(
            "a policy needs at least one step (`retain` keeps the base)",
        ));
    }
    base.validate()?;
    let mut factors = base.factors.clone();
    let mut held: Vec<String> = Vec::new();
    for (index, step) in request.steps.iter().enumerate() {
        let at = |error: MantraError| {
            refused(format!("step {index} ({}): {}", step.word(), strip(&error)))
        };
        match step {
            PriorPolicyStep::Retain => {}
            PriorPolicyStep::Weaken {
                parameters,
                precision_multiplier,
            } => weaken(&mut factors, parameters, *precision_multiplier).map_err(at)?,
            PriorPolicyStep::Release { parameters } => {
                release(&mut factors, parameters, true).map_err(at)?
            }
            PriorPolicyStep::ProperWeakTarget { factors: added } => {
                add_proper(&mut factors, added).map_err(at)?
            }
            PriorPolicyStep::SkepticalDeviation { parameter, sd } => {
                if !(sd.is_finite() && *sd > 0.0) {
                    return Err(at(refused(format!(
                        "the deviation's sd must be finite and positive, got {sd}"
                    ))));
                }
                let factor = PopulationPriorFactor::Scalar {
                    parameter: parameter.clone(),
                    measure: PriorMeasure::Natural,
                    chart: None,
                    family: ScalarFamily::Normal {
                        mean: 0.0,
                        dispersion: NormalDispersion::Sd(*sd),
                    },
                    support: None,
                };
                add_proper(&mut factors, &[factor]).map_err(at)?
            }
            PriorPolicyStep::Hold { parameters } => {
                release(&mut factors, parameters, false).map_err(at)?;
                for parameter in parameters {
                    if held.contains(parameter) {
                        return Err(at(refused(format!("`{parameter}` is held twice"))));
                    }
                    held.push(parameter.clone());
                }
            }
            PriorPolicyStep::Recenter {
                typical,
                coefficient,
                shift,
            } => recenter(&mut factors, typical, coefficient, *shift).map_err(at)?,
        }
    }
    let document = PopulationPriorDocument {
        schema_version: base.schema_version.clone(),
        description: base.description.clone(),
        factors,
        provenance: base.provenance.clone(),
        policy: Some(PriorPolicyRecord {
            label: request.label.clone(),
            base_digest: base.digest()?,
            steps: request.steps.clone(),
            held: held.clone(),
        }),
    };
    document.validate()?;
    let held = (!held.is_empty()).then(|| HeldParameterRequest {
        schema_version: HELD_PARAMETER_REQUEST_SCHEMA.into(),
        held: held
            .iter()
            .map(|id| HeldTarget::Parameter {
                id: SemanticId(id.clone()),
            })
            .collect(),
    });
    Ok(PriorPolicyOutcome { document, held })
}

/// Where `parameter` is in `factors`: the factor and its position in the factor's targets (for a
/// scalar, multivariate normal or flat factor, its position among the factor's parameters).
fn locate(factors: &[PopulationPriorFactor], parameter: &str) -> Option<(usize, usize)> {
    factors.iter().enumerate().find_map(|(index, factor)| {
        factor
            .targets()
            .iter()
            .position(|name| name == parameter)
            .map(|position| (index, position))
    })
}

fn describe(factor: &PopulationPriorFactor) -> String {
    match factor {
        PopulationPriorFactor::Scalar {
            parameter, family, ..
        } => format!("the {} factor on `{parameter}`", family.name()),
        other => format!("the {} factor", other.kind_label()),
    }
}

/// A multivariate normal's effective covariance: the declared covariance, or the inverse of the
/// declared precision, divided by its precision multiplier.
fn effective_covariance(
    covariance: &Option<Vec<Vec<f64>>>,
    precision: &Option<Vec<Vec<f64>>>,
    multiplier: Option<f64>,
) -> Result<Vec<Vec<f64>>> {
    let w = multiplier.unwrap_or(1.0);
    let matrix = match (covariance, precision) {
        (Some(c), None) => c.clone(),
        (None, Some(p)) => super::linear::inverse_from_lower(&mantra_model::cholesky(p)?),
        _ => {
            return Err(refused(
                "a multivariate normal declares exactly one of covariance and precision",
            ))
        }
    };
    Ok(matrix
        .into_iter()
        .map(|row| row.into_iter().map(|v| v / w).collect())
        .collect())
}

/// A Gaussian over chart or natural coordinates: a multivariate normal, or a scalar normal as a
/// one-dimensional one.
struct Gaussian {
    parameters: Vec<String>,
    charts: Option<Vec<String>>,
    measure: PriorMeasure,
    mean: Vec<f64>,
    covariance: Vec<Vec<f64>>,
}

impl Gaussian {
    fn of(factor: &PopulationPriorFactor, verb: &str) -> Result<Self> {
        match factor {
            PopulationPriorFactor::MultivariateNormal {
                parameters,
                measure,
                charts,
                mean,
                covariance,
                precision,
                precision_multiplier,
                support,
            } => {
                if support.is_some() {
                    return Err(refused(format!(
                        "the truncated multivariate normal over {parameters:?} is not {verb}: \
                         its truncation renormalizes the declared density, which is then no \
                         Gaussian"
                    )));
                }
                Ok(Self {
                    parameters: parameters.clone(),
                    charts: charts.clone(),
                    measure: *measure,
                    mean: mean.clone(),
                    covariance: effective_covariance(
                        covariance,
                        precision,
                        *precision_multiplier,
                    )?,
                })
            }
            PopulationPriorFactor::Scalar {
                parameter,
                measure,
                chart,
                family: ScalarFamily::Normal { mean, dispersion },
                support: None,
            } => {
                let sd = dispersion.sd(*mean)?;
                Ok(Self {
                    parameters: vec![parameter.clone()],
                    charts: chart.clone().map(|c| vec![c]),
                    measure: *measure,
                    mean: vec![*mean],
                    covariance: vec![vec![sd * sd]],
                })
            }
            other => Err(refused(format!(
                "{} is not {verb}: only a Gaussian (a normal or multivariate normal factor with \
                 no truncation) is; restate it by hand",
                describe(other)
            ))),
        }
    }

    /// Written back as a factor: a scalar normal where it is one-dimensional.
    fn into_factor(self) -> PopulationPriorFactor {
        if self.parameters.len() == 1 {
            return PopulationPriorFactor::Scalar {
                parameter: self.parameters[0].clone(),
                measure: self.measure,
                chart: self.charts.map(|c| c[0].clone()),
                family: ScalarFamily::Normal {
                    mean: self.mean[0],
                    dispersion: NormalDispersion::Sd(self.covariance[0][0].sqrt()),
                },
                support: None,
            };
        }
        PopulationPriorFactor::MultivariateNormal {
            parameters: self.parameters,
            measure: self.measure,
            charts: self.charts,
            mean: self.mean,
            covariance: Some(self.covariance),
            precision: None,
            precision_multiplier: None,
            support: None,
        }
    }

    /// The two independent Gaussians as one, block-diagonal.
    fn merged(self, other: Self) -> Result<Self> {
        let charts = match (self.charts, other.charts) {
            (Some(x), Some(y)) => Some(x.into_iter().chain(y).collect()),
            (None, None) => None,
            _ => {
                return Err(refused(
                    "the two factors are on different measures and are not merged",
                ))
            }
        };
        if self.measure != other.measure {
            return Err(refused(
                "the two factors are on different measures and are not merged",
            ));
        }
        let (na, nb) = (self.parameters.len(), other.parameters.len());
        let mut covariance = vec![vec![0.0; na + nb]; na + nb];
        for (i, row) in self.covariance.iter().enumerate() {
            covariance[i][..na].copy_from_slice(row);
        }
        for (i, row) in other.covariance.iter().enumerate() {
            covariance[na + i][na..].copy_from_slice(row);
        }
        Ok(Self {
            parameters: self.parameters.into_iter().chain(other.parameters).collect(),
            charts,
            measure: self.measure,
            mean: self.mean.into_iter().chain(other.mean).collect(),
            covariance,
        })
    }
}

fn weaken(factors: &mut [PopulationPriorFactor], parameters: &[String], w: f64) -> Result<()> {
    if !(w.is_finite() && w > 0.0 && w < 1.0) {
        return Err(refused(format!(
            "weaken needs a precision_multiplier in (0, 1), got {w}: a multiplier of one retains \
             the prior and one above it strengthens it"
        )));
    }
    for parameter in parameters {
        let Some((index, _)) = locate(factors, parameter) else {
            return Err(refused(format!(
                "no factor covers `{parameter}`: there is nothing to weaken"
            )));
        };
        let mut gaussian = Gaussian::of(&factors[index], "weakened")?;
        let scale = 1.0 / w.sqrt();
        let k = gaussian
            .parameters
            .iter()
            .position(|n| n == parameter)
            .expect("located");
        // D C D, D the identity but 1/sqrt(w) at k: the coordinate's marginal precision is
        // multiplied by w and every correlation kept.
        for (i, row) in gaussian.covariance.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                if i == k {
                    *value *= scale;
                }
                if j == k {
                    *value *= scale;
                }
            }
        }
        factors[index] = gaussian.into_factor();
    }
    Ok(())
}

/// Takes `parameters` out of the factors that cover them. `required`: a parameter no factor
/// covers is refused (a `release` of nothing); a `hold` takes what is there.
fn release(
    factors: &mut Vec<PopulationPriorFactor>,
    parameters: &[String],
    required: bool,
) -> Result<()> {
    for parameter in parameters {
        let Some((index, position)) = locate(factors, parameter) else {
            if required {
                return Err(refused(format!(
                    "no factor covers `{parameter}`: there is nothing to release"
                )));
            }
            continue;
        };
        match &mut factors[index] {
            PopulationPriorFactor::Scalar { .. } => {
                factors.remove(index);
            }
            PopulationPriorFactor::Flat {
                parameters: names,
                effects,
                ..
            } => {
                names.remove(position);
                if names.is_empty() && effects.is_empty() {
                    factors.remove(index);
                }
            }
            PopulationPriorFactor::MultivariateNormal { .. } => {
                let gaussian = Gaussian::of(&factors[index], "released from")?;
                let keep: Vec<usize> = (0..gaussian.parameters.len())
                    .filter(|&i| i != position)
                    .collect();
                // The marginal of the rest: the covariance's sub-block.
                let marginal = Gaussian {
                    parameters: keep
                        .iter()
                        .map(|&i| gaussian.parameters[i].clone())
                        .collect(),
                    charts: gaussian
                        .charts
                        .map(|c| keep.iter().map(|&i| c[i].clone()).collect()),
                    measure: gaussian.measure,
                    mean: keep.iter().map(|&i| gaussian.mean[i]).collect(),
                    covariance: keep
                        .iter()
                        .map(|&i| keep.iter().map(|&j| gaussian.covariance[i][j]).collect())
                        .collect(),
                };
                factors[index] = marginal.into_factor();
            }
            other => {
                return Err(refused(format!(
                    "`{parameter}` is read by {}, which no step rewrites",
                    describe(other)
                )))
            }
        }
    }
    Ok(())
}

fn add_proper(
    factors: &mut Vec<PopulationPriorFactor>,
    added: &[PopulationPriorFactor],
) -> Result<()> {
    if added.is_empty() {
        return Err(refused("no factor to add"));
    }
    for factor in added {
        let names: Vec<String> = match factor {
            PopulationPriorFactor::Scalar { parameter, .. } => vec![parameter.clone()],
            PopulationPriorFactor::MultivariateNormal { parameters, .. } => parameters.clone(),
            other => {
                return Err(refused(format!(
                    "an added factor is a proper scalar or multivariate normal factor, not a {}",
                    other.kind_label()
                )))
            }
        };
        for name in &names {
            if locate(factors, name).is_some() {
                return Err(refused(format!(
                    "`{name}` already has a factor: release it first, so the prior on it is \
                     counted once"
                )));
            }
        }
        factors.push(factor.clone());
    }
    Ok(())
}

fn recenter(
    factors: &mut Vec<PopulationPriorFactor>,
    typical: &str,
    coefficient: &str,
    shift: f64,
) -> Result<()> {
    if !shift.is_finite() {
        return Err(refused(format!("the shift must be finite, got {shift}")));
    }
    if typical == coefficient {
        return Err(refused(
            "the typical value and the coefficient are one parameter",
        ));
    }
    let (t_index, b_index) = match (locate(factors, typical), locate(factors, coefficient)) {
        (Some((t, _)), Some((b, _))) => (t, b),
        // t' = t + shift b with t unpenalized: the prior over (t', b) is unpenalized in t' and
        // b's own, so nothing changes.
        (None, _) => return Ok(()),
        (Some(_), None) => {
            return Err(refused(format!(
                "`{typical}` has a prior and `{coefficient}` none: t' = t + shift b with b \
                 unpenalized leaves no proper prior on the recentred typical value; declare \
                 `{coefficient}`'s prior first"
            )))
        }
    };
    // One Gaussian over both, merged block-diagonally where they are independent factors.
    let first = Gaussian::of(&factors[t_index], "recentred")?;
    let mut gaussian = if t_index == b_index {
        first
    } else {
        first.merged(Gaussian::of(&factors[b_index], "recentred")?)?
    };
    if gaussian.measure != PriorMeasure::Chart {
        return Err(refused(format!(
            "recentring is linear on the chart coordinates; the prior over `{typical}` and \
             `{coefficient}` is on the natural measure, which a linear map does not carry"
        )));
    }
    let t = gaussian
        .parameters
        .iter()
        .position(|n| n == typical)
        .expect("merged");
    let b = gaussian
        .parameters
        .iter()
        .position(|n| n == coefficient)
        .expect("merged");
    // A = I + shift e_t e_b': mean A m, covariance A C A'. Row t of A C is C_t. + shift C_b.;
    // then column t of (A C) A' is (A C)_.t + shift (A C)_.b.
    gaussian.mean[t] += shift * gaussian.mean[b];
    let c = &mut gaussian.covariance;
    let row_b = c[b].clone();
    for (value, add) in c[t].iter_mut().zip(&row_b) {
        *value += shift * add;
    }
    for row in c.iter_mut() {
        row[t] += shift * row[b];
    }
    let factor = gaussian.into_factor();
    // The merged factor replaces both, in the first one's place.
    let (low, high) = (t_index.min(b_index), t_index.max(b_index));
    if low != high {
        factors.remove(high);
    }
    factors[low] = factor;
    Ok(())
}

/// Two estimated fixed effects that enter every individual parameter of every subject
/// identically, so that the data identify only their sum: moving either one's chart coordinate
/// by the same step gives the same individual parameters at every subject, and moves some. A
/// prior then selects their split, which no data inform (issue #383).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StructuralRedundancy {
    pub first: String,
    pub second: String,
}

/// The chart step the structural check moves a coordinate by.
const REDUNDANCY_STEP: f64 = 1e-3;

/// Every pair of estimated fixed effects of `plan` that enter every subject's individual
/// parameters identically ([`StructuralRedundancy`]), checked at `plan`'s point with each
/// subject's covariates bound as the engine binds them. Equality is to `1e-12` relative to the
/// parameter: a test of the model's structure at these subjects, never a rank decision on an
/// information.
pub fn structural_redundancies(
    plan: &mantra_model::ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
) -> Result<Vec<StructuralRedundancy>> {
    let base = crate::chart::read_coordinates(plan)?;
    let ids = plan.free_fixed_parameter_ids();
    let fixed = base.fixed().len();
    let zeros = vec![0.0; plan.eta_ids.len()];
    let values_at = |shifted: Option<usize>| -> Result<Vec<f64>> {
        let mut x = base.to_vec();
        if let Some(index) = shifted {
            x[index] += REDUNDANCY_STEP;
        }
        let moved = crate::apply_coordinates(plan, &base.with_vec(&x))?;
        let mut all = Vec::new();
        for subject in &population.subjects {
            let bound = mantra_engine::covariates::bind_subject_covariates(&moved, subject)?;
            let values = bound
                .as_ref()
                .unwrap_or(&moved)
                .evaluate_all_individual_parameters(&zeros)?;
            all.extend(values.into_iter().map(|(_, v)| v));
        }
        Ok(all)
    };
    let at_base = values_at(None)?;
    let moved: Vec<Vec<f64>> = (0..fixed)
        .map(|i| values_at(Some(i)))
        .collect::<Result<_>>()?;
    let same = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= 1e-12 * x.abs().max(y.abs()))
    };
    let mut found = Vec::new();
    for i in 0..fixed {
        if same(&moved[i], &at_base) {
            continue; // the coordinate moves nothing at these subjects: no pair to report
        }
        for j in i + 1..fixed {
            if same(&moved[i], &moved[j]) {
                found.push(StructuralRedundancy {
                    first: ids[i].0.clone(),
                    second: ids[j].0.clone(),
                });
            }
        }
    }
    Ok(found)
}
