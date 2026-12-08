//! The full model on the bank (`docs/postre.md` section 7b, "The full model"): every candidate
//! group at its richest form fitted at once on the recycled objective, read as an effect-size
//! estimator, the full fixed-effects model's reading of the covariates (FFEM). Nothing is
//! selected by default: each coefficient is reported with its standard error and interval from
//! the objective's own Hessian, each group with its Wald test, and each covariate with the
//! contrasts its effect makes across the observed range.
//!
//! - **Fit.** On a draw bank the fit is followed (`crate::follow`): the full model moves subjects
//!   furthest from the base fit. Every location and Omega are re-estimated with the coefficients.
//! - **Uncertainty.** The coefficients' covariance is their block of the inverse Hessian of the
//!   recycled objective at the fit, so it carries the locations' and Omega's uncertainty and not
//!   that of what the bank holds (residual parameters; on a marginal bank, Omega). It is the
//!   uncertainty of this objective's estimate; the exact full model's refit is the comparison
//!   (`mantra postre refit`). The importance estimate's Monte Carlo error is not in it.
//! - **Contrasts.** For a numeric covariate, the group's effect at the declared quantiles of its
//!   observed values (Hyndman–Fan type 7; the 5th and 95th percentiles by default, as
//!   `mantra frem report`), against its reference; for a categorical one, each level's against
//!   the reference level. On a log chart the contrast is also given as a ratio.
//! - **Clinical relevance** (opt-in, `clinical_relevance {lower, upper}`): a contrast's ratio
//!   interval wholly outside the band is `relevant`, wholly inside `not_relevant`, and
//!   `inconclusive` otherwise; the groups with a relevant contrast are then listed as selected.
//!   A group on another chart has no ratio and no verdict.

use mantra_authoring::{term_functions, CovariateTerm, TermValue};
use mantra_data::{SegmentedPopulation, SeriesValue};
use mantra_screening::covariate_score::candidates::CovariateFacts;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::methods::{Prepared, RecycledFit};
use crate::MATURITY;

pub const POSTRE_FULL_MODEL_SCHEMA: &str = "mantra.postre-full-model/v1alpha1";

/// A band of effect ratios inside which a covariate's effect does not matter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClinicalRelevance {
    pub lower: f64,
    pub upper: f64,
}

/// The full model's reading (`mantra postre full-model`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FullModelRequest {
    /// The intervals' two-sided level.
    #[serde(default = "default_level")]
    pub level: f64,
    /// The quantiles of a numeric covariate's observed values its contrasts are taken at.
    #[serde(default = "default_quantiles")]
    pub contrast_quantiles: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clinical_relevance: Option<ClinicalRelevance>,
    /// The trust region's iteration budget for the fit.
    #[serde(default = "default_iterations")]
    pub max_iterations: usize,
}

fn default_level() -> f64 {
    0.95
}
fn default_quantiles() -> Vec<f64> {
    vec![0.05, 0.95]
}
fn default_iterations() -> usize {
    crate::aalasso::FULL_FIT_ITERATIONS
}

impl FullModelRequest {
    pub fn validate(&self) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        if !(self.level > 0.0 && self.level < 1.0) {
            return refuse(format!("a level lies in (0, 1), not {}", self.level));
        }
        if self
            .contrast_quantiles
            .iter()
            .any(|q| !(0.0..=1.0).contains(q))
        {
            return refuse("a contrast quantile lies in [0, 1]".into());
        }
        if let Some(band) = &self.clinical_relevance {
            if !(band.lower > 0.0 && band.lower < band.upper && band.upper.is_finite()) {
                return refuse(format!(
                    "a clinical relevance band has 0 < lower < upper, not [{}, {}]",
                    band.lower, band.upper
                ));
            }
        }
        if self.max_iterations == 0 {
            return refuse("the full model's fit needs at least one iteration".into());
        }
        Ok(())
    }
}

/// An estimate with its standard error and interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Interval {
    pub estimate: f64,
    pub standard_error: f64,
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoefficientEstimate {
    pub label: String,
    #[serde(flatten)]
    pub interval: Interval,
}

/// A group's effect at one covariate value against its reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Contrast {
    /// `q0.05` (a quantile) or the level's coefficient id.
    pub at: String,
    /// The covariate value, where it is a number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// The level the contrast is taken at, for a categorical covariate (issue #380).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// The effect on the parameter's chart.
    pub shift: Interval,
    /// `exp(shift)` with its interval's ends, on a log chart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<[f64; 3]>,
    /// `relevant`, `not_relevant` or `inconclusive` against the request's band.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relevance: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupEffect {
    pub group: String,
    /// What the group's contrasts are contrasts of and against (issue #380): the parameter,
    /// its chart (`log`: a shift is a log ratio), the covariate, its declared unit, and the
    /// reference value or level every contrast is taken against.
    pub individual_parameter: String,
    pub chart: String,
    pub covariate: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_level: Option<String>,
    pub df: usize,
    /// `b_g' C_gg^-1 b_g` and its chi-square tail on `df`.
    pub wald: f64,
    pub p_value: f64,
    pub coefficients: Vec<CoefficientEstimate>,
    pub contrasts: Vec<Contrast>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FullModelReport {
    pub schema_version: String,
    pub maturity: String,
    pub bank_digest: String,
    pub objective: String,
    pub request: FullModelRequest,
    /// The full model's fit: its coefficients and every nuisance coordinate.
    pub fit: RecycledFit,
    pub groups: Vec<GroupEffect>,
    /// Under a clinical relevance band: the groups with a relevant contrast.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relevant_groups: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redraws: Vec<crate::individual::RedrawRound>,
    pub note: String,
}

const NOTE: &str = "Every candidate group is estimated at once on the recycled objective; the \
                    intervals are from that objective's Hessian at its fit and carry neither the \
                    held parameters' uncertainty nor the importance estimate's Monte Carlo error. \
                    No group is selected unless a clinical relevance band is declared.";

/// A contrast point: where it is, its value or level, and the dictionary row there.
pub(crate) type ContrastPoint = (String, Option<f64>, Option<String>, Vec<f64>);

/// What a group's contrasts are taken at and against.
pub(crate) struct ContrastFrame {
    pub points: Vec<ContrastPoint>,
    pub unit: Option<String>,
    pub reference: Option<f64>,
    pub reference_level: Option<String>,
}

/// The covariate values `group`'s contrasts are taken at (each level of a categorical covariate,
/// the declared quantiles of a numeric one's observed values over `subjects`), with its
/// form `form`'s functions there.
pub(crate) fn contrast_frame(
    population: &SegmentedPopulation,
    subjects: &[String],
    group: &crate::candidates::Group,
    form: &crate::candidates::GroupForm,
    quantiles: &[f64],
) -> Result<ContrastFrame> {
    let width = form.coefficients.len();
    let mut points: Vec<ContrastPoint> = Vec::new();
    let facts = CovariateFacts::of(population, &group.covariate);
    let unit = match facts.as_ref().map(|facts| &facts.value) {
        Some(mantra_data::DeclaredValueType::Numeric { unit, .. }) => Some(unit.clone()),
        _ => None,
    };
    let (reference, reference_level) = match form.covariate_term()? {
        CovariateTerm::Linear { reference, .. }
        | CovariateTerm::FractionalPolynomial { reference, .. }
        | CovariateTerm::RestrictedCubicSpline { reference, .. } => (Some(*reference), None),
        CovariateTerm::TreatmentContrasts {
            reference_level, ..
        } => (None, Some(reference_level.clone())),
    };
    match form.covariate_term()? {
        CovariateTerm::TreatmentContrasts {
            levels,
            reference_level,
        } => {
            let others = levels.iter().filter(|level| *level != reference_level);
            for (k, (id, level)) in form.coefficients.iter().zip(others).enumerate() {
                let mut f = vec![0.0; width];
                f[k] = 1.0;
                points.push((id.clone(), None, Some(level.clone()), f));
            }
        }
        term => {
            let facts = facts.as_ref().ok_or_else(|| {
                MantraError::Validation(format!("no covariate `{}`", group.covariate))
            })?;
            let observed: Vec<f64> = subjects
                .iter()
                .filter_map(|id| match facts.values.get(id).and_then(|v| v.first()) {
                    Some(SeriesValue::Number(value)) => Some(*value),
                    _ => None,
                })
                .collect();
            for &q in quantiles {
                let (value, _) = mantra_types::quantile::quantile(
                    &observed,
                    q,
                    mantra_types::quantile::QuantileType::Type7,
                );
                let Some(value) = value else { continue };
                if let Some(f) = term_functions(term, &TermValue::Numeric(value)) {
                    points.push((format!("q{q}"), Some(value), None, f));
                }
            }
        }
    }
    Ok(ContrastFrame {
        points,
        unit,
        reference,
        reference_level,
    })
}

/// The full model's report from its fit `fit` on `prepared`'s bank.
pub fn full_model(
    prepared: &Prepared,
    population: &SegmentedPopulation,
    request: &FullModelRequest,
    fit: RecycledFit,
) -> Result<FullModelReport> {
    request.validate()?;
    let dictionary = &prepared.dictionary;
    let full = dictionary.full();
    let columns = dictionary.columns(&full);
    let objective = prepared.objective(&full);
    let mut x = fit.coefficients.clone();
    x.extend(fit.shared.iter().map(|value| value.value));
    let numerical = |why: &str| MantraError::Numerical(format!("the full model: {why}"));
    let at = objective
        .evaluate(&x)
        .map_err(|_| numerical("its fit is outside support"))?;
    let lower = mantra_model::cholesky(&at.hessian)
        .map_err(|_| numerical("its Hessian is not positive definite"))?;
    let covariance = mantra_engine::prior_whitening::inverse_from_cholesky(&lower)?;
    let z = mantra_engine::diagnostics::refined_standard_normal_quantile(0.5 + 0.5 * request.level);
    let interval = |estimate: f64, variance: f64| {
        let standard_error = variance.max(0.0).sqrt();
        Interval {
            estimate,
            standard_error,
            lower: estimate - z * standard_error,
            upper: estimate + z * standard_error,
        }
    };
    let labels = dictionary.coefficient_labels(&columns);
    let mut subjects: Vec<String> = population
        .subjects
        .iter()
        .map(|subject| subject.subject.0.clone())
        .collect();
    subjects.sort();
    let mut groups = Vec::new();
    let mut relevant_groups = Vec::new();
    for (g, group) in dictionary.groups.iter().enumerate() {
        let block: Vec<usize> = (0..columns.len())
            .filter(|&k| columns[k].group == g)
            .collect();
        if block.is_empty() {
            continue;
        }
        let b: Vec<f64> = block.iter().map(|&k| x[k]).collect();
        let sub: Vec<Vec<f64>> = block
            .iter()
            .map(|&i| block.iter().map(|&j| covariance[i][j]).collect())
            .collect();
        let wald = mantra_model::cholesky(&sub)
            .and_then(|l| mantra_engine::solve_cholesky(&l, &b))
            .map(|solved| b.iter().zip(&solved).map(|(u, v)| u * v).sum::<f64>())?;
        let log_chart = prepared.axes[group.axis].chart == "log";
        let ContrastFrame {
            points,
            unit,
            reference,
            reference_level,
        } = contrast_frame(
            population,
            &subjects,
            group,
            group.richest(),
            &request.contrast_quantiles,
        )?;
        let mut any_relevant = false;
        let contrasts = points
            .into_iter()
            .map(|(at, value, level, f)| {
                let shift: f64 = f.iter().zip(&b).map(|(a, c)| a * c).sum();
                let variance: f64 = (0..f.len())
                    .map(|i| (0..f.len()).map(|j| f[i] * sub[i][j] * f[j]).sum::<f64>())
                    .sum();
                let shift = interval(shift, variance);
                let exp = mantra_types::math::exp;
                let ratio =
                    log_chart.then(|| [exp(shift.estimate), exp(shift.lower), exp(shift.upper)]);
                let relevance = match (&request.clinical_relevance, &ratio) {
                    (Some(band), Some([_, low, high])) => Some(
                        if *high < band.lower || *low > band.upper {
                            any_relevant = true;
                            "relevant"
                        } else if *low >= band.lower && *high <= band.upper {
                            "not_relevant"
                        } else {
                            "inconclusive"
                        }
                        .to_string(),
                    ),
                    _ => None,
                };
                Contrast {
                    at,
                    value,
                    level,
                    shift,
                    ratio,
                    relevance,
                }
            })
            .collect();
        if any_relevant {
            relevant_groups.push(group.id.clone());
        }
        groups.push(GroupEffect {
            group: group.id.clone(),
            individual_parameter: group.individual_parameter.clone(),
            chart: prepared.axes[group.axis].chart.clone(),
            covariate: group.covariate.clone(),
            unit,
            reference,
            reference_level,
            df: block.len(),
            wald,
            p_value: mantra_model::chi_square::sf(wald.max(0.0), block.len()),
            coefficients: block
                .iter()
                .map(|&k| CoefficientEstimate {
                    label: labels[k].clone(),
                    interval: interval(x[k], covariance[k][k]),
                })
                .collect(),
            contrasts,
        });
    }
    Ok(FullModelReport {
        schema_version: POSTRE_FULL_MODEL_SCHEMA.into(),
        maturity: MATURITY.into(),
        bank_digest: prepared.digest.clone(),
        objective: prepared.objective_name().into(),
        request: request.clone(),
        fit,
        groups,
        relevant_groups: request.clinical_relevance.map(|_| relevant_groups),
        redraws: Vec::new(),
        note: NOTE.into(),
    })
}
