//! A declared selection decision read from posterior draws (issue #379,
//! `docs/bayesian-covariate-search.md`): per candidate group, whether a coefficient's central
//! interval excludes zero (the rule of Pourzanjani and Davis), and the posterior probability
//! that each contrast's effect ratio lies below, inside and above a clinical relevance band.
//!
//! A decision is a reading of a posterior, kept apart from it: the posterior under a shrinkage
//! prior selects nothing by itself, and no structure this names carries a post-selection claim.

use mantra_data::SegmentedPopulation;
use mantra_types::quantile::{quantile, QuantileType};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::bank::BankAxis;
use crate::candidates::Dictionary;
use crate::full_model::{contrast_frame, ClinicalRelevance};
use crate::MATURITY;

pub const POSTRE_DECISION_SCHEMA: &str = "mantra.postre-decision/v1alpha1";
pub const INTERVAL_RULE: &str = "central_interval_excludes_zero";

/// The decision's request: the request's `decision` section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionRequest {
    /// The central interval's level; a group is selected where one of its coefficients'
    /// intervals excludes zero. Declared, never defaulted.
    pub level: f64,
    /// The quantiles of a numeric covariate's observed values its contrasts are taken at.
    pub contrast_quantiles: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clinical_relevance: Option<ClinicalRelevance>,
    /// The probability a contrast's ratio lies outside the band at or above which it is
    /// `relevant`, and inside it at or above which it is `not_relevant`; with a band only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relevance_probability: Option<f64>,
}

impl DecisionRequest {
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
        match (self.clinical_relevance, self.relevance_probability) {
            (Some(_), None) => refuse(
                "a clinical relevance band is read at a declared `relevance_probability`".into(),
            ),
            (None, Some(_)) => {
                refuse("a `relevance_probability` is read with a clinical relevance band".into())
            }
            (Some(_), Some(p)) if !(p > 0.5 && p < 1.0) => {
                refuse(format!("a relevance probability lies in (0.5, 1), not {p}"))
            }
            _ => Ok(()),
        }
    }
}

/// A quantity over the draws.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawSummary {
    pub mean: f64,
    pub sd: f64,
    pub median: f64,
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoefficientDecision {
    pub label: String,
    #[serde(flatten)]
    pub summary: DrawSummary,
    pub probability_positive: f64,
    pub interval_excludes_zero: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContrastDecision {
    pub at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// The effect on the parameter's chart.
    pub shift: DrawSummary,
    /// `exp(shift)` on a log chart: its median and interval ends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<[f64; 3]>,
    /// The share of draws whose ratio is below, inside and above the band.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band_probabilities: Option<[f64; 3]>,
    /// `relevant`, `not_relevant` or `inconclusive` at the declared probability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relevance: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupDecision {
    pub group: String,
    pub individual_parameter: String,
    pub chart: String,
    pub covariate: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_level: Option<String>,
    pub coefficients: Vec<CoefficientDecision>,
    pub contrasts: Vec<ContrastDecision>,
    /// One of the group's coefficients' intervals excludes zero.
    pub selected: bool,
}

/// What the draws are of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionSource {
    /// The objective the draws are draws of, by its own name.
    pub objective: String,
    /// Whether the sample met its own qualification rule.
    pub qualified: bool,
    /// The digest of the draws' artifact or of the report that retained them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionReport {
    pub schema_version: String,
    pub maturity: String,
    pub source: DecisionSource,
    pub request: DecisionRequest,
    pub rule: String,
    pub draws: usize,
    pub structure: Vec<usize>,
    pub groups: Vec<GroupDecision>,
    pub selected_groups: Vec<String>,
    /// Under a clinical relevance band: the groups with a relevant contrast.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relevant_groups: Option<Vec<String>>,
    /// Whether the decision may be read: the sample's own qualification.
    pub qualified: bool,
    pub note: String,
}

const NOTE: &str = "A decision is a declared reading of the posterior, kept apart from it: the \
                    intervals are the draws' own, a group named here carries no post-selection \
                    p-value, and a group left out was shrunk, not shown absent.";

fn summary(values: &[f64], level: f64) -> DrawSummary {
    let n = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / n;
    let sd =
        (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
    let at = |p: f64| {
        quantile(values, p, QuantileType::Type7)
            .0
            .unwrap_or(f64::NAN)
    };
    DrawSummary {
        mean,
        sd,
        median: at(0.5),
        lower: at(0.5 - 0.5 * level),
        upper: at(0.5 + 0.5 * level),
    }
}

/// The decision from `draws`, each one the structure's coefficients in column order.
pub fn decide(
    dictionary: &Dictionary,
    axes: &[BankAxis],
    population: &SegmentedPopulation,
    structure: &[usize],
    draws: &[Vec<f64>],
    request: &DecisionRequest,
    source: DecisionSource,
) -> Result<DecisionReport> {
    request.validate()?;
    let columns = dictionary.columns(structure);
    if draws.is_empty() {
        return Err(MantraError::Validation(
            "a decision reads at least one draw".into(),
        ));
    }
    if let Some(draw) = draws.iter().find(|draw| draw.len() != columns.len()) {
        return Err(MantraError::Validation(format!(
            "the structure has {} coefficient(s) and a draw lists {}",
            columns.len(),
            draw.len()
        )));
    }
    let labels = dictionary.coefficient_labels(&columns);
    let mut subjects: Vec<String> = population
        .subjects
        .iter()
        .map(|subject| subject.subject.0.clone())
        .collect();
    subjects.sort();
    let count = draws.len() as f64;
    let mut groups = Vec::new();
    let mut relevant_groups = Vec::new();
    for (g, group) in dictionary.groups.iter().enumerate() {
        let block: Vec<usize> = (0..columns.len())
            .filter(|&k| columns[k].group == g)
            .collect();
        if block.is_empty() {
            continue;
        }
        let coefficients: Vec<CoefficientDecision> = block
            .iter()
            .map(|&k| {
                let values: Vec<f64> = draws.iter().map(|draw| draw[k]).collect();
                let summary = summary(&values, request.level);
                CoefficientDecision {
                    label: labels[k].clone(),
                    probability_positive: values.iter().filter(|v| **v > 0.0).count() as f64
                        / count,
                    interval_excludes_zero: summary.lower > 0.0 || summary.upper < 0.0,
                    summary,
                }
            })
            .collect();
        let log_chart = axes[group.axis].chart == "log";
        let form = &group.forms[structure[g] - 1];
        let frame = contrast_frame(
            population,
            &subjects,
            group,
            form,
            &request.contrast_quantiles,
        )?;
        let mut any_relevant = false;
        let contrasts = frame
            .points
            .into_iter()
            .map(|(at, value, level, f)| {
                let shifts: Vec<f64> = draws
                    .iter()
                    .map(|draw| block.iter().zip(&f).map(|(&k, a)| a * draw[k]).sum())
                    .collect();
                let shift = summary(&shifts, request.level);
                let exp = mantra_types::math::exp;
                let ratio =
                    log_chart.then(|| [exp(shift.median), exp(shift.lower), exp(shift.upper)]);
                let band_probabilities = match (&request.clinical_relevance, log_chart) {
                    (Some(band), true) => {
                        let (low, high) = (
                            mantra_types::math::ln(band.lower),
                            mantra_types::math::ln(band.upper),
                        );
                        let below = shifts.iter().filter(|s| **s < low).count() as f64 / count;
                        let above = shifts.iter().filter(|s| **s > high).count() as f64 / count;
                        Some([below, 1.0 - below - above, above])
                    }
                    _ => None,
                };
                let relevance = band_probabilities.zip(request.relevance_probability).map(
                    |([below, inside, above], p)| {
                        if below + above >= p {
                            any_relevant = true;
                            "relevant"
                        } else if inside >= p {
                            "not_relevant"
                        } else {
                            "inconclusive"
                        }
                        .to_string()
                    },
                );
                ContrastDecision {
                    at,
                    value,
                    level,
                    shift,
                    ratio,
                    band_probabilities,
                    relevance,
                }
            })
            .collect();
        if any_relevant {
            relevant_groups.push(group.id.clone());
        }
        groups.push(GroupDecision {
            group: group.id.clone(),
            individual_parameter: group.individual_parameter.clone(),
            chart: axes[group.axis].chart.clone(),
            covariate: group.covariate.clone(),
            unit: frame.unit,
            reference: frame.reference,
            reference_level: frame.reference_level,
            selected: coefficients.iter().any(|c| c.interval_excludes_zero),
            coefficients,
            contrasts,
        });
    }
    Ok(DecisionReport {
        schema_version: POSTRE_DECISION_SCHEMA.into(),
        maturity: MATURITY.into(),
        qualified: source.qualified,
        source,
        request: request.clone(),
        rule: INTERVAL_RULE.into(),
        draws: draws.len(),
        structure: structure.to_vec(),
        selected_groups: groups
            .iter()
            .filter(|group| group.selected)
            .map(|group| group.group.clone())
            .collect(),
        groups,
        relevant_groups: request.clinical_relevance.map(|_| relevant_groups),
        note: NOTE.into(),
    })
}
