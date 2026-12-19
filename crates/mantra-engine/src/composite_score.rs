//! The law of a composite item score (issue #422, `docs/composite-scores.md`).
//!
//! A compiled score definition ([`mantra_model::score_definition`]) reads several item endpoints.
//! Given each item's prediction, and the effects that make the items conditionally independent,
//! the score's law follows from the items' own compiled observation laws:
//!
//! * each item's law is its enumerated mass function ([`ObservationLaw::pmf_table`]) mapped onto
//!   its declared categories. Mass on a value the definition does not declare is refused by name,
//!   never scored as zero, and a continuous item law is refused;
//! * an affine score's law is the exact convolution of its scaled item laws (a dynamic programme
//!   over the values the partial sums take, never an enumeration of joint outcomes), and its mean
//!   is the sum of the scored items' means;
//! * any other score's law is the exact enumeration of joint outcomes within a declared budget, or
//!   a declared Monte Carlo estimate of the same law on a keyed stream; past the budget with no
//!   estimator declared it is refused by name. The plug-in `g(E[s_1], ..., E[s_J])` is never
//!   computed here;
//! * the derivatives of the mean and of a tail probability with respect to each item's prediction
//!   and residual parameters (cutpoints, mixture weights) are exact: each category's mass is
//!   `exp(-nll)`, differentiated by forward AD of the item's own `observed_nll`.
//!
//! Conditional independence given the arguments is the model's own (the items share the subject's
//! effects through their predictions); a caller that integrates over effects mixes these laws over
//! effect draws, never convolving population-marginal item laws.

use std::collections::BTreeMap;

use mantra_model::metric_contract::Comparison;
use mantra_model::score_definition::{CompiledItem, CompiledScore, LATTICE_TOLERANCE};
use mantra_model::{
    evaluate_likelihood_expression_forward_for_record, DualNumber, LikelihoodRecord, ResidualError,
    SecondOrderDual,
};
use mantra_types::{CensoringLimits, MantraError, Result, SemanticId};
use serde::{Deserialize, Serialize};

use crate::observation_law::ObservationLaw;
use crate::rng::KeyedRng;

/// Mass a law may put outside an item's declared categories before the item is refused: the
/// enumeration's own truncation, never a modelled probability.
pub const UNDECLARED_MASS_TOLERANCE: f64 = 1e-12;

/// One item's law on its declared categories, and the derivative of each category's mass with
/// respect to the item's coordinates `[prediction, residual parameters...]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ItemLaw {
    /// `probs[k]`: the mass of the item's `k`-th declared category (values ascending).
    pub probs: Vec<f64>,
    /// `jacobian[k][a]`: `d probs[k] / d coordinate[a]`.
    pub jacobian: Vec<Vec<f64>>,
    /// The coordinates the Jacobian's columns are: `prediction`, then the residual parameters.
    pub coordinates: Vec<String>,
}

impl ItemLaw {
    /// The category a uniform draw `u` selects by inversion of the cumulative masses: one
    /// uniform per item draw, so a stream's position does not depend on the law.
    pub fn draw(&self, u: f64) -> usize {
        let mut cumulative = 0.0;
        for (k, p) in self.probs.iter().enumerate() {
            cumulative += p;
            if u <= cumulative {
                return k;
            }
        }
        self.probs.len() - 1
    }

    /// The expected score of the item.
    pub fn mean(&self, item: &CompiledItem) -> f64 {
        self.probs
            .iter()
            .zip(&item.categories)
            .map(|(p, c)| p * c.score)
            .sum()
    }

    /// An item law with no derivatives, from category masses (a test or oracle input).
    pub fn from_probs(probs: Vec<f64>) -> Self {
        let n = probs.len();
        Self {
            probs,
            jacobian: vec![Vec::new(); n],
            coordinates: Vec::new(),
        }
    }
}

/// The item's law at `prediction` under its resolved residual law.
pub fn item_law(item: &CompiledItem, residual: &ResidualError, prediction: f64) -> Result<ItemLaw> {
    let refuse = |why: String| {
        Err(MantraError::Unsupported(format!(
            "composite score item `{}` (endpoint `{}`): {why}",
            item.id, item.endpoint
        )))
    };
    let ResidualError::Custom(custom) = residual else {
        return refuse(
            "its law is continuous, and a score item is a finite discrete law whose categories \
             the definition declares"
                .into(),
        );
    };
    let table = match ObservationLaw::new(residual, prediction, None).pmf_table() {
        Ok(table) => table,
        Err(why) => return refuse(format!("its law has no enumerated mass function ({why})")),
    };
    let mut probs = vec![0.0; item.categories.len()];
    let mut undeclared = Vec::new();
    for (offset, &p) in table.probs.iter().enumerate() {
        if p == 0.0 {
            continue;
        }
        let value = (table.lo + offset as i64) as f64;
        match item.category_of(value) {
            Some(k) => probs[k] += p,
            None => undeclared.push((value, p)),
        }
    }
    let lost: f64 = undeclared.iter().map(|u| u.1).sum();
    if lost > UNDECLARED_MASS_TOLERANCE {
        let shown: Vec<String> = undeclared
            .iter()
            .filter(|u| u.1 > UNDECLARED_MASS_TOLERANCE)
            .take(4)
            .map(|(v, p)| format!("{v} (mass {p:.3e})"))
            .collect();
        return refuse(format!(
            "its law puts mass on {}, which the definition does not declare as categories ({}); \
             declare every category the law can take",
            shown.join(", "),
            item.category_list()
        ));
    }
    // Exact derivatives: probs[k] = exp(-nll(y_k)), so d probs / d x = -probs * d nll / d x.
    let r = custom.parameter_ids.len();
    let dimension = 1 + r;
    let variable = |value: f64, index: usize| {
        let mut dual = SecondOrderDual::constant(value, dimension);
        dual.gradient[index] = 1.0;
        dual
    };
    let parameters: BTreeMap<SemanticId, SecondOrderDual> = custom
        .parameter_ids
        .iter()
        .zip(&custom.parameter_values)
        .enumerate()
        .map(|(k, (id, &v))| (id.clone(), variable(v, 1 + k)))
        .collect();
    let at = variable(prediction, 0);
    let mut jacobian = Vec::with_capacity(probs.len());
    for (k, category) in item.categories.iter().enumerate() {
        if probs[k] == 0.0 {
            jacobian.push(vec![0.0; dimension]);
            continue;
        }
        let record = LikelihoodRecord::new(Some(category.value), CensoringLimits::NONE);
        let nll = evaluate_likelihood_expression_forward_for_record(
            &custom.observed_nll,
            &BTreeMap::new(),
            &parameters,
            &at,
            &record,
        )?;
        jacobian.push(nll.gradient.iter().map(|g| -probs[k] * g).collect());
    }
    let mut coordinates = vec!["prediction".to_string()];
    coordinates.extend(custom.parameter_ids.iter().map(|id| id.0.clone()));
    Ok(ItemLaw {
        probs,
        jacobian,
        coordinates,
    })
}

/// A score's law: its values ascending and their masses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreLaw {
    pub values: Vec<f64>,
    pub probs: Vec<f64>,
}

impl ScoreLaw {
    pub fn point(value: f64) -> Self {
        Self {
            values: vec![value],
            probs: vec![1.0],
        }
    }

    pub fn mean(&self) -> f64 {
        self.values
            .iter()
            .zip(&self.probs)
            .map(|(v, p)| v * p)
            .sum()
    }

    pub fn total(&self) -> f64 {
        self.probs.iter().sum()
    }

    /// `P[T <comparison> threshold]`, a lattice point at the threshold counted by the comparison's
    /// own inclusivity (a tie is never split).
    pub fn tail(&self, comparison: Comparison, threshold: f64) -> f64 {
        self.values
            .iter()
            .zip(&self.probs)
            .filter(|(v, _)| holds(comparison, **v, threshold))
            .map(|(_, p)| p)
            .sum()
    }

    /// The smallest value whose cumulative mass reaches `p` (the lattice quantile; never
    /// interpolated between lattice points).
    pub fn quantile(&self, p: f64) -> f64 {
        let mut cumulative = 0.0;
        for (v, q) in self.values.iter().zip(&self.probs) {
            cumulative += q;
            if cumulative >= p - 1e-12 {
                return *v;
            }
        }
        *self.values.last().unwrap_or(&f64::NAN)
    }

    /// The law of `self - other` for two laws independent given their arguments.
    pub fn minus(&self, other: &ScoreLaw) -> ScoreLaw {
        let mut atoms = Vec::with_capacity(self.values.len() * other.values.len());
        for (a, p) in self.values.iter().zip(&self.probs) {
            for (b, q) in other.values.iter().zip(&other.probs) {
                atoms.push((a - b, p * q));
            }
        }
        merge(atoms)
    }

    /// The equal-weight mixture of laws, as under an integral over effect draws.
    pub fn mixture(laws: &[ScoreLaw]) -> ScoreLaw {
        let weight = 1.0 / laws.len() as f64;
        merge(
            laws.iter()
                .flat_map(|law| {
                    law.values
                        .iter()
                        .zip(&law.probs)
                        .map(move |(v, p)| (*v, p * weight))
                })
                .collect(),
        )
    }
}

/// Whether `value <comparison> threshold`, a value within lattice rounding of the threshold
/// counted as equal to it: a sum of fractional scores is compared on the lattice, never on its
/// last bit.
pub fn holds(comparison: Comparison, value: f64, threshold: f64) -> bool {
    let tie =
        (value - threshold).abs() <= LATTICE_TOLERANCE * value.abs().max(threshold.abs()).max(1.0);
    match comparison {
        Comparison::GreaterThan => value > threshold && !tie,
        Comparison::GreaterThanOrEqual => value > threshold || tie,
        Comparison::LessThan => value < threshold && !tie,
        Comparison::LessThanOrEqual => value < threshold || tie,
    }
}

/// Sorts atoms and merges those at one lattice point.
fn merge(mut atoms: Vec<(f64, f64)>) -> ScoreLaw {
    atoms.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut values: Vec<f64> = Vec::with_capacity(atoms.len());
    let mut probs: Vec<f64> = Vec::with_capacity(atoms.len());
    for (v, p) in atoms {
        match values.last() {
            Some(last)
                if (v - last).abs() <= LATTICE_TOLERANCE * v.abs().max(last.abs()).max(1.0) =>
            {
                *probs.last_mut().expect("paired with values") += p;
            }
            _ => {
                values.push(v);
                probs.push(p);
            }
        }
    }
    ScoreLaw { values, probs }
}

/// How a score's law is formed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScoreMethod {
    /// Exact: convolution of an affine score's item laws.
    AffineConvolution,
    /// Exact: every joint item outcome, `outcomes` of them.
    JointEnumeration { outcomes: u64 },
    /// A declared Monte Carlo estimate of the same joint law from `draws` keyed joint draws.
    MonteCarlo { draws: usize },
}

impl ScoreMethod {
    pub fn is_exact(&self) -> bool {
        !matches!(self, Self::MonteCarlo { .. })
    }
}

/// What a caller allows a nonlinear score's law to cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoreBudget {
    /// The most joint outcomes enumerated exactly.
    pub enumeration_limit: u64,
    /// Joint draws of a declared Monte Carlo estimate past the limit; `None` refuses.
    pub monte_carlo_draws: Option<usize>,
}

impl Default for ScoreBudget {
    fn default() -> Self {
        Self {
            enumeration_limit: mantra_model::score_definition::SUPPORT_ENUMERATION_LIMIT,
            monte_carlo_draws: None,
        }
    }
}

/// The score's law from its items' laws (`items[j]` item `j`'s), conditionally independent given
/// the arguments the laws were built at. `rng` is read only by a declared Monte Carlo estimate.
pub fn score_law(
    score: &CompiledScore,
    items: &[ItemLaw],
    budget: ScoreBudget,
    rng: Option<&mut KeyedRng>,
) -> Result<(ScoreLaw, ScoreMethod)> {
    if items.len() != score.items.len() {
        return Err(MantraError::Validation(format!(
            "score `{}` reads {} items, {} laws were given",
            score.definition.id.0,
            score.items.len(),
            items.len()
        )));
    }
    if let Some(affine) = &score.affine {
        return Ok((
            affine_law(score, items, &affine.coefficients, affine.offset, None),
            ScoreMethod::AffineConvolution,
        ));
    }
    let outcomes = score.joint_outcomes();
    if outcomes <= budget.enumeration_limit {
        let mut atoms = Vec::with_capacity(outcomes as usize);
        score.for_each_joint(|scores, index| {
            let p: f64 = index
                .iter()
                .enumerate()
                .map(|(j, &k)| items[j].probs[k])
                .product();
            if p > 0.0 {
                atoms.push((score.value_of_scores(scores), p));
            }
        });
        return Ok((merge(atoms), ScoreMethod::JointEnumeration { outcomes }));
    }
    let (Some(draws), Some(rng)) = (budget.monte_carlo_draws, rng) else {
        // A count past `u64` is stated by its order of magnitude, never as the saturated bound.
        let count = if outcomes == u64::MAX {
            let log10: f64 = score
                .items
                .iter()
                .map(|i| mantra_types::math::log10(i.categories.len() as f64))
                .sum();
            format!("about 10^{log10:.1}")
        } else {
            outcomes.to_string()
        };
        return Err(MantraError::Unsupported(format!(
            "score `{}` is not affine and has {count} joint item outcomes, past the enumeration \
             limit of {}; declare a Monte Carlo estimate of its law (a composite target's \
             `monte_carlo`, its draws and seed) or raise `enumeration_limit`",
            score.definition.id.0, budget.enumeration_limit
        )));
    };
    let mut scores = vec![0.0; items.len()];
    let mut atoms = Vec::with_capacity(draws);
    for _ in 0..draws {
        for (j, (item, law)) in score.items.iter().zip(items).enumerate() {
            scores[j] = item.categories[law.draw(rng.sample_uniform())].score;
        }
        atoms.push((score.value_of_scores(&scores), 1.0 / draws as f64));
    }
    Ok((merge(atoms), ScoreMethod::MonteCarlo { draws }))
}

/// The law of `offset + sum_j c_j s_j`, with item `replace.0`'s masses replaced by `replace.1` (a
/// column of its Jacobian) when given: the derivative of the law with respect to that column's
/// coordinate, since the law is linear in each item's masses.
fn affine_law(
    score: &CompiledScore,
    items: &[ItemLaw],
    coefficients: &[f64],
    offset: f64,
    replace: Option<(usize, &[f64])>,
) -> ScoreLaw {
    let mut law = ScoreLaw::point(offset);
    for (j, (item, item_law)) in score.items.iter().zip(items).enumerate() {
        let masses: &[f64] = match replace {
            Some((skip, column)) if skip == j => column,
            _ => &item_law.probs,
        };
        let c = coefficients[j];
        let mut atoms = Vec::with_capacity(law.values.len() * masses.len());
        for (v, p) in law.values.iter().zip(&law.probs) {
            for (category, q) in item.categories.iter().zip(masses) {
                if *q != 0.0 {
                    atoms.push((v + c * category.score, p * q));
                }
            }
        }
        law = merge(atoms);
    }
    law
}

/// The derivative of an exact law with respect to coordinate `a` of item `j`, as signed masses on
/// the law's values (a convolution or an enumeration, never a Monte Carlo estimate).
pub fn law_derivative(
    score: &CompiledScore,
    items: &[ItemLaw],
    j: usize,
    a: usize,
) -> Result<ScoreLaw> {
    let column: Vec<f64> = items[j].jacobian.iter().map(|row| row[a]).collect();
    if let Some(affine) = &score.affine {
        return Ok(affine_law(
            score,
            items,
            &affine.coefficients,
            affine.offset,
            Some((j, &column)),
        ));
    }
    let outcomes = score.joint_outcomes();
    if outcomes > mantra_model::score_definition::SUPPORT_ENUMERATION_LIMIT {
        return Err(MantraError::Unsupported(format!(
            "score `{}`: the derivative of its law is exact only by enumeration, and its \
             {outcomes} joint outcomes are past the limit; a Monte Carlo law has no derivative here",
            score.definition.id.0
        )));
    }
    let mut atoms = Vec::new();
    score.for_each_joint(|scores, index| {
        let others: f64 = index
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != j)
            .map(|(i, &k)| items[i].probs[k])
            .product();
        let d = others * column[index[j]];
        if d != 0.0 {
            atoms.push((score.value_of_scores(scores), d));
        }
    });
    Ok(merge(atoms))
}

/// `d E[T] / d coordinate` for every item's coordinates, `[j][a]`.
pub fn mean_gradient(score: &CompiledScore, items: &[ItemLaw]) -> Result<Vec<Vec<f64>>> {
    if let Some(affine) = &score.affine {
        // Linear in each item's mean: d E[T] = c_j sum_k s_k d p_jk.
        return Ok(score
            .items
            .iter()
            .zip(items)
            .zip(&affine.coefficients)
            .map(|((item, law), c)| {
                (0..law.coordinates.len())
                    .map(|a| {
                        c * item
                            .categories
                            .iter()
                            .zip(&law.jacobian)
                            .map(|(cat, row)| cat.score * row[a])
                            .sum::<f64>()
                    })
                    .collect()
            })
            .collect());
    }
    (0..items.len())
        .map(|j| {
            (0..items[j].coordinates.len())
                .map(|a| law_derivative(score, items, j, a).map(|d| d.mean()))
                .collect()
        })
        .collect()
}

/// `d P[T <comparison> threshold] / d coordinate` for every item's coordinates, `[j][a]`.
pub fn tail_gradient(
    score: &CompiledScore,
    items: &[ItemLaw],
    comparison: Comparison,
    threshold: f64,
) -> Result<Vec<Vec<f64>>> {
    (0..items.len())
        .map(|j| {
            (0..items[j].coordinates.len())
                .map(|a| law_derivative(score, items, j, a).map(|d| d.tail(comparison, threshold)))
                .collect()
        })
        .collect()
}

// ---- scoring a simulation --------------------------------------------------------------------

pub const COMPOSITE_SCORE_REPORT_SCHEMA: &str = "mantra.composite-score-report/v1alpha1";

/// One assessment of one subject in one replicate (or of the observed data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScoredAssessment {
    /// The replicate; absent for observed data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replicate: Option<usize>,
    pub subject: String,
    pub time: f64,
    pub status: mantra_model::score_definition::AssessmentStatus,
    /// The score; absent where it is not evaluable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Every item in declared order, answered or not, with its record's row and state.
    pub items: Vec<mantra_model::score_definition::AssessedItem>,
    /// `E[T | the replicate's drawn effects]` from every item's prediction and law at the
    /// assessment: the expectation of the score, never the score of the items' expectations.
    /// Absent where an item has no prediction there, or `expected_unavailable` says why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<f64>,
}

impl ScoredAssessment {
    fn new(
        replicate: Option<usize>,
        subject: String,
        assessment: mantra_model::score_definition::Assessment,
        expected: Option<f64>,
    ) -> Self {
        Self {
            replicate,
            subject,
            time: assessment.time,
            status: assessment.status,
            value: assessment.value,
            items: assessment.items,
            expected,
        }
    }
}

/// A subject-replicate whose simulation failed: its assessments were never drawn, and it stays
/// in every denominator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnscoredSubject {
    pub replicate: usize,
    pub subject: String,
    pub reason: String,
}

/// Counts of assessments by status.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct AssessmentCounts {
    pub complete: usize,
    pub prorated: usize,
    pub non_evaluable: usize,
}

/// `mantra.composite-score-report/v1alpha1`: every assessment of a simulation's (or observed
/// data's) item records, scored by one definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra composite score report")]
pub struct CompositeScoreReport {
    pub schema_version: String,
    pub score_id: SemanticId,
    /// The canonical digest of the score definition.
    pub score_digest: String,
    pub unit: String,
    pub model_id: SemanticId,
    pub model_hash: String,
    /// `simulation` (realised scores of the drawn items, no new draws) or `observed`.
    pub source: String,
    /// The replicates of the simulation scored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replicates: Option<usize>,
    pub counts: AssessmentCounts,
    /// Why no expected score is reported, where none is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_unavailable: Option<String>,
    pub assessments: Vec<ScoredAssessment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<UnscoredSubject>,
}

/// A record's state as an item's value: an observed value, or why the item has none. An aggregate
/// record is refused: an item is one subject's category.
pub fn item_value(
    state: crate::PredictionRecordState,
    value: Option<f64>,
    row: usize,
) -> Result<mantra_model::score_definition::ItemValue> {
    use crate::PredictionRecordState as S;
    use mantra_model::score_definition::{ItemState, ItemValue};
    Ok(match (state, value) {
        (S::Observed, Some(v)) => ItemValue::Value(v),
        (S::Observed, None) => ItemValue::Missing(ItemState::Failed),
        (S::Censored, _) => ItemValue::Missing(ItemState::Censored),
        (S::Missing, _) => ItemValue::Missing(ItemState::Missing),
        (S::Excluded, _) => ItemValue::Missing(ItemState::Excluded),
        (S::Aggregate, _) => {
            return Err(MantraError::Unsupported(format!(
                "source row {row} is an aggregate record: a score item is one subject's category"
            )))
        }
    })
}

fn counts_of(rows: &[ScoredAssessment]) -> AssessmentCounts {
    use mantra_model::score_definition::AssessmentStatus as A;
    let mut counts = AssessmentCounts::default();
    for row in rows {
        match row.status {
            A::Complete => counts.complete += 1,
            A::Prorated => counts.prorated += 1,
            A::NonEvaluable => counts.non_evaluable += 1,
        }
    }
    counts
}

/// Scores every assessment of a simulation's item records by `score`, reading the values each
/// replicate drew (no new draw). On a single-level plan each assessment also carries
/// `E[T | drawn effects]` from its items' predictions, laws resolved at the replicate's effects,
/// unless the caller says why the plan's parameters are not the replicates' (`expected_refusal`:
/// a simulation with parameter uncertainty or a posterior predictive one).
pub fn score_simulation(
    plan: &mantra_model::ExecutableModelPlan,
    score: &CompiledScore,
    report: &crate::simulate::SimulationReport,
    budget: ScoreBudget,
    expected_refusal: Option<&str>,
) -> Result<CompositeScoreReport> {
    use mantra_model::score_definition::ItemRecord;
    let first = plan.endpoints[0].id.0.clone();
    let unavailable = match expected_refusal {
        Some(reason) => Some(reason.to_string()),
        None if plan.occasion_block.is_some()
            || plan.period_block.is_some()
            || !plan.group_chain.is_empty() =>
        {
            Some(
                "the plan has occasion, period or group effects: a record's law depends on more \
                 than the subject's effects the simulation reports"
                    .into(),
            )
        }
        None => None,
    };
    let single_level = unavailable.is_none();
    let mut by_subject: BTreeMap<(usize, String), Vec<&crate::simulate::SimulatedRecord>> =
        BTreeMap::new();
    for record in report.records.iter().filter(|r| !r.grid) {
        let endpoint = record
            .endpoint
            .as_ref()
            .map_or(first.as_str(), |e| e.0.as_str());
        if score.reads(endpoint) {
            by_subject
                .entry((record.replicate, record.subject.0.clone()))
                .or_default()
                .push(record);
        }
    }
    let mut assessments = Vec::new();
    for ((replicate, subject), records) in &by_subject {
        let items: Vec<ItemRecord> = records
            .iter()
            .map(|r| {
                Ok(ItemRecord {
                    endpoint: r
                        .endpoint
                        .as_ref()
                        .map_or_else(|| first.clone(), |e| e.0.clone()),
                    time: r.time,
                    source_row: r.source_row,
                    value: item_value(r.record_state, r.simulated_observation, r.source_row)?,
                })
            })
            .collect::<Result<_>>()?;
        let scored = score.assess(&items).map_err(|e| {
            MantraError::Validation(format!("subject {subject} in replicate {replicate}: {e}"))
        })?;
        for assessment in scored {
            let expected = if single_level {
                expected_at(plan, score, records, assessment.time, budget)?
            } else {
                None
            };
            assessments.push(ScoredAssessment::new(
                Some(*replicate),
                subject.clone(),
                assessment,
                expected,
            ));
        }
    }
    Ok(CompositeScoreReport {
        schema_version: COMPOSITE_SCORE_REPORT_SCHEMA.into(),
        score_id: score.definition.id.clone(),
        score_digest: score.digest.clone(),
        unit: score.definition.unit.clone(),
        model_id: report.model_id.clone(),
        model_hash: report.model_hash.clone(),
        source: "simulation".into(),
        replicates: Some(report.provenance.replicates),
        counts: counts_of(&assessments),
        expected_unavailable: unavailable,
        assessments,
        failures: report
            .failures
            .iter()
            .map(|f| UnscoredSubject {
                replicate: f.replicate,
                subject: f.subject.0.clone(),
                reason: f.message.clone(),
            })
            .collect(),
    })
}

/// Scores every observed assessment of `population` by `score`, from the recorded categories and
/// each record's state. An observed assessment carries no expected score: that needs a declared
/// conditioning, which a derived-metric request with a composite target states.
pub fn score_events(
    plan: &mantra_model::ExecutableModelPlan,
    score: &CompiledScore,
    population: &mantra_data::SegmentedPopulation,
    model_id: &str,
    model_hash: &str,
) -> Result<CompositeScoreReport> {
    use mantra_model::score_definition::ItemRecord;
    let mut assessments = Vec::new();
    for subject in &population.subjects {
        let mut items = Vec::new();
        for record in &subject.events {
            let Some(r) = crate::observation_class_record(plan, record)? else {
                continue;
            };
            let endpoint = &plan.endpoints[r.endpoint].id.0;
            if score.reads(endpoint) {
                items.push(ItemRecord {
                    endpoint: endpoint.clone(),
                    time: record.time,
                    source_row: record.source_row,
                    value: item_value(r.record_state, r.observation, record.source_row)?,
                });
            }
        }
        if items.is_empty() {
            continue;
        }
        let scored = score
            .assess(&items)
            .map_err(|e| MantraError::Validation(format!("subject {}: {e}", subject.subject.0)))?;
        assessments.extend(scored.into_iter().map(|assessment| {
            ScoredAssessment::new(None, subject.subject.0.clone(), assessment, None)
        }));
    }
    Ok(CompositeScoreReport {
        schema_version: COMPOSITE_SCORE_REPORT_SCHEMA.into(),
        score_id: score.definition.id.clone(),
        score_digest: score.digest.clone(),
        unit: score.definition.unit.clone(),
        model_id: SemanticId(model_id.into()),
        model_hash: model_hash.into(),
        source: "events".into(),
        replicates: None,
        counts: counts_of(&assessments),
        expected_unavailable: Some(
            "observed assessments: an expected score needs a declared conditioning (a \
             derived-metric request with a composite target)"
                .into(),
        ),
        assessments,
        failures: Vec::new(),
    })
}

/// `E[T | effects]` at one assessment of one subject-replicate: every item needs a record there
/// (its prediction); the effects are the records' own.
fn expected_at(
    plan: &mantra_model::ExecutableModelPlan,
    score: &CompiledScore,
    records: &[&crate::simulate::SimulatedRecord],
    time: f64,
    budget: ScoreBudget,
) -> Result<Option<f64>> {
    let mut laws = Vec::with_capacity(score.items.len());
    for item in &score.items {
        let Some(record) = records.iter().find(|r| {
            r.time == time
                && r.endpoint
                    .as_ref()
                    .map_or(item.endpoint_index == 0, |e| e.0 == item.endpoint)
        }) else {
            return Ok(None);
        };
        let residual = plan.resolved_endpoint_residual(item.endpoint_index, &record.eta, &[])?;
        laws.push(item_law(item, &residual, record.prediction)?);
    }
    let (law, method) = score_law(score, &laws, budget, None)?;
    Ok(method.is_exact().then(|| law.mean()))
}
