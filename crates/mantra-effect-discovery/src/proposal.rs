//! The proposal artifact (`mantra.effect-proposal/v1alpha1`) and the run that writes it: the
//! declared selection on the full rows, the same selection on bootstrap resamples of the units,
//! and every retained support with its unpenalized fit, expression and diagnostics.
//!
//! A proposal is evidence about a function. It is not a model: `lower` makes one, by recorded
//! authoring operations.

use crate::library::{CompiledLibrary, Design, TypedReference};
use crate::request::{ComplexityRule, ProposalRequest};
use crate::samples::{
    canonical_digest, ConstantTreatment, EffectSamples, InputDeclaration, InputKind,
    InputProvenance, InputValue, RowContext, Target, TargetChart, Teacher,
};
use crate::select::{bootstrap_rows, select, DesignPoints, Rules, Selection};
use crate::solve::{fit_support, scales, settings, Regression};
use crate::{MATURITY, METHOD_NAME, SURROGATE_NAME};
use mantra_authoring::expression_text::{self, Declarations};
use mantra_engine::rng::KeyedRng;
use mantra_exec::Axis;
use mantra_model::Expression;
use mantra_types::{Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const PROPOSAL_SCHEMA: &str = "mantra.effect-proposal/v1alpha1";

/// What the same-data selection allows a reader to conclude.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProposalLabel {
    /// Every unit chose the expression; a refit on them is not a confirmatory claim.
    Exploratory,
    /// Only the discovery units were read; the confirmation units are listed.
    DiscoverySplit,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RowAccounting {
    pub total: usize,
    pub fitted: usize,
    /// Rows evaluated and not fitted (design points under `rows: observed`).
    pub evaluated: usize,
    /// Rows that take no part, by reason.
    pub excluded: BTreeMap<String, usize>,
    pub units: usize,
    /// Units the samples carry no row for, their evaluation having failed.
    pub failed_units: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirmation_units: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TermReport {
    pub label: String,
    /// The term's equivalence class: the index of the class's first term.
    pub class: usize,
    /// The column's scale over the fitted rows.
    pub scale: f64,
    /// The earlier term whose column this one repeats over the fitted rows. Such a term is not
    /// searched: the two cannot be told apart by these samples.
    pub duplicate_of: Option<String>,
    /// The sampled contexts whose inputs lie outside the term's domain. The regression leaves
    /// them out; a slot holding the term would have no value there, so a proposal with such a
    /// term is not lowered.
    pub undefined_rows: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PathReport {
    /// The threshold or penalty; none for the constant-only support.
    pub setting: Option<f64>,
    pub terms: Option<Vec<String>>,
    pub failure: Option<String>,
    pub criterion: Option<f64>,
    /// `teacher_discrepancy_at_design`: the mean squared residual at the design points scored,
    /// apart from the subjects' rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design_criterion: Option<f64>,
    pub standard_error: Option<f64>,
    pub admissible: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailedResample {
    pub resample: usize,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportFrequency {
    pub terms: Vec<String>,
    pub classes: Vec<usize>,
    /// Over the planned resamples.
    pub frequency: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClassFrequency {
    pub class: usize,
    pub members: Vec<String>,
    pub frequency: f64,
}

/// The selection repeated on bootstrap resamples of the units. Every frequency is over the
/// planned resamples: a failed one selected nothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Stability {
    pub planned: usize,
    pub completed: usize,
    pub failed: Vec<FailedResample>,
    /// One per library term.
    pub term_frequency: Vec<f64>,
    pub class_frequency: Vec<ClassFrequency>,
    /// Each distinct support, most frequent first.
    pub supports: Vec<SupportFrequency>,
    /// How often a resample chose the full-sample selection's class support.
    pub selected_class_support_frequency: f64,
    /// The median Jaccard index between a completed resample's class support and the full-sample
    /// selection's; none without a completed resample.
    pub class_support_jaccard_median: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SolverReport {
    pub solver: String,
    pub settings: Vec<f64>,
    pub path: Vec<PathReport>,
    pub chosen: usize,
    pub selected: Vec<String>,
    /// Whether the selected support meets the complexity rule; false where
    /// `teacher_discrepancy` found no support within the teacher's uncertainty and took the
    /// closest.
    pub rule_met: bool,
    pub stability: Stability,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProposalSource {
    pub solver: String,
    /// Whether this is the solver's full-sample selection.
    pub selected: bool,
    pub frequency: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Coefficient {
    /// The parameter a lowering adds.
    pub parameter: String,
    pub term: String,
    /// The unpenalized least-squares estimate: a start for the refit, never a population estimate.
    pub value: f64,
    /// The surrogate's standard error, which ignores the teacher's uncertainty.
    pub surrogate_standard_error: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ErrorSummary {
    pub rows: usize,
    /// Root mean square of proposal minus teacher on the chart.
    pub rmse: f64,
    /// `rmse` over the teacher's standard deviation on the same rows; none where the teacher is
    /// constant there.
    pub relative: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Approximation {
    pub fitted: ErrorSummary,
    /// Evaluation rows inside every numeric input's fitted range.
    pub evaluated_inside: Option<ErrorSummary>,
    /// Evaluation rows with a numeric input outside its fitted range: extrapolation.
    pub evaluated_outside: Option<ErrorSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    pub index: usize,
    pub terms: Vec<String>,
    pub classes: Vec<usize>,
    pub sources: Vec<ProposalSource>,
    pub constant: f64,
    pub constant_surrogate_standard_error: Option<f64>,
    /// The parameter the constant is lowered as; none where the slot absorbs it.
    pub constant_parameter: Option<String>,
    pub coefficients: Vec<Coefficient>,
    /// The slot's expression, coefficients as parameters; none where it cannot be lowered.
    pub expression: Option<Expression>,
    pub expression_text: Option<String>,
    pub lowering_refusal: Option<String>,
    pub approximation: Approximation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputRange {
    pub input: String,
    pub minimum: f64,
    pub maximum: f64,
}

/// What `teacher_discrepancy_at_design` read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DesignScore {
    /// Design points inside every numeric input's fitted range, each scored once.
    pub points: usize,
    /// Design points outside it, which no support is scored at.
    pub outside_range: usize,
    /// The scored points' mean teacher variance, which `design_factor` multiplies.
    pub mean_teacher_variance: f64,
}

/// A retained support with no unpenalized fit on the full rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnfittedSupport {
    pub terms: Vec<String>,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EffectProposal {
    pub schema_version: String,
    pub maturity: String,
    pub method: String,
    pub surrogate: String,
    pub label: ProposalLabel,
    pub samples_digest: String,
    pub teacher: Teacher,
    pub target: Target,
    pub inputs: Vec<InputDeclaration>,
    pub resampling_unit: String,
    pub request: ProposalRequest,
    pub rows: RowAccounting,
    /// Each numeric input's range over the fitted rows.
    pub input_ranges: Vec<InputRange>,
    pub library: Vec<TermReport>,
    /// The design points the complexity rule scored; none where the rule reads none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design_score: Option<DesignScore>,
    pub solvers: Vec<SolverReport>,
    pub proposals: Vec<Proposal>,
    pub unfitted_supports: Vec<UnfittedSupport>,
}

/// One proposal as a lowering reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewedProposal {
    pub terms: Vec<String>,
    pub constant: f64,
    pub constant_parameter: Option<String>,
    /// In the order of `terms`.
    pub coefficients: Vec<Coefficient>,
    pub lowering_refusal: Option<String>,
}

/// What a lowering and a refit read of a document of proposals, whatever search wrote it: the
/// target slot, the declared inputs and library, and each proposal's terms and starts. A search
/// that selected on another objective (a PostRe draw bank's, issue #377) converts its report
/// into this and is lowered and refitted by the same code.
#[derive(Debug, Clone, PartialEq)]
pub struct ProposalView {
    pub label: ProposalLabel,
    pub confirmation_units: Option<Vec<String>>,
    pub target: Target,
    pub inputs: Vec<InputDeclaration>,
    pub library: crate::request::Library,
    pub coefficient_prefix: String,
    /// Per library term label, the contexts at which the term has no value.
    pub undefined: BTreeMap<String, usize>,
    pub proposals: Vec<ViewedProposal>,
    /// Whether the base fit the document was made from is a fitted teacher, which a refit may
    /// list as a comparator.
    pub teacher: bool,
    /// The canonical digest of the document the view was made from.
    pub digest: String,
}

impl From<&EffectProposal> for ProposalView {
    fn from(document: &EffectProposal) -> Self {
        Self {
            label: document.label,
            confirmation_units: document.rows.confirmation_units.clone(),
            target: document.target.clone(),
            inputs: document.inputs.clone(),
            library: document.request.library.clone(),
            coefficient_prefix: document.request.coefficient_prefix.clone(),
            undefined: document
                .library
                .iter()
                .map(|t| (t.label.clone(), t.undefined_rows))
                .collect(),
            proposals: document
                .proposals
                .iter()
                .map(|p| ViewedProposal {
                    terms: p.terms.clone(),
                    constant: p.constant,
                    constant_parameter: p.constant_parameter.clone(),
                    coefficients: p.coefficients.clone(),
                    lowering_refusal: p.lowering_refusal.clone(),
                })
                .collect(),
            teacher: true,
            digest: canonical_digest(document),
        }
    }
}

fn class_support(support: &[usize], classes: &[usize]) -> BTreeSet<usize> {
    support.iter().map(|&k| classes[k]).collect()
}

fn jaccard(a: &BTreeSet<usize>, b: &BTreeSet<usize>) -> f64 {
    let union = a.union(b).count();
    if union == 0 {
        1.0
    } else {
        a.intersection(b).count() as f64 / union as f64
    }
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    Some(if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    })
}

/// The discovery units of a declared split: the units sorted, shuffled by a keyed draw, the
/// first `ceil(fraction n)` taken.
fn discovery_units(samples: &EffectSamples, fraction: f64, seed: u64) -> BTreeSet<String> {
    // A design point is no unit: it is evaluated, never split.
    let units: Vec<String> = samples
        .rows
        .iter()
        .filter(|r| !matches!(r.context, RowContext::DesignPoint { .. }))
        .map(|r| r.unit.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    split_units(units, fraction, seed)
}

/// The discovery units of a declared split: a keyed permutation of `units` (sorted, distinct),
/// its first `ceil(fraction n)`.
pub fn split_units(mut units: Vec<String>, fraction: f64, seed: u64) -> BTreeSet<String> {
    let mut rng = KeyedRng::new(seed, None, 0, "", "effect_discovery.split");
    for i in (1..units.len()).rev() {
        let j = (rng.sample_uniform() * (i + 1) as f64).floor() as usize;
        units.swap(i, j.min(i));
    }
    let take = ((fraction * units.len() as f64).ceil() as usize).clamp(1, units.len());
    units.into_iter().take(take).collect()
}

/// The selection frequencies of a search repeated on resamples: `outcomes[b]` is resample
/// `b + 1`'s support (term indices) or why it has none. Every frequency is over the planned
/// resamples. Beside the summary, each distinct support with its frequency, most frequent first.
pub fn summarize_resamples(
    outcomes: &[std::result::Result<Vec<usize>, String>],
    selected: &[usize],
    classes: &[usize],
    labels: &[String],
) -> (Stability, Vec<(Vec<usize>, f64)>) {
    let planned = outcomes.len();
    let selected_classes = class_support(selected, classes);
    let mut term_count = vec![0usize; labels.len()];
    let mut class_count: BTreeMap<usize, usize> = BTreeMap::new();
    let mut support_count: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    let mut failed = Vec::new();
    let mut same_class_support = 0usize;
    let mut jaccards = Vec::new();
    for (b, outcome) in outcomes.iter().enumerate() {
        match outcome {
            Ok(support) => {
                for &k in support {
                    term_count[k] += 1;
                }
                let found = class_support(support, classes);
                for &c in &found {
                    *class_count.entry(c).or_insert(0) += 1;
                }
                *support_count.entry(support.clone()).or_insert(0) += 1;
                same_class_support += usize::from(found == selected_classes);
                jaccards.push(jaccard(&found, &selected_classes));
            }
            Err(reason) => failed.push(FailedResample {
                resample: b + 1,
                reason: reason.clone(),
            }),
        }
    }
    let share = |count: usize| {
        if planned == 0 {
            0.0
        } else {
            count as f64 / planned as f64
        }
    };
    let mut supports: Vec<(Vec<usize>, usize)> = support_count.into_iter().collect();
    supports.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then(a.0.len().cmp(&b.0.len()))
            .then(a.0.cmp(&b.0))
    });
    let named =
        |support: &[usize]| -> Vec<String> { support.iter().map(|&k| labels[k].clone()).collect() };
    let class_ids: BTreeSet<usize> = classes.iter().copied().collect();
    let stability = Stability {
        planned,
        completed: planned - failed.len(),
        failed,
        term_frequency: term_count.iter().map(|&c| share(c)).collect(),
        class_frequency: class_ids
            .iter()
            .map(|&class| ClassFrequency {
                class,
                members: (0..labels.len())
                    .filter(|&k| classes[k] == class)
                    .map(|k| labels[k].clone())
                    .collect(),
                frequency: share(class_count.get(&class).copied().unwrap_or(0)),
            })
            .collect(),
        supports: supports
            .iter()
            .map(|(support, count)| SupportFrequency {
                terms: named(support),
                classes: class_support(support, classes).into_iter().collect(),
                frequency: share(*count),
            })
            .collect(),
        selected_class_support_frequency: share(same_class_support),
        class_support_jaccard_median: median(jaccards),
    };
    (
        stability,
        supports
            .into_iter()
            .map(|(support, count)| (support, share(count)))
            .collect(),
    )
}

fn fixed(id: &str) -> Expression {
    Expression::Fixed {
        id: SemanticId(id.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
/// The slot's expression for a support: the chart's inverse of the constant plus each
/// coefficient times its term. `shape` names the parameter that replaces a saturating factor's
/// literal `kappa`.
pub fn slot_expression(
    library: &CompiledLibrary,
    inputs: &[InputDeclaration],
    chart: TargetChart,
    support: &[usize],
    constant_parameter: Option<&str>,
    coefficient_parameters: &[String],
    shape: &dyn Fn(&crate::library::Factor) -> Option<String>,
    typed: &dyn Fn(usize) -> Option<TypedReference>,
) -> Result<Expression> {
    let mut args: Vec<Expression> = constant_parameter.map(fixed).into_iter().collect();
    for (&term, parameter) in support.iter().zip(coefficient_parameters) {
        args.push(Expression::Multiply {
            args: vec![
                fixed(parameter),
                library.expression(term, inputs, shape, typed)?,
            ],
        });
    }
    let predictor = match args.len() {
        0 => Expression::Constant { value: 0.0 },
        1 => args.pop().expect("one argument"),
        _ => Expression::Add { args },
    };
    Ok(match chart {
        TargetChart::Identity => predictor,
        TargetChart::Log => Expression::Exp {
            arg: Box::new(predictor),
        },
        TargetChart::Logit { lower, upper } => {
            let expit = Expression::Expit {
                arg: Box::new(predictor),
            };
            if lower == 0.0 && upper == 1.0 {
                expit
            } else {
                Expression::Add {
                    args: vec![
                        Expression::Constant { value: lower },
                        Expression::Multiply {
                            args: vec![
                                Expression::Constant {
                                    value: upper - lower,
                                },
                                expit,
                            ],
                        },
                    ],
                }
            }
        }
    })
}

/// The parameters that carry the reference and scale of input `index`, where the input is a
/// quantity with a unit the model types: a state-derived driver. A covariate keeps the literal
/// the covariate terms of the grammar already write.
pub fn typed_reference(
    inputs: &[InputDeclaration],
    prefix: &str,
    index: usize,
) -> Option<TypedReference> {
    let input = &inputs[index];
    (matches!(input.provenance, InputProvenance::PreEventState { .. }) && input.unit != "1").then(
        || TypedReference {
            reference: format!("{prefix}_REF_{}", input.id),
            scale: format!("{prefix}_SCALE_{}", input.id),
        },
    )
}

/// What a printed expression's bare names resolve against: the lowered parameters and the
/// inputs' leaves.
pub fn declarations(inputs: &[InputDeclaration], parameters: &[String]) -> Declarations {
    let mut out = Declarations {
        parameters: parameters.iter().cloned().collect(),
        ..Declarations::default()
    };
    for input in inputs {
        match &input.provenance {
            InputProvenance::BaselineCovariate { covariate }
            | InputProvenance::SeriesCovariate { covariate, .. } => {
                out.covariates.insert(covariate.clone());
            }
            InputProvenance::PreEventState {
                individual_parameter,
            } => {
                out.individuals.insert(individual_parameter.clone());
            }
            InputProvenance::Prediction { .. } => {}
        }
    }
    out
}

fn error_summary(pairs: &[(f64, f64)]) -> Option<ErrorSummary> {
    if pairs.is_empty() {
        return None;
    }
    let n = pairs.len() as f64;
    let rmse = (pairs.iter().map(|(y, f)| (y - f).powi(2)).sum::<f64>() / n).sqrt();
    let mean = pairs.iter().map(|(y, _)| y).sum::<f64>() / n;
    let sd = (pairs.iter().map(|(y, _)| (y - mean).powi(2)).sum::<f64>() / n).sqrt();
    Some(ErrorSummary {
        rows: pairs.len(),
        rmse,
        relative: (sd > 0.0).then(|| rmse / sd),
    })
}

/// The proposal document of `samples` under `request`. Resamples run on `threads` workers; the
/// document does not depend on their number.
pub fn propose(
    samples: &EffectSamples,
    request: &ProposalRequest,
    threads: Option<usize>,
) -> Result<EffectProposal> {
    samples.validate()?;
    request.validate(samples)?;
    let mut library = CompiledLibrary::build(&samples.inputs, request)?;
    let discovery = request
        .split
        .as_ref()
        .map(|split| discovery_units(samples, split.discovery_fraction, split.seed));
    let design = Design::build(samples, &library, request, discovery.as_ref())?;
    library.class = design.duplicate_of.clone();
    let active = design.active();
    let reg = Regression {
        columns: &design.columns,
        y: &design.y,
        weights: &design.weights,
        teacher_variance: &design.teacher_variance,
        active: &active,
    };
    let rows: Vec<usize> = (0..design.rows.len()).collect();
    let labels = |support: &[usize]| -> Vec<String> {
        support
            .iter()
            .map(|&k| library.terms[k].label.clone())
            .collect()
    };
    let invalid = mantra_types::MantraError::Validation;
    let scale = scales(&reg, &rows, request.column_scale).map_err(invalid)?;

    // Each numeric input's fitted range, which splits the evaluation rows.
    let mut input_ranges = Vec::new();
    for (k, input) in samples.inputs.iter().enumerate() {
        if !matches!(input.domain, InputKind::Numeric { .. }) {
            continue;
        }
        let values = design
            .rows
            .iter()
            .filter_map(|&r| match samples.rows[r].inputs[k] {
                InputValue::Value { value } => Some(value),
                _ => None,
            });
        let (minimum, maximum) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
        input_ranges.push((k, minimum, maximum));
    }
    let outside = |row: usize| {
        input_ranges.iter().any(|&(k, lo, hi)| {
            matches!(samples.rows[row].inputs[k], InputValue::Value { value } if value < lo || value > hi)
        })
    };

    // The design points the rule scores: inside the fitted range only, so no extrapolated value
    // of the teacher is evidence.
    let design_points = match request.complexity {
        ComplexityRule::TeacherDiscrepancyAtDesign { .. } => {
            let inside: Vec<_> = design
                .evaluation
                .iter()
                .filter(|e| !outside(e.row))
                .collect();
            if inside.is_empty() {
                return Err(invalid(
                    "the teacher_discrepancy_at_design rule needs design points inside every numeric input's fitted range, and the samples have none"
                        .into(),
                ));
            }
            let mut total = 0.0;
            for e in &inside {
                let row = &samples.rows[e.row];
                let sd = row.teacher_sd.ok_or_else(|| {
                    invalid(format!(
                        "the teacher_discrepancy_at_design rule needs a teacher_sd at every design point, and {} has none",
                        row.unit
                    ))
                })?;
                total += sd * sd;
            }
            Some(DesignPoints {
                values: inside.iter().map(|e| e.values.clone()).collect(),
                y: inside.iter().map(|e| e.y).collect(),
                teacher_variance: total / inside.len() as f64,
            })
        }
        ComplexityRule::OneSe { .. }
        | ComplexityRule::Bic
        | ComplexityRule::TeacherDiscrepancy { .. } => None,
    };

    let planned = request.resampling.resamples;
    let mut solver_reports = Vec::new();
    // Each candidate support with the solvers that produced it.
    let mut candidates: Vec<(Vec<usize>, Vec<ProposalSource>)> = Vec::new();
    let mut note = |support: &[usize], source: ProposalSource| match candidates
        .iter_mut()
        .find(|(s, _)| s == support)
    {
        Some((_, sources)) => sources.push(source),
        None => candidates.push((support.to_vec(), vec![source])),
    };
    for solver in &request.solvers {
        let grid = settings(solver, &reg, &rows, &scale);
        let rules = Rules {
            library: &library,
            solver,
            settings: &grid,
            column_scale: request.column_scale,
            complexity: request.complexity,
            design: design_points.as_ref(),
        };
        let full: Selection = select(&reg, &design.unit, &rows, &rules, 0).map_err(|why| {
            invalid(format!(
                "{}: the selection on the full rows failed: {why}",
                solver.word()
            ))
        })?;
        let resamples = mantra_exec::map_outer(Axis::Replicate, threads, planned, |b| {
            let drawn = bootstrap_rows(&design, request.resampling.seed, b + 1);
            select(&reg, &design.unit, &drawn, &rules, b + 1).map(|s| s.support)
        })?;
        let all_labels: Vec<String> = library.terms.iter().map(|t| t.label.clone()).collect();
        let (stability, supports) =
            summarize_resamples(&resamples, &full.support, &design.classes, &all_labels);
        let frequency_of = |support: &[usize]| {
            supports
                .iter()
                .find(|(s, _)| s == support)
                .map_or(0.0, |(_, f)| *f)
        };
        note(
            &full.support,
            ProposalSource {
                solver: solver.word().into(),
                selected: true,
                frequency: frequency_of(&full.support),
            },
        );
        for (support, frequency) in &supports {
            if *support != full.support && *frequency >= request.resampling.retain_min_frequency {
                note(
                    support,
                    ProposalSource {
                        solver: solver.word().into(),
                        selected: false,
                        frequency: *frequency,
                    },
                );
            }
        }
        solver_reports.push(SolverReport {
            solver: solver.word().into(),
            settings: grid.clone(),
            path: full
                .path
                .iter()
                .map(|entry| PathReport {
                    setting: entry.setting,
                    terms: entry.support.as_deref().map(labels),
                    failure: entry.failure.clone(),
                    criterion: entry.criterion,
                    design_criterion: entry.design_criterion,
                    standard_error: entry.standard_error,
                    admissible: entry.admissible,
                })
                .collect(),
            chosen: full.chosen,
            selected: labels(&full.support),
            rule_met: full.rule_met,
            stability,
        });
    }

    // The full-sample selections first, then the other retained supports, most frequent first.
    let best =
        |sources: &[ProposalSource]| sources.iter().map(|s| s.frequency).fold(0.0_f64, f64::max);
    candidates.sort_by(|a, b| {
        let selected = |c: &(Vec<usize>, Vec<ProposalSource>)| c.1.iter().any(|s| s.selected);
        selected(b)
            .cmp(&selected(a))
            .then(best(&b.1).total_cmp(&best(&a.1)))
            .then(a.0.len().cmp(&b.0.len()))
            .then(a.0.cmp(&b.0))
    });
    let keep = candidates
        .iter()
        .filter(|c| c.1.iter().any(|s| s.selected))
        .count()
        .max(request.resampling.max_proposals);
    candidates.truncate(keep);

    let mut proposals = Vec::new();
    let mut unfitted_supports = Vec::new();
    for (support, sources) in candidates {
        let fit = match fit_support(&reg, &rows, &support, &scale) {
            Ok(fit) => fit,
            Err(reason) => {
                unfitted_supports.push(UnfittedSupport {
                    terms: labels(&support),
                    reason,
                });
                continue;
            }
        };
        let prefix = &request.coefficient_prefix;
        let constant_parameter =
            (samples.target.constant == ConstantTreatment::Lowered).then(|| format!("{prefix}_0"));
        let parameters: Vec<String> = (1..=support.len())
            .map(|k| format!("{prefix}_{k}"))
            .collect();
        let expression = slot_expression(
            &library,
            &samples.inputs,
            samples.target.chart,
            &support,
            constant_parameter.as_deref(),
            &parameters,
            &|_| None,
            &|input| typed_reference(&samples.inputs, prefix, input),
        );
        let mut declared = parameters.clone();
        declared.extend(constant_parameter.clone());
        for input in 0..samples.inputs.len() {
            if let Some(typed) = typed_reference(&samples.inputs, prefix, input) {
                declared.extend([typed.reference, typed.scale]);
            }
        }
        let names = declarations(&samples.inputs, &declared);
        let (expression, expression_text, lowering_refusal) = match expression {
            Ok(e) => {
                let text = expression_text::print(&e, &names);
                (Some(e), Some(text), None)
            }
            Err(why) => (None, None, Some(why.to_string())),
        };
        let fitted: Vec<(f64, f64)> = rows
            .iter()
            .map(|&i| (design.y[i], fit.predict(|k| design.columns[k][i])))
            .collect();
        let evaluated = |want_outside: bool| {
            let pairs: Vec<(f64, f64)> = design
                .evaluation
                .iter()
                .filter(|e| outside(e.row) == want_outside)
                .map(|e| (e.y, fit.predict(|k| e.values[k])))
                .collect();
            error_summary(&pairs)
        };
        let (constant_se, ses) = match &fit.standard_errors {
            Some((c, s)) => (Some(*c), s.iter().map(|v| Some(*v)).collect()),
            None => (None, vec![None; support.len()]),
        };
        proposals.push(Proposal {
            index: proposals.len(),
            terms: labels(&support),
            classes: class_support(&support, &design.classes)
                .into_iter()
                .collect(),
            sources,
            constant: fit.intercept,
            constant_surrogate_standard_error: constant_se,
            constant_parameter,
            coefficients: support
                .iter()
                .enumerate()
                .map(|(a, &k)| Coefficient {
                    parameter: parameters[a].clone(),
                    term: library.terms[k].label.clone(),
                    value: fit.coefficients[a],
                    surrogate_standard_error: ses[a],
                })
                .collect(),
            expression,
            expression_text,
            lowering_refusal,
            approximation: Approximation {
                fitted: error_summary(&fitted).expect("a design has rows"),
                evaluated_inside: evaluated(false),
                evaluated_outside: evaluated(true),
            },
        });
    }

    Ok(EffectProposal {
        schema_version: PROPOSAL_SCHEMA.into(),
        maturity: MATURITY.into(),
        method: METHOD_NAME.into(),
        surrogate: SURROGATE_NAME.into(),
        label: if discovery.is_some() {
            ProposalLabel::DiscoverySplit
        } else {
            ProposalLabel::Exploratory
        },
        samples_digest: canonical_digest(samples),
        teacher: samples.teacher.clone(),
        target: samples.target.clone(),
        inputs: samples.inputs.clone(),
        resampling_unit: samples.resampling_unit.clone(),
        request: request.clone(),
        rows: RowAccounting {
            total: samples.rows.len(),
            fitted: design.rows.len(),
            evaluated: design.evaluation.len(),
            excluded: design.excluded.clone(),
            units: design.units.len(),
            failed_units: samples.failed_units.len(),
            confirmation_units: discovery.as_ref().map(|d| {
                samples
                    .rows
                    .iter()
                    .filter(|r| !matches!(r.context, RowContext::DesignPoint { .. }))
                    .map(|r| r.unit.clone())
                    .filter(|u| !d.contains(u))
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect()
            }),
        },
        input_ranges: input_ranges
            .iter()
            .map(|&(k, minimum, maximum)| InputRange {
                input: samples.inputs[k].id.clone(),
                minimum,
                maximum,
            })
            .collect(),
        library: library
            .terms
            .iter()
            .enumerate()
            .map(|(k, term)| TermReport {
                label: term.label.clone(),
                class: design.classes[k],
                scale: scale[k],
                duplicate_of: (design.duplicate_of[k] != k)
                    .then(|| library.terms[design.duplicate_of[k]].label.clone()),
                undefined_rows: design.undefined_rows[k],
            })
            .collect(),
        design_score: design_points.as_ref().map(|points| DesignScore {
            points: points.y.len(),
            outside_range: design.evaluation.len() - points.y.len(),
            mean_teacher_variance: points.teacher_variance,
        }),
        solvers: solver_reports,
        proposals,
        unfitted_supports,
    })
}
