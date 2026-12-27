//! A sparse-library effect search scored on a draw bank (issue #377, research; `mantra postre
//! library`, `docs/effect-discovery.md` "Search on a draw bank").
//!
//! Issue #227's `propose-effect` regresses a declared library of terms on samples of a fitted
//! teacher by least squares. Here the same library is searched with no teacher: each term's value
//! at a subject's baseline inputs is a column of the bank's covariate map on one location axis,
//! and every support is scored on the bank's recycled objective
//! ([`crate::DRAW_RECYCLED_OBJECTIVE`]), which reweights each subject's individual-parameter
//! draws at any locations, Omega and coefficients with no refit. The library, its heredity rule
//! and equivalence classes, the resampling summary and the lowering are `mantra-effect-discovery`'s;
//! the path, the unpenalized fits, the folds and the redraw rounds are this crate's.
//!
//! A column is linear in its coefficient, so every shape (`kappa`, a power, an `exp` rate) is the
//! library's declared literal. The objective is never `LaplaceContinuous`: a proposal is a start
//! for an exact refit (`propose-effect refit`), labelled as #227's are.

use crate::individual::{IndividualBank, RedrawRound, TailSubject};
use crate::methods::{
    extend_path, fit_structure_traced, paired_difference_se, penalized_fit, PenalizedFit, Penalty,
    Prepared,
};
use crate::select::subject_folds;
use mantra_authoring::expression_text;
use mantra_authoring::{apply_operations, Gate};
use mantra_data::SegmentedPopulation;
use mantra_effect_discovery as discovery;
use mantra_effect_discovery::library::{classes, CompiledLibrary, DUPLICATE_CORRELATION};
use mantra_effect_discovery::{
    ColumnScale, ConstantTreatment, InputDeclaration, InputProvenance, InputValue, Library,
    ProposalLabel, ProposalView, SlotScope, Split, Stability, Target, TargetChart, UnfittedSupport,
    ViewedProposal,
};
use mantra_engine::covariates::bind_subject_covariates;
use mantra_fit::group_lasso::norm;
use mantra_fit::FitResult;
use mantra_model::{Expression, ModelPackage};
use mantra_screening::covariate_search::dictionary::{Dictionary, Group, GroupForm};
use mantra_screening::covariate_search::fitter::{ParetoCheck, SharedValue};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const POSTRE_LIBRARY_SEARCH_SCHEMA: &str = "mantra.postre-library-search/v1alpha1";

/// The complexity rule: which support of the path is selected. There is no teacher, so #227's
/// `teacher_discrepancy` has no counterpart.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BankComplexity {
    /// The smallest support whose held-out recycled objective over subject folds is within one
    /// standard error (of the paired per-subject difference) of the path's minimum. In each fold
    /// the path is solved on the training subjects and each of its supports fitted there with no
    /// penalty.
    OneSe { folds: usize, seed: u64 },
    /// The minimum of `2 value + ln(n) k` over the path's supports, `value` the recycled
    /// objective at the support's unpenalized fit, `n` the subjects and `k` the support's size.
    Bic,
}

/// What a bootstrap resample of the subjects repeats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ResamplingScope {
    /// The penalized fit at the penalty the selection chose on every subject: a frequency is
    /// conditional on that penalty, not on the complexity rule.
    ChosenPenalty,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankResampling {
    /// Bootstrap resamples of the subjects; zero runs none.
    pub resamples: usize,
    pub seed: u64,
    /// A support at or above this frequency is retained as a proposal.
    pub retain_min_frequency: f64,
    pub max_proposals: usize,
    pub scope: ResamplingScope,
}

/// The `library` section of a PostRe request. Nothing has a default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LibrarySearchRequest {
    /// The slot a proposal is lowered into: an individual parameter of the base model that holds
    /// its chart's null value there and acts additively on `axis`' chart coordinate.
    pub target: Target,
    /// The bank axis the slot acts on, by its population parameter.
    pub axis: String,
    /// The library's inputs: baseline covariates.
    pub inputs: Vec<InputDeclaration>,
    pub library: Library,
    pub column_scale: ColumnScale,
    /// Penalties on the path, from the smallest that keeps every term out down to `min_ratio`
    /// of it.
    pub lambdas: usize,
    pub min_ratio: f64,
    pub max_iterations: usize,
    pub complexity: BankComplexity,
    pub resampling: BankResampling,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<Split>,
    pub coefficient_prefix: String,
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

impl LibrarySearchRequest {
    pub fn validate(&self) -> Result<()> {
        if self.library.inputs.is_empty() {
            return Err(invalid(
                "the library declares no input; it has no default".into(),
            ));
        }
        for input in &self.inputs {
            if !matches!(input.provenance, InputProvenance::BaselineCovariate { .. }) {
                return Err(invalid(format!(
                    "input {:?} is not a baseline covariate: a draw bank's covariate map reads one value per subject, and an event-scoped or series input stays with `propose-effect`'s teacher route",
                    input.id
                )));
            }
        }
        self.library.validate(&self.inputs)?;
        if self.target.scope != SlotScope::Continuous {
            return Err(invalid(format!(
                "the target {:?} is event-scoped: a draw bank's axes are subject-level locations",
                self.target.individual_parameter
            )));
        }
        if self.target.constant != ConstantTreatment::Absorbed {
            return Err(invalid(
                "the target's constant must be `absorbed`: the axis' location carries it, and a lowered constant beside it would have no information".into(),
            ));
        }
        if self.lambdas < 2 || !(self.min_ratio > 0.0 && self.min_ratio < 1.0) {
            return Err(invalid(
                "the path needs at least two penalties and a min_ratio inside (0, 1)".into(),
            ));
        }
        if self.max_iterations == 0 {
            return Err(invalid("a fit needs at least one iteration".into()));
        }
        if let BankComplexity::OneSe { folds, .. } = self.complexity {
            if folds < 2 {
                return Err(invalid("the one_se rule needs at least two folds".into()));
            }
        }
        let r = &self.resampling;
        if !(r.retain_min_frequency > 0.0 && r.retain_min_frequency <= 1.0) || r.max_proposals == 0
        {
            return Err(invalid(
                "resampling needs retain_min_frequency in (0, 1] and max_proposals of at least one"
                    .into(),
            ));
        }
        if let Some(split) = &self.split {
            if !(split.discovery_fraction > 0.0 && split.discovery_fraction < 1.0) {
                return Err(invalid(
                    "split.discovery_fraction must lie strictly between 0 and 1".into(),
                ));
            }
        }
        if self.coefficient_prefix.is_empty()
            || !self
                .coefficient_prefix
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(invalid(
                "coefficient_prefix must be a non-empty identifier".into(),
            ));
        }
        Ok(())
    }
}

/// One declared library term over the bank's subjects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankTerm {
    pub label: String,
    /// The term's equivalence class: the index (among the declared terms) of the class's first
    /// term. None for a term with no value at some subject.
    pub class: Option<usize>,
    /// The column's standard deviation over the subjects the search reads.
    pub scale: Option<f64>,
    /// The earlier term whose column this one repeats over the subjects; the search reads that
    /// one alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duplicate_of: Option<String>,
    /// Subjects whose inputs lie outside the term's domain. A term with any takes no part: a
    /// slot holding it would have no value for them.
    pub undefined_subjects: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankPathEntry {
    /// The penalty; none for the constant-only support, which every path holds first.
    pub lambda: Option<f64>,
    pub terms: Option<Vec<String>>,
    pub failure: Option<String>,
    /// The recycled objective at the support's unpenalized fit on every subject the search reads.
    pub value: Option<f64>,
    /// `one_se`: the held-out recycled objective summed over those subjects. `bic`: the criterion.
    pub criterion: Option<f64>,
    /// `one_se`: the standard error of the paired difference from the path's best entry.
    pub standard_error: Option<f64>,
    pub admissible: bool,
    /// `one_se`: why a fold gave the entry no held-out score.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held_out_failures: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankCoefficient {
    /// The parameter a lowering adds.
    pub parameter: String,
    pub term: String,
    /// The estimate on the recycled objective with every nuisance coordinate free: a start for
    /// the exact refit.
    pub value: f64,
    /// From the recycled objective's Hessian at the fit; none where it is not positive definite.
    /// It carries no selection uncertainty.
    pub standard_error: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankProposal {
    pub index: usize,
    pub terms: Vec<String>,
    pub classes: Vec<usize>,
    /// Whether this is the selection on every subject the search reads.
    pub selected: bool,
    /// How often a resample's penalized fit at the chosen penalty had this support.
    pub frequency: f64,
    pub coefficients: Vec<BankCoefficient>,
    /// The recycled objective at the fit, and its change from the constant-only support's.
    pub value: f64,
    pub value_change: Option<f64>,
    /// The locations and Omega re-estimated with the coefficients.
    pub shared: Vec<SharedValue>,
    pub stop: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto: Option<ParetoCheck>,
    pub expression_text: Option<String>,
    pub lowering_refusal: Option<String>,
}

/// The work a search did, failures in their own counts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankFitCounts {
    /// Penalized fits solved or attempted: the path on every subject, in each fold and one per
    /// resample.
    pub penalized: usize,
    pub penalized_failed: usize,
    /// Distinct unpenalized support fits, on every subject and in each fold.
    pub unpenalized: usize,
    pub unpenalized_failed: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LibrarySearchReport {
    pub schema_version: String,
    pub maturity: String,
    pub method: String,
    pub objective: String,
    pub label: ProposalLabel,
    pub bank_digest: String,
    pub request: LibrarySearchRequest,
    /// The bank's subjects, and those the search reads (all of them, or a split's discovery
    /// subjects).
    pub subjects: usize,
    pub search_subjects: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirmation_units: Option<Vec<String>>,
    pub library: Vec<BankTerm>,
    pub lambda_max: f64,
    pub path: Vec<BankPathEntry>,
    pub chosen: usize,
    pub selected: Vec<String>,
    pub stability: Stability,
    pub stability_scope: ResamplingScope,
    /// The penalty the resamples were solved at.
    pub stability_lambda: f64,
    pub proposals: Vec<BankProposal>,
    pub unfitted_supports: Vec<UnfittedSupport>,
    pub fits: BankFitCounts,
    /// Every subject above the Pareto threshold at a fit, or whose coverage refused a step: what
    /// a redraw round reads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tails: Vec<TailSubject>,
    /// The redraw rounds run before this report's bank.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redraws: Vec<RedrawRound>,
    pub limitations: Vec<String>,
}

impl LibrarySearchReport {
    /// The report as a lowering and a refit read it (`propose-effect lower|refit`).
    pub fn view(&self) -> ProposalView {
        ProposalView {
            label: self.label,
            confirmation_units: self.confirmation_units.clone(),
            target: self.request.target.clone(),
            inputs: self.request.inputs.clone(),
            library: self.request.library.clone(),
            coefficient_prefix: self.request.coefficient_prefix.clone(),
            undefined: self
                .library
                .iter()
                .map(|t| (t.label.clone(), t.undefined_subjects))
                .collect(),
            proposals: self
                .proposals
                .iter()
                .map(|p| ViewedProposal {
                    terms: p.terms.clone(),
                    constant: 0.0,
                    constant_parameter: None,
                    coefficients: p
                        .coefficients
                        .iter()
                        .map(|c| discovery::Coefficient {
                            parameter: c.parameter.clone(),
                            term: c.term.clone(),
                            value: c.value,
                            surrogate_standard_error: c.standard_error,
                        })
                        .collect(),
                    lowering_refusal: p.lowering_refusal.clone(),
                })
                .collect(),
            teacher: false,
            digest: discovery::canonical_digest(self),
        }
    }
}

/// What the search reads beside the bank: the base package, its fit and the events.
pub struct LibraryInputs<'a> {
    pub package: &'a ModelPackage,
    pub fit: &'a FitResult,
    pub population: &'a SegmentedPopulation,
}

/// The library over a bank's subjects: its terms' columns as a dictionary of one-form groups.
pub struct LibraryColumns {
    /// The declared library, every term.
    pub declared: CompiledLibrary,
    /// The terms with a value at every subject, classes set to the duplicates over the subjects.
    pub library: CompiledLibrary,
    /// Index into `declared` of each term of `library`.
    pub origin: Vec<usize>,
    /// Per declared term, the subjects outside its domain.
    pub undefined: Vec<usize>,
    /// Per term of `library`: its equivalence class and the first term it duplicates.
    pub classes: Vec<usize>,
    pub duplicate_of: Vec<usize>,
    /// The terms of `library` the search reads, one dictionary group each, in order.
    pub active: Vec<usize>,
    /// Per term of `library`, its column in bank subject order.
    pub columns: Vec<Vec<f64>>,
    /// The bank subjects the search reads (ascending), and the others' ids under a split.
    pub units: Vec<usize>,
    pub confirmation: Option<Vec<String>>,
    pub axis: usize,
}

impl LibraryColumns {
    /// The dictionary the bank's objective reads: one group per active term on the declared axis.
    pub fn dictionary(&self, bank: &IndividualBank, prefix: &str) -> Dictionary {
        let axis = &bank.axes[self.axis];
        Dictionary {
            groups: self
                .active
                .iter()
                .enumerate()
                .map(|(g, &term)| {
                    let label = self.library.terms[term].label.clone();
                    Group {
                        id: label.clone(),
                        individual_parameter: axis.individual_parameter.clone(),
                        covariate: label.clone(),
                        axis: self.axis,
                        forced: false,
                        forms: vec![GroupForm {
                            label,
                            term: None,
                            coefficients: vec![format!("{prefix}_T{}", g + 1)],
                            operation: None,
                            columns: self.columns[term].iter().map(|&v| vec![v]).collect(),
                            node_columns: BTreeMap::new(),
                        }],
                        missing: Vec::new(),
                    }
                })
                .collect(),
            refused: Vec::new(),
            nodes: BTreeMap::new(),
            missing: None,
        }
    }
}

/// The request's library evaluated at each bank subject's baseline inputs.
pub fn library_columns(
    inputs: &LibraryInputs<'_>,
    bank: &IndividualBank,
    request: &LibrarySearchRequest,
) -> Result<LibraryColumns> {
    request.validate()?;
    let axis = bank
        .axes
        .iter()
        .position(|a| a.population == request.axis && !a.individual_parameter.is_empty())
        .ok_or_else(|| {
            invalid(format!(
                "the bank has no location axis `{}`; its axes are {:?}",
                request.axis,
                bank.axes.iter().map(|a| &a.population).collect::<Vec<_>>()
            ))
        })?;
    let declared = CompiledLibrary::of(&request.inputs, &request.library)?;
    let mut values: Vec<Vec<InputValue>> = Vec::with_capacity(bank.subjects.len());
    for banked in &bank.subjects {
        let subject = inputs
            .population
            .subjects
            .iter()
            .find(|s| s.subject.0 == banked.subject)
            .ok_or_else(|| {
                invalid(format!(
                    "bank subject {} is not a subject of the events",
                    banked.subject
                ))
            })?;
        let row = discovery::baseline_inputs(&request.inputs, subject)?;
        for (input, value) in request.inputs.iter().zip(&row) {
            if let InputValue::State { reason, .. } = value {
                return Err(invalid(format!(
                    "input {:?} has no value for a bank subject ({reason}); the bank search refuses a missing or out-of-bounds input, since no subject can leave a population objective",
                    input.id
                )));
            }
        }
        values.push(row);
    }
    let mut undefined = vec![0usize; declared.terms.len()];
    for row in &values {
        for term in declared.undefined_at(row) {
            undefined[term] += 1;
        }
    }
    let origin: Vec<usize> = (0..declared.terms.len())
        .filter(|&k| undefined[k] == 0)
        .collect();
    if origin.is_empty() {
        return Err(invalid(
            "no library term has a value at every bank subject".into(),
        ));
    }
    let mut library = declared.restricted(&origin);
    let columns: Vec<Vec<f64>> = origin
        .iter()
        .map(|&k| {
            values
                .iter()
                .map(|row| declared.term_value(k, row).expect("a defined term"))
                .collect()
        })
        .collect();
    // A declared split: the search reads the discovery subjects, the others are listed.
    let ids: Vec<String> = bank.subjects.iter().map(|s| s.subject.clone()).collect();
    let (units, confirmation) = match &request.split {
        None => ((0..ids.len()).collect::<Vec<usize>>(), None),
        Some(split) => {
            let mut sorted = ids.clone();
            sorted.sort();
            let discovery = discovery::split_units(sorted, split.discovery_fraction, split.seed);
            let units: Vec<usize> = (0..ids.len())
                .filter(|&i| discovery.contains(&ids[i]))
                .collect();
            let confirmation: Vec<String> = ids
                .iter()
                .filter(|id| !discovery.contains(*id))
                .cloned()
                .collect();
            (units, Some(confirmation))
        }
    };
    let read: Vec<Vec<f64>> = columns
        .iter()
        .map(|column| units.iter().map(|&i| column[i]).collect())
        .collect();
    let class = classes(&read, request.library.collinearity, &library)?;
    let duplicate_of = classes(&read, DUPLICATE_CORRELATION, &library)?;
    library.class = duplicate_of.clone();
    let active = (0..library.terms.len())
        .filter(|&k| duplicate_of[k] == k)
        .collect();
    Ok(LibraryColumns {
        declared,
        library,
        origin,
        undefined,
        classes: class,
        duplicate_of,
        active,
        columns,
        units,
        confirmation,
        axis,
    })
}

fn chart_coordinate(chart: &str, value: f64) -> Option<f64> {
    match chart {
        "identity" => Some(value),
        "log" if value > 0.0 => Some(math::ln(value)),
        _ => None,
    }
}

/// Checks the declared slot against the declared axis: the base model's slot holds its chart's
/// null value, and moving the slot by `delta` on its chart moves the axis' individual parameter by
/// `delta` on the axis' chart and no other axis' at all. A term's coefficient on the bank is then
/// the coefficient of the lowered slot.
pub fn check_slot(
    inputs: &LibraryInputs<'_>,
    bank: &IndividualBank,
    request: &LibrarySearchRequest,
    axis: usize,
) -> Result<()> {
    const DELTA: f64 = 0.25;
    let slot = &request.target.individual_parameter;
    let mut base = inputs.package.clone();
    base.scientific_model = inputs.fit.model.clone();
    let bytes = serde_json::to_vec(&base).map_err(|e| MantraError::Serialization(e.to_string()))?;
    let values_of = |package: &ModelPackage| -> Result<Vec<Vec<(String, f64)>>> {
        let plan = mantra_fit::uncertainty::compile_with_held(
            package,
            inputs.fit.held.as_ref(),
            inputs.population,
        )?;
        inputs
            .population
            .subjects
            .iter()
            .map(|subject| {
                let bound = bind_subject_covariates(&plan, subject)?;
                bound
                    .as_ref()
                    .unwrap_or(&plan)
                    .evaluate_all_individual_parameters(&vec![0.0; plan.eta_ids.len()])
            })
            .collect()
    };
    let probe = |coordinate: f64| -> Result<Vec<Vec<(String, f64)>>> {
        if matches!(request.target.chart, TargetChart::Logit { .. }) {
            return Err(invalid(format!(
                "the target {slot:?} is on a logit chart; a bank axis moves additively on an identity or log chart"
            )));
        }
        let expression = Expression::Constant {
            value: request.target.chart.value(coordinate),
        };
        // A base slot that already is this constant: the probe is the base model itself.
        if base
            .scientific_model
            .individual_parameters
            .iter()
            .any(|p| p.id.0 == *slot && p.expression == expression)
        {
            return values_of(&base);
        }
        let operations = discovery::slot_operations(&bytes, slot, &expression, &[])?;
        let transformed = apply_operations(&bytes, &operations, Gate::Compile).map_err(|e| {
            invalid(format!(
                "the target {slot:?} does not take a constant: {e:?}"
            ))
        })?;
        values_of(&mantra_model::load_model_package(&transformed.bytes)?.package)
    };
    let (at_base, at_null, moved) = (values_of(&base)?, probe(0.0)?, probe(DELTA)?);
    let read = |values: &[(String, f64)], id: &str| -> Result<f64> {
        values
            .iter()
            .find(|(name, _)| name == id)
            .map(|(_, value)| *value)
            .ok_or_else(|| invalid(format!("{id} has no subject-level value")))
    };
    let close = |a: f64, b: f64, tolerance: f64| (a - b).abs() <= tolerance * a.abs().max(1.0);
    for (k, banked) in bank.axes.iter().enumerate() {
        if banked.individual_parameter.is_empty() {
            continue;
        }
        let id = &banked.individual_parameter;
        for subject in 0..at_base.len() {
            let (b, n, m) = (
                read(&at_base[subject], id)?,
                read(&at_null[subject], id)?,
                read(&moved[subject], id)?,
            );
            if !close(b, n, 1e-12) {
                return Err(invalid(format!(
                    "the base fit's slot {slot:?} does not hold its chart's null value: {id} is {b} in the base model and {n} with the slot at the null; the bank must be built from the fit of the model with the null slot"
                )));
            }
            if k != axis {
                if !close(n, m, 1e-12) {
                    return Err(invalid(format!(
                        "the slot {slot:?} moves {id}, which is not the declared axis `{}`; a slot acts on one bank axis",
                        request.axis
                    )));
                }
                continue;
            }
            let step = chart_coordinate(&banked.chart, m)
                .zip(chart_coordinate(&banked.chart, n))
                .map(|(m, n)| m - n);
            match step {
                Some(step) if (step - DELTA).abs() <= 1e-9 => {}
                Some(step) => {
                    return Err(invalid(format!(
                        "the slot {slot:?} does not act additively on axis `{}`: a step of {DELTA} on the slot's chart moves {id} by {step} on the axis' {} chart",
                        request.axis, banked.chart
                    )))
                }
                None => {
                    return Err(invalid(format!(
                        "axis `{}` is on the {} chart; the bank search reads an identity or log axis",
                        request.axis, banked.chart
                    )))
                }
            }
        }
    }
    Ok(())
}

/// A support's structure over the dictionary's groups.
fn structure_of(columns: &LibraryColumns, support: &[usize]) -> Vec<usize> {
    columns
        .active
        .iter()
        .map(|term| usize::from(support.contains(term)))
        .collect()
}

/// An unpenalized fit's argument: its coefficients, then its nuisance coordinates.
type SupportFit = (crate::methods::RecycledFit, Vec<f64>);

/// The unpenalized fit of `support` on `subjects`, started at zero coefficients and `nuisance`.
fn fit_support(
    prepared: &Prepared,
    columns: &LibraryColumns,
    support: &[usize],
    subjects: &[usize],
    nuisance: &[f64],
    max_iterations: usize,
) -> std::result::Result<SupportFit, String> {
    let structure = structure_of(columns, support);
    let objective = prepared.objective_over(&structure, Some(subjects.to_vec()));
    let mut start = vec![0.0; support.len()];
    start.extend_from_slice(nuisance);
    match fit_structure_traced(objective.as_ref(), &start, max_iterations, Some(prepared)) {
        Ok(fit) => {
            let mut x = fit.coefficients.clone();
            x.extend(fit.shared.iter().map(|value| value.value));
            Ok((fit, x))
        }
        Err(stall) => {
            prepared.record_stall(&structure, &stall);
            Err(stall.why)
        }
    }
}

/// The support of a penalized solution over the full structure: its nonzero terms under the
/// heredity rule.
fn support_of(columns: &LibraryColumns, x: &[f64]) -> Vec<usize> {
    let mut support: Vec<usize> = columns
        .active
        .iter()
        .enumerate()
        .filter(|(g, _)| x[*g] != 0.0)
        .map(|(_, &term)| term)
        .collect();
    columns.library.enforce_heredity(&mut support);
    support
}

/// One subject set's path: the null fit, and the solution at each penalty of the grid.
struct Path {
    null: std::result::Result<PenalizedFit, String>,
    entries: Vec<(f64, std::result::Result<PenalizedFit, String>)>,
}

/// The penalty that keeps every term out, finite under unit weights.
const NULL_PENALTY: f64 = f64::MAX / 4.0;

#[allow(clippy::too_many_arguments)]
fn solve_path(
    prepared: &Prepared,
    subjects: &[usize],
    full: &[usize],
    units: &[f64],
    penalty: &Penalty,
    grid: &[f64],
    start: &[f64],
    max_iterations: usize,
) -> Path {
    let objective = prepared.objective_over(full, Some(subjects.to_vec()));
    let null = penalized_fit(
        objective.as_ref(),
        units,
        penalty,
        NULL_PENALTY,
        start,
        max_iterations,
        &prepared.stalled,
    );
    let entries = match &null {
        Ok(fit) => extend_path(
            objective.as_ref(),
            units,
            penalty,
            &[],
            grid,
            max_iterations,
            &fit.0,
            &prepared.stalled,
        ),
        Err(why) => grid
            .iter()
            .map(|&lambda| (lambda, Err(format!("not reached: no null fit ({why})"))))
            .collect(),
    };
    Path { null, entries }
}

/// The search on a prepared bank. The report's `tails` are the subjects a redraw round reads.
pub fn library_search(
    prepared: &Prepared,
    columns: &LibraryColumns,
    request: &LibrarySearchRequest,
    threads: Option<usize>,
) -> Result<LibrarySearchReport> {
    request.validate()?;
    let numerical = MantraError::Numerical;
    let bank = prepared.individual.as_ref().ok_or_else(|| {
        invalid(
            "`mantra postre library` reads a draw bank (`importance_draws`): a marginal bank holds each subject's marginal term, not its individual parameters".into(),
        )
    })?;
    let dictionary = &prepared.dictionary;
    let full = dictionary.full();
    let p = columns.active.len();
    let subjects = &columns.units;
    let n = subjects.len();
    let labels: Vec<String> = columns
        .library
        .terms
        .iter()
        .map(|t| t.label.clone())
        .collect();
    let named =
        |support: &[usize]| -> Vec<String> { support.iter().map(|&k| labels[k].clone()).collect() };
    // Each active term's unit: its column's standard deviation over the subjects read, or one.
    let sd = |term: usize| -> f64 {
        let values: Vec<f64> = subjects.iter().map(|&i| columns.columns[term][i]).collect();
        let mean = values.iter().sum::<f64>() / n as f64;
        (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n as f64 - 1.0).max(1.0))
            .sqrt()
    };
    let full_objective = prepared.objective_over(&full, Some(subjects.clone()));
    let free = full_objective.dimension() - p;
    let mut units: Vec<f64> = columns
        .active
        .iter()
        .map(|&term| match request.column_scale {
            ColumnScale::PerColumnSd => sd(term),
            ColumnScale::None => 1.0,
        })
        .collect();
    units.extend(std::iter::repeat_n(1.0, free));
    let penalty = Penalty {
        blocks: (0..p).map(|k| vec![k]).collect(),
        block_group: (0..p).collect(),
        weights: vec![1.0; p],
    }
    .with_free(p, free);
    let zero_start = prepared.start(&full, None, &full);

    // The path's grid, from the gradient at the null fit on every subject read.
    let null = penalized_fit(
        full_objective.as_ref(),
        &units,
        &penalty,
        NULL_PENALTY,
        &zero_start,
        request.max_iterations,
        &prepared.stalled,
    )
    .map_err(|why| numerical(format!("the constant-only support has no fit: {why}")))?;
    let at = full_objective
        .evaluate(&null.0)
        .map_err(|_| numerical("the constant-only fit is outside support".into()))?;
    let lambda_max = (0..p)
        .map(|k| norm([at.gradient[k] / units[k]].into_iter()))
        .fold(0.0_f64, f64::max);
    if !(lambda_max > 0.0 && lambda_max.is_finite()) {
        return Err(numerical(format!(
            "the terms' gradient gives no path (lambda_max {lambda_max})"
        )));
    }
    let grid: Vec<f64> = (0..request.lambdas)
        .map(|k| {
            lambda_max * math::powf(request.min_ratio, k as f64 / (request.lambdas - 1) as f64)
        })
        .collect();
    let on_all = solve_path(
        prepared,
        subjects,
        &full,
        &units,
        &penalty,
        &grid,
        &zero_start,
        request.max_iterations,
    );
    let null_nuisance: Vec<f64> = null.0[p..].to_vec();

    // The path's supports: the constant-only one first, then one per penalty.
    let mut supports: Vec<std::result::Result<Vec<usize>, String>> = vec![Ok(Vec::new())];
    supports.extend(on_all.entries.iter().map(|(_, fit)| {
        fit.as_ref()
            .map(|fit| support_of(columns, &fit.0))
            .map_err(Clone::clone)
    }));
    // Each distinct support's unpenalized fit on every subject read.
    let mut fitted: BTreeMap<Vec<usize>, std::result::Result<SupportFit, String>> = BTreeMap::new();
    let fit_on_all =
        |support: &[usize],
         fitted: &mut BTreeMap<Vec<usize>, std::result::Result<SupportFit, String>>| {
            if !fitted.contains_key(support) {
                let fit = fit_support(
                    prepared,
                    columns,
                    support,
                    subjects,
                    &null_nuisance,
                    request.max_iterations,
                );
                fitted.insert(support.to_vec(), fit);
            }
        };
    for support in supports.iter().flatten() {
        fit_on_all(support, &mut fitted);
    }
    let value_of =
        |support: &[usize],
         fitted: &BTreeMap<Vec<usize>, std::result::Result<SupportFit, String>>| {
            fitted
                .get(support)
                .and_then(|fit| fit.as_ref().ok())
                .map(|(fit, _)| fit.value)
        };

    let entries = supports.len();
    let mut criterion: Vec<Option<f64>> = vec![None; entries];
    let mut standard_error: Vec<Option<f64>> = vec![None; entries];
    let mut held_out_failures: Vec<Vec<String>> = vec![Vec::new(); entries];
    let mut fold_penalized = (0usize, 0usize);
    let mut fold_unpenalized = (0usize, 0usize);
    match request.complexity {
        BankComplexity::Bic => {
            for (k, support) in supports.iter().enumerate() {
                if let Ok(support) = support {
                    criterion[k] = value_of(support, &fitted)
                        .map(|value| 2.0 * value + math::ln(n as f64) * support.len() as f64);
                }
            }
        }
        BankComplexity::OneSe { folds, seed } => {
            if folds > n {
                return Err(invalid(format!(
                    "the one_se rule declares {folds} folds over {n} subjects"
                )));
            }
            let held: Vec<Vec<usize>> = subject_folds(n, folds, seed)
                .into_iter()
                .map(|fold| {
                    fold.into_iter()
                        .map(|position| subjects[position])
                        .collect()
                })
                .collect();
            type FoldScores = Vec<std::result::Result<Vec<f64>, String>>;
            let per_fold = mantra_exec::map_outer(
                mantra_exec::Axis::Candidate,
                threads,
                held.len(),
                |f| -> (FoldScores, (usize, usize), (usize, usize)) {
                    let training: Vec<usize> = subjects
                        .iter()
                        .copied()
                        .filter(|i| !held[f].contains(i))
                        .collect();
                    let path = solve_path(
                        prepared,
                        &training,
                        &full,
                        &units,
                        &penalty,
                        &grid,
                        &zero_start,
                        request.max_iterations,
                    );
                    let penalized = (
                        1 + path.entries.len(),
                        usize::from(path.null.is_err())
                            + path.entries.iter().filter(|(_, fit)| fit.is_err()).count(),
                    );
                    let nuisance: Vec<f64> = match &path.null {
                        Ok(fit) => fit.0[p..].to_vec(),
                        Err(_) => null_nuisance.clone(),
                    };
                    let mut in_fold: Vec<std::result::Result<Vec<usize>, String>> =
                        vec![path.null.as_ref().map(|_| Vec::new()).map_err(Clone::clone)];
                    in_fold.extend(path.entries.iter().map(|(_, fit)| {
                        fit.as_ref()
                            .map(|fit| support_of(columns, &fit.0))
                            .map_err(Clone::clone)
                    }));
                    let mut cache: BTreeMap<Vec<usize>, std::result::Result<Vec<f64>, String>> =
                        BTreeMap::new();
                    let mut failed = 0usize;
                    let scores: FoldScores = in_fold
                        .iter()
                        .map(|support| {
                            let support =
                                support.as_ref().map_err(|why| format!("fold {f}: {why}"))?;
                            if !cache.contains_key(support) {
                                let scored = fit_support(
                                    prepared,
                                    columns,
                                    support,
                                    &training,
                                    &nuisance,
                                    request.max_iterations,
                                )
                                .and_then(|(_, x)| {
                                    let scorer = prepared
                                        .objective_over(&structure_of(columns, support), None);
                                    held[f]
                                        .iter()
                                        .map(|&i| {
                                            scorer.held_out(&x, i).ok_or_else(|| {
                                                format!("subject {i} outside support")
                                            })
                                        })
                                        .collect()
                                });
                                failed += usize::from(scored.is_err());
                                cache.insert(support.clone(), scored);
                            }
                            cache[support]
                                .clone()
                                .map_err(|why| format!("fold {f}: {why}"))
                        })
                        .collect();
                    (scores, penalized, (cache.len(), failed))
                },
            )?;
            // Per path entry, every subject's held-out score by its position among those read.
            let position: BTreeMap<usize, usize> =
                subjects.iter().enumerate().map(|(a, &i)| (i, a)).collect();
            let mut scores = vec![vec![f64::NAN; n]; entries];
            for (f, (fold_scores, penalized, unpenalized)) in per_fold.into_iter().enumerate() {
                fold_penalized.0 += penalized.0;
                fold_penalized.1 += penalized.1;
                fold_unpenalized.0 += unpenalized.0;
                fold_unpenalized.1 += unpenalized.1;
                for (k, row) in fold_scores.into_iter().enumerate() {
                    match row {
                        Ok(values) => {
                            for (&i, value) in held[f].iter().zip(values) {
                                scores[k][position[&i]] = value;
                            }
                        }
                        Err(why) => held_out_failures[k].push(why),
                    }
                }
            }
            for k in 0..entries {
                if held_out_failures[k].is_empty() {
                    criterion[k] = Some(scores[k].iter().sum());
                }
            }
            let best = (0..entries)
                .filter_map(|k| criterion[k].map(|c| (k, c)))
                .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
                .map(|(k, _)| k);
            if let Some(best) = best {
                for k in 0..entries {
                    if criterion[k].is_some() {
                        standard_error[k] = paired_difference_se(&scores[k], &scores[best]);
                    }
                }
            }
        }
    }
    // The selection: among the entries with a criterion and a fit on every subject read, the
    // admissible one with the smallest support.
    let size = |k: usize| supports[k].as_ref().map_or(usize::MAX, Vec::len);
    let usable = |k: usize| {
        criterion[k].is_some()
            && supports[k]
                .as_ref()
                .is_ok_and(|support| value_of(support, &fitted).is_some())
    };
    let best = (0..entries)
        .filter(|&k| usable(k))
        .min_by(|&a, &b| {
            criterion[a]
                .expect("usable")
                .total_cmp(&criterion[b].expect("usable"))
                .then(size(a).cmp(&size(b)))
                .then(a.cmp(&b))
        })
        .ok_or_else(|| {
            numerical(format!(
                "no support of the path has both a criterion and a fit on every subject: {}",
                held_out_failures
                    .iter()
                    .flatten()
                    .next()
                    .cloned()
                    .unwrap_or_else(|| "no support has a fit".into())
            ))
        })?;
    let admissible: Vec<bool> = (0..entries)
        .map(|k| {
            usable(k)
                && match request.complexity {
                    BankComplexity::Bic => k == best,
                    BankComplexity::OneSe { .. } => {
                        k == best
                            || standard_error[k].is_some_and(|se| {
                                criterion[k].expect("usable")
                                    <= criterion[best].expect("usable") + se
                            })
                    }
                }
        })
        .collect();
    let chosen = (0..entries)
        .filter(|&k| admissible[k])
        .min_by(|&a, &b| {
            size(a)
                .cmp(&size(b))
                .then(
                    criterion[a]
                        .expect("usable")
                        .total_cmp(&criterion[b].expect("usable")),
                )
                .then(a.cmp(&b))
        })
        .expect("the best entry is admissible");
    let selected: Vec<usize> = supports[chosen].clone().expect("a usable entry");

    // Stability: each resample's penalized fit at the chosen penalty.
    let stability_lambda = if chosen == 0 {
        grid[0]
    } else {
        grid[chosen - 1]
    };
    let resample_start: Vec<f64> = if chosen == 0 {
        null.0.clone()
    } else {
        on_all.entries[chosen - 1]
            .1
            .as_ref()
            .map_or_else(|_| null.0.clone(), |fit| fit.0.clone())
    };
    let planned = request.resampling.resamples;
    let outcomes = mantra_exec::map_outer(mantra_exec::Axis::Replicate, threads, planned, |b| {
        let seed = request
            .resampling
            .seed
            .wrapping_add((b as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let drawn: Vec<usize> = mantra_data::replication::bootstrap_indices(n, seed, n)
            .into_iter()
            .map(|position| subjects[position])
            .collect();
        let objective = prepared.objective_over(&full, Some(drawn));
        penalized_fit(
            objective.as_ref(),
            &units,
            &penalty,
            stability_lambda,
            &resample_start,
            request.max_iterations,
            &prepared.stalled,
        )
        .map(|fit| support_of(columns, &fit.0))
    })?;
    let (stability, frequencies) =
        discovery::summarize_resamples(&outcomes, &selected, &columns.classes, &labels);
    let frequency_of = |support: &[usize]| {
        frequencies
            .iter()
            .find(|(s, _)| s == support)
            .map_or(0.0, |(_, f)| *f)
    };

    // The proposals: the selection, then the other retained supports, most frequent first.
    let mut candidates: Vec<(Vec<usize>, bool, f64)> =
        vec![(selected.clone(), true, frequency_of(&selected))];
    for (support, frequency) in &frequencies {
        if *support != selected && *frequency >= request.resampling.retain_min_frequency {
            candidates.push((support.clone(), false, *frequency));
        }
    }
    candidates.truncate(request.resampling.max_proposals.max(1));
    let null_value = value_of(&[], &fitted);
    let prefix = &request.coefficient_prefix;
    let mut proposals = Vec::new();
    let mut unfitted_supports = Vec::new();
    for (support, is_selected, frequency) in candidates {
        fit_on_all(&support, &mut fitted);
        let (fit, x) = match &fitted[&support] {
            Ok(fit) => fit,
            Err(reason) => {
                unfitted_supports.push(UnfittedSupport {
                    terms: named(&support),
                    reason: reason.clone(),
                });
                continue;
            }
        };
        let structure = structure_of(columns, &support);
        let variances: Option<Vec<f64>> = prepared
            .objective_over(&structure, Some(subjects.clone()))
            .evaluate(x)
            .ok()
            .and_then(|at| mantra_model::cholesky(&at.hessian).ok())
            .and_then(|lower| mantra_engine::prior_whitening::inverse_from_cholesky(&lower).ok())
            .map(|covariance| (0..support.len()).map(|k| covariance[k][k]).collect());
        let parameters: Vec<String> = (1..=support.len())
            .map(|k| format!("{prefix}_{k}"))
            .collect();
        let declared_support: Vec<usize> = support.iter().map(|&k| columns.origin[k]).collect();
        let expression = discovery::slot_expression(
            &columns.declared,
            &request.inputs,
            request.target.chart,
            &declared_support,
            None,
            &parameters,
            &|_| None,
            &|_| None,
        );
        let (expression_text, lowering_refusal) = match expression {
            Ok(e) => (
                Some(expression_text::print(
                    &e,
                    &discovery::declarations(&request.inputs, &parameters),
                )),
                None,
            ),
            Err(why) => (None, Some(why.to_string())),
        };
        proposals.push(BankProposal {
            index: proposals.len(),
            terms: named(&support),
            classes: support
                .iter()
                .map(|&k| columns.classes[k])
                .collect::<BTreeSet<usize>>()
                .into_iter()
                .collect(),
            selected: is_selected,
            frequency,
            coefficients: support
                .iter()
                .enumerate()
                .map(|(a, &k)| BankCoefficient {
                    parameter: parameters[a].clone(),
                    term: labels[k].clone(),
                    value: fit.coefficients[a],
                    standard_error: variances
                        .as_ref()
                        .map(|v| v[a])
                        .filter(|v| v.is_finite() && *v >= 0.0)
                        .map(f64::sqrt),
                })
                .collect(),
            value: fit.value,
            value_change: null_value.map(|null| fit.value - null),
            shared: fit.shared.clone(),
            stop: fit.stop.clone(),
            pareto: fit.pareto.clone(),
            expression_text,
            lowering_refusal,
        });
    }

    let path: Vec<BankPathEntry> = (0..entries)
        .map(|k| BankPathEntry {
            lambda: (k > 0).then(|| grid[k - 1]),
            terms: supports[k].as_ref().ok().map(|s| named(s)),
            failure: match &supports[k] {
                Err(why) => Some(why.clone()),
                Ok(support) => fitted
                    .get(support)
                    .and_then(|fit| fit.as_ref().err().cloned()),
            },
            value: supports[k]
                .as_ref()
                .ok()
                .and_then(|support| value_of(support, &fitted)),
            criterion: criterion[k],
            standard_error: standard_error[k],
            admissible: admissible[k],
            held_out_failures: held_out_failures[k].clone(),
        })
        .collect();
    let mut tails: Vec<TailSubject> = fitted
        .values()
        .filter_map(|fit| fit.as_ref().ok())
        .filter_map(|(fit, _)| fit.pareto.as_ref())
        .flat_map(|check| check.over.iter().cloned())
        .collect();
    tails.extend(prepared.take_stalled());
    let library = (0..columns.declared.terms.len())
        .map(|declared| {
            let kept = columns.origin.iter().position(|&k| k == declared);
            BankTerm {
                label: columns.declared.terms[declared].label.clone(),
                class: kept.map(|k| columns.origin[columns.classes[k]]),
                scale: kept.map(sd),
                duplicate_of: kept
                    .filter(|&k| columns.duplicate_of[k] != k)
                    .map(|k| labels[columns.duplicate_of[k]].clone()),
                undefined_subjects: columns.undefined[declared],
            }
        })
        .collect();
    let all_penalized = (
        2 + on_all.entries.len() + fold_penalized.0 + planned,
        on_all
            .entries
            .iter()
            .filter(|(_, fit)| fit.is_err())
            .count()
            + usize::from(on_all.null.is_err())
            + fold_penalized.1
            + outcomes.iter().filter(|o| o.is_err()).count(),
    );
    Ok(LibrarySearchReport {
        schema_version: POSTRE_LIBRARY_SEARCH_SCHEMA.into(),
        maturity: crate::MATURITY.into(),
        method: discovery::METHOD_NAME.into(),
        objective: prepared.objective_name().into(),
        label: if columns.confirmation.is_some() {
            ProposalLabel::DiscoverySplit
        } else {
            ProposalLabel::Exploratory
        },
        bank_digest: prepared.digest.clone(),
        request: request.clone(),
        subjects: bank.subjects.len(),
        search_subjects: n,
        confirmation_units: columns.confirmation.clone(),
        library,
        lambda_max,
        path,
        chosen,
        selected: named(&selected),
        stability,
        stability_scope: request.resampling.scope,
        stability_lambda,
        proposals,
        unfitted_supports,
        fits: BankFitCounts {
            penalized: all_penalized.0,
            penalized_failed: all_penalized.1,
            unpenalized: fitted.len() + fold_unpenalized.0,
            unpenalized_failed: fitted.values().filter(|fit| fit.is_err()).count()
                + fold_unpenalized.1,
        },
        tails,
        redraws: Vec::new(),
        limitations: vec![
            "Every support is scored on the bank's recycled objective, never LaplaceContinuous: a proposal is a start for an exact refit, and its coefficients and standard errors carry no selection uncertainty and no chi-square claim.".into(),
            "Each term's shape (a saturating kappa, a power, an exp rate) is the library's declared literal: the bank's covariate map is linear in its coefficients.".into(),
            "The selection frequencies repeat the penalized fit at the chosen penalty on resamples of the subjects; they are conditional on that penalty, not on the complexity rule.".into(),
            "Inputs are time-invariant baseline covariates on one location axis; an event-scoped target or a series input stays with `propose-effect`'s teacher route.".into(),
        ],
    })
}

/// The whole command: the library's columns, the slot check, and the search run through the
/// bank's redraw rounds (a subject above the Pareto threshold at a fit, or whose coverage refused
/// a step, is redrawn at its posterior there and the search runs again, for up to `rounds`
/// rounds). The columns read the events alone, so every round has the same ones.
pub fn run_library_search(
    inputs: &crate::BankInputs<'_>,
    bank: IndividualBank,
    request: &LibrarySearchRequest,
    order: mantra_types::ReductionOrder,
    rounds: usize,
    threads: Option<usize>,
) -> Result<(LibrarySearchReport, IndividualBank)> {
    let read = LibraryInputs {
        package: inputs.package,
        fit: inputs.fit.single_level("the library search")?,
        population: inputs.population,
    };
    let columns = library_columns(&read, &bank, request)?;
    check_slot(&read, &bank, request, columns.axis)?;
    let (report, bank, _) = crate::follow::with_redraws_over(
        inputs,
        bank,
        rounds,
        |bank| {
            let digest = crate::individual::individual_bank_digest(bank)?;
            if bank.digest.as_deref() != Some(digest.as_str()) {
                return Err(invalid(
                    "the draw bank's digest does not match its content".into(),
                ));
            }
            crate::methods::prepare_individual_over(
                bank,
                columns.dictionary(bank, &request.coefficient_prefix),
                digest,
                order,
            )
        },
        |prepared, redraws| {
            let mut report = library_search(prepared, &columns, request, threads)?;
            report.redraws = redraws.to_vec();
            Ok((report.tails.clone(), report))
        },
    )?;
    Ok((report, bank))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_effect_discovery::library::{Factor, Function, Term};
    use mantra_effect_discovery::Heredity;

    fn columns(heredity: Heredity) -> LibraryColumns {
        let factor = |input: usize| Factor {
            input,
            function: Function::LogRatio,
            reference: 1.0,
            scale: 1.0,
        };
        let term = |label: &str, factors: Vec<Factor>, parents: Vec<usize>| Term {
            label: label.into(),
            factors,
            parents,
        };
        let library = CompiledLibrary {
            terms: vec![
                term("A:log", vec![factor(0)], vec![]),
                term("B:log", vec![factor(1)], vec![]),
                term("A:log*B:log", vec![factor(0), factor(1)], vec![0, 1]),
            ],
            heredity,
            class: vec![0, 1, 2],
        };
        LibraryColumns {
            declared: library.clone(),
            library,
            origin: vec![0, 1, 2],
            undefined: vec![0; 3],
            classes: vec![0, 1, 2],
            duplicate_of: vec![0, 1, 2],
            active: vec![0, 1, 2],
            columns: vec![vec![0.0]; 3],
            units: vec![0],
            confirmation: None,
            axis: 0,
        }
    }

    #[test]
    fn a_penalized_solutions_support_obeys_the_heredity_rule() {
        // The interaction alone, then with one parent, then with both; two nuisance coordinates
        // after the three coefficients are never part of a support.
        let alone = [0.0, 0.0, 0.3, 9.0, 9.0];
        let one = [0.2, 0.0, 0.3, 9.0, 9.0];
        let both = [0.2, -0.1, 0.3, 9.0, 9.0];
        let strong = columns(Heredity::Strong);
        assert_eq!(support_of(&strong, &alone), Vec::<usize>::new());
        assert_eq!(support_of(&strong, &one), vec![0]);
        assert_eq!(support_of(&strong, &both), vec![0, 1, 2]);
        let weak = columns(Heredity::Weak);
        assert_eq!(support_of(&weak, &alone), Vec::<usize>::new());
        assert_eq!(support_of(&weak, &one), vec![0, 2]);
        let none = columns(Heredity::None);
        assert_eq!(support_of(&none, &alone), vec![2]);
        // A support's structure is over the active terms, in their order.
        assert_eq!(structure_of(&none, &[0, 2]), vec![1, 0, 1]);
    }
}
