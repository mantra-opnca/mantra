//! Stage B: each retained proposal lowered and estimated under the population objective, beside
//! declared comparators, with held-out scores over folds of the subjects.
//!
//! The surrogate's coefficients only start a refit. A refit that fails or does not converge is
//! kept, named and counted; a held-out fold whose training fit failed has no score and stays in
//! its entry. Where the proposal read a discovery split, only the confirmation subjects are
//! refitted.

use crate::library::CompiledLibrary;
use crate::lower::{
    held_ids, held_request, lower_of, slot_operations, LoweredParameter, ShapeTreatment,
    SlotParameter,
};
use crate::proposal::{slot_expression, EffectProposal, ProposalLabel, ProposalView};
use crate::sample::fold_assignment;
use crate::samples::{canonical_digest, ConstantTreatment};
use crate::MATURITY;
use mantra_authoring::expression_text::{self, Declarations};
use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_data::SegmentedPopulation;
use mantra_exec::Axis;
use mantra_fit::uncertainty::{
    compile_with_held, record_parameter_uncertainty, ParameterUncertaintyRequest,
};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const REFIT_REQUEST_SCHEMA: &str = "mantra.effect-refit-request/v1alpha1";
pub const REFIT_REPORT_SCHEMA: &str = "mantra.effect-refit-report/v1alpha1";

/// A parameter a conventional form declares.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FormParameter {
    pub id: String,
    pub value: f64,
    pub domain: ParameterDomain,
    /// The parameter's unit; dimensionless where none is given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

/// A model the proposals are compared with, fitted and scored exactly as they are.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Comparator {
    /// The flexible teacher itself, not distilled. Its held-out score reads the cross-fitting
    /// fold fits, where the request's folds are the ones they were made on.
    Teacher,
    /// The slot at its reference: no effect.
    Null,
    /// A prespecified conventional form: the slot's expression as text over the model's names and
    /// the parameters it adds.
    Form {
        name: String,
        expression: String,
        parameters: Vec<FormParameter>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldOut {
    pub folds: usize,
    pub seed: u64,
    /// Whether each fold lists its held-out subjects' terms, for a score over a declared
    /// subgroup of them.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub subject_terms: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RefitRequest {
    pub schema_version: String,
    /// Indices of the document's proposals to refit.
    pub proposals: Vec<usize>,
    pub shape: ShapeTreatment,
    pub max_iterations: usize,
    pub comparators: Vec<Comparator>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out: Option<HeldOut>,
    /// Whether each full refit runs the default parameter-uncertainty step.
    pub uncertainty: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RefitLabel {
    /// The subjects that chose the expression also estimated it.
    Exploratory,
    /// Only subjects the proposal never read were refitted.
    ConfirmationSplit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    Proposal,
    Teacher,
    Null,
    Form,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RefitStatus {
    Converged,
    Unconverged,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterEstimate {
    pub id: String,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AddedCovariance {
    pub parameters: Vec<String>,
    pub covariance: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FoldScore {
    pub fold: usize,
    pub training_subjects: usize,
    pub held_out_subjects: usize,
    pub training_converged: Option<bool>,
    pub failure: Option<String>,
    pub failed_subjects: usize,
    /// The sum of the held-out subjects' Laplace terms at the training fit's estimates.
    pub nll: Option<f64>,
    /// Each held-out subject's term of that sum, where the request asks for them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_terms: Option<Vec<SubjectTerm>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectTerm {
    pub subject: String,
    pub nll: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldOutScore {
    pub folds: Vec<FoldScore>,
    /// Nats per held-out subject, lower better; none unless every fold was scored on every
    /// subject.
    pub score: Option<f64>,
    pub unavailable: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RefitEntry {
    pub name: String,
    pub kind: EntryKind,
    pub proposal: Option<usize>,
    pub terms: Option<Vec<String>>,
    pub expression_text: Option<String>,
    pub model_hash: Option<String>,
    pub operations: Vec<TransformOperation>,
    pub lowered: Vec<LoweredParameter>,
    pub status: RefitStatus,
    pub failure: Option<String>,
    pub objective: Option<f64>,
    pub iterations: Option<usize>,
    /// Every population parameter of the fitted model.
    pub parameters: Vec<ParameterEstimate>,
    pub boundary_diagnostics: Vec<String>,
    pub uncertainty_qualified: Option<bool>,
    pub uncertainty_unavailable: Option<String>,
    /// The natural covariance of the parameters the lowering added, from the refit's uncertainty
    /// report.
    pub added_covariance: Option<AddedCovariance>,
    pub held_out: Option<HeldOutScore>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RefitReport {
    pub schema_version: String,
    pub maturity: String,
    /// The objective every entry was estimated and scored under.
    pub objective_name: String,
    pub label: RefitLabel,
    pub proposal_digest: String,
    pub teacher_fit_digest: String,
    pub subjects: usize,
    pub request: RefitRequest,
    pub entries: Vec<RefitEntry>,
}

/// A refitted entry's model and fit, for a caller that writes them out.
pub struct RefitArtifact {
    pub name: String,
    pub model: Vec<u8>,
    pub fit: Option<FitResult>,
}

pub struct RefitInputs<'a> {
    /// The teacher's model as it was fitted from.
    pub package: &'a ModelPackage,
    pub fit: &'a FitResult,
    pub population: &'a SegmentedPopulation,
    pub event_fingerprint: &'a str,
    pub policy: &'a RuntimePolicy,
    /// The teacher's cross-fitting fold fits, in fold order; read by the `teacher` comparator.
    pub fold_fits: &'a [Option<&'a FitResult>],
    pub threads: Option<usize>,
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

/// A candidate before it is fitted.
struct Candidate {
    name: String,
    kind: EntryKind,
    proposal: Option<usize>,
    terms: Option<Vec<String>>,
    expression_text: Option<String>,
    operations: Vec<TransformOperation>,
    lowered: Vec<LoweredParameter>,
    /// The package's bytes, or why there is none.
    model: std::result::Result<Vec<u8>, String>,
}

fn subjects_of(population: &SegmentedPopulation) -> BTreeSet<String> {
    population
        .subjects
        .iter()
        .map(|s| s.subject.0.clone())
        .collect()
}

fn fit_model(
    bytes: &[u8],
    held: &[String],
    inputs: &RefitInputs,
    population: &SegmentedPopulation,
    max_iterations: usize,
) -> Result<(ModelPackage, FitResult)> {
    let package = load_model_package(bytes)?.package;
    let held = held_request(Some(&package), inputs.fit.held.as_ref(), held);
    let plan = compile_with_held(&package, held.as_ref(), population)?;
    let config = FitConfig {
        max_iterations,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        population,
        inputs.policy,
        &config,
    )?;
    Ok((package, fit))
}

/// The held-out subjects' summed Laplace terms at `fitted`'s estimates.
fn score_held_out(
    package: &ModelPackage,
    fitted: &FitResult,
    held: &[String],
    held_out: &SegmentedPopulation,
    inputs: &RefitInputs,
) -> Result<(Vec<SubjectTerm>, usize)> {
    let mut at = package.clone();
    at.scientific_model = fitted.model.clone();
    let held = held_request(Some(&at), inputs.fit.held.as_ref(), held);
    let plan = compile_with_held(&at, held.as_ref(), held_out)?;
    let evaluation = mantra_engine::evaluate_population(&plan, held_out, inputs.policy)?;
    Ok((
        evaluation
            .subjects
            .iter()
            .map(|s| SubjectTerm {
                subject: s.subject.0.clone(),
                nll: s.laplace_nll,
            })
            .collect(),
        evaluation.failed_subjects,
    ))
}

/// What one task of the refit returns: a candidate's full fit, or one of its folds.
enum Piece {
    Full(Box<std::result::Result<(ModelPackage, FitResult), String>>),
    Fold(FoldScore),
}

/// The refit report of the document's proposals and the request's comparators, with each
/// entry's model and fit.
pub fn refit(
    inputs: &RefitInputs,
    document: &EffectProposal,
    request: &RefitRequest,
) -> Result<(RefitReport, Vec<RefitArtifact>)> {
    refit_of(inputs, &document.into(), request)
}

/// [`refit`] of a view: the proposals of any search over the library, lowered into the base fit
/// the view was made from.
pub fn refit_of(
    inputs: &RefitInputs,
    document: &ProposalView,
    request: &RefitRequest,
) -> Result<(RefitReport, Vec<RefitArtifact>)> {
    if !document.teacher && request.comparators.contains(&Comparator::Teacher) {
        return Err(invalid(
            "the refit request lists the `teacher` comparator and the proposals were not made from a fitted teacher; the base model is the `null` comparator".into(),
        ));
    }
    if request.schema_version != REFIT_REQUEST_SCHEMA {
        return Err(invalid(format!(
            "the refit request declares schema {:?}, not {REFIT_REQUEST_SCHEMA:?}",
            request.schema_version
        )));
    }
    if request.max_iterations == 0 {
        return Err(invalid("a refit needs at least one iteration".into()));
    }
    if request.held_out.as_ref().is_some_and(|h| h.folds < 2) {
        return Err(invalid("held-out scoring needs at least two folds".into()));
    }
    let slot = &document.target.individual_parameter;
    let mut base = inputs.package.clone();
    base.scientific_model = inputs.fit.model.clone();
    let base_bytes =
        serde_json::to_vec(&base).map_err(|e| MantraError::Serialization(e.to_string()))?;

    // The subjects that are refitted: all of them, or the confirmation split's.
    let (population, label) = match (&document.label, &document.confirmation_units) {
        (ProposalLabel::DiscoverySplit, Some(units)) => {
            let keep: BTreeSet<&String> = units.iter().collect();
            let confirmation = inputs
                .population
                .filter_subjects(|s| keep.contains(&s.subject.0));
            if confirmation.subjects.len() != units.len() {
                return Err(invalid(
                    "the proposal's confirmation units are not all subjects of the events".into(),
                ));
            }
            (confirmation, RefitLabel::ConfirmationSplit)
        }
        _ => (inputs.population.clone(), RefitLabel::Exploratory),
    };

    let mut candidates = Vec::new();
    for &index in &request.proposals {
        let lowered = lower_of(&base_bytes, document, index, request.shape);
        let proposal = document.proposals.get(index);
        candidates.push(match lowered {
            Ok(lowered) => Candidate {
                name: format!("proposal_{index}"),
                kind: EntryKind::Proposal,
                proposal: Some(index),
                terms: proposal.map(|p| p.terms.clone()),
                expression_text: Some(lowered.expression_text),
                operations: lowered.operations,
                lowered: lowered.parameters,
                model: Ok(lowered.bytes),
            },
            Err(error) => Candidate {
                name: format!("proposal_{index}"),
                kind: EntryKind::Proposal,
                proposal: Some(index),
                terms: proposal.map(|p| p.terms.clone()),
                expression_text: None,
                operations: Vec::new(),
                lowered: Vec::new(),
                model: Err(error.to_string()),
            },
        });
    }
    for comparator in &request.comparators {
        let candidate = match comparator {
            Comparator::Teacher => Candidate {
                name: "teacher".into(),
                kind: EntryKind::Teacher,
                proposal: None,
                terms: None,
                expression_text: None,
                operations: Vec::new(),
                lowered: Vec::new(),
                model: Ok(base_bytes.clone()),
            },
            Comparator::Null => {
                let library = CompiledLibrary::of(&document.inputs, &document.library)?;
                let constant = (document.target.constant == ConstantTreatment::Lowered)
                    .then(|| format!("{}_0", document.coefficient_prefix));
                let expression = slot_expression(
                    &library,
                    &document.inputs,
                    document.target.chart,
                    &[],
                    constant.as_deref(),
                    &[],
                    &|_| None,
                    &|_| None,
                )?;
                let start = document
                    .proposals
                    .iter()
                    .find(|p| p.terms.is_empty())
                    .or(document.proposals.first())
                    .map_or(0.0, |p| p.constant);
                let lowered: Vec<LoweredParameter> = constant
                    .iter()
                    .map(|id| LoweredParameter {
                        id: id.clone(),
                        value: start,
                        role: "constant".into(),
                        term: None,
                        unit: "1".into(),
                        held: false,
                    })
                    .collect();
                let declared: Vec<SlotParameter> = lowered
                    .iter()
                    .map(|p| SlotParameter {
                        id: &p.id,
                        value: p.value,
                        unit: "1",
                        domain: ParameterDomain::Real,
                    })
                    .collect();
                let operations = slot_operations(&base_bytes, slot, &expression, &declared)?;
                form_candidate(
                    "null".into(),
                    EntryKind::Null,
                    operations,
                    lowered,
                    &base_bytes,
                )
            }
            Comparator::Form {
                name,
                expression,
                parameters,
            } => {
                let mut names = Declarations::of_model(&base.scientific_model);
                names
                    .parameters
                    .extend(parameters.iter().map(|p| p.id.clone()));
                let parsed = expression_text::parse(expression, &names).map_err(|error| {
                    invalid(format!(
                        "comparator {name:?}: `{expression}` does not parse: {error:?}"
                    ))
                })?;
                let lowered: Vec<LoweredParameter> = parameters
                    .iter()
                    .map(|p| LoweredParameter {
                        id: p.id.clone(),
                        value: p.value,
                        role: "coefficient".into(),
                        term: None,
                        unit: "1".into(),
                        held: false,
                    })
                    .collect();
                let declared: Vec<SlotParameter> = parameters
                    .iter()
                    .map(|p| SlotParameter {
                        id: &p.id,
                        value: p.value,
                        unit: p.unit.as_deref().unwrap_or("1"),
                        domain: p.domain,
                    })
                    .collect();
                let operations = slot_operations(&base_bytes, slot, &parsed, &declared)?;
                let mut candidate = form_candidate(
                    name.clone(),
                    EntryKind::Form,
                    operations,
                    lowered,
                    &base_bytes,
                );
                candidate.expression_text = Some(expression.clone());
                candidate
            }
        };
        if candidates
            .iter()
            .any(|c: &Candidate| c.name == candidate.name)
        {
            return Err(invalid(format!(
                "two entries of the refit are named {:?}",
                candidate.name
            )));
        }
        candidates.push(candidate);
    }

    // Folds of the refitted subjects, on the stream the cross-fitting folds are dealt on, so a
    // request with the teacher's folds and seed reads the teacher's own fold fits.
    let folds = request.held_out.as_ref().map(|held| {
        (
            held.folds,
            fold_assignment(&population, held.folds, held.seed, inputs.event_fingerprint),
        )
    });
    let fold_count = folds.as_ref().map_or(0, |(k, _)| *k);
    let per = 1 + fold_count;
    let pieces = mantra_exec::map_outer(
        Axis::Candidate,
        inputs.threads,
        candidates.len() * per,
        |task| {
            let candidate = &candidates[task / per];
            let part = task % per;
            if part == 0 {
                let outcome = match (&candidate.model, candidate.kind) {
                    (Err(why), _) => Err(why.clone()),
                    // The teacher is not refitted: it is evaluated where it was fitted.
                    (Ok(_), EntryKind::Teacher) => Ok((base.clone(), inputs.fit.clone())),
                    (Ok(bytes), _) => fit_model(
                        bytes,
                        &held_ids(&candidate.lowered),
                        inputs,
                        &population,
                        request.max_iterations,
                    )
                    .map(|(package, mut fit)| {
                        if request.uncertainty {
                            record_parameter_uncertainty(
                                &package,
                                &mut fit,
                                &population,
                                inputs.policy,
                                &ParameterUncertaintyRequest::default(),
                            );
                        }
                        (package, fit)
                    })
                    .map_err(|e| e.to_string()),
                };
                return Piece::Full(Box::new(outcome));
            }
            let fold = part - 1;
            let (_, assignment) = folds.as_ref().expect("a fold task has folds");
            let training = population.filter_subjects(|s| assignment[&s.subject.0] != fold);
            let held_out = population.filter_subjects(|s| assignment[&s.subject.0] == fold);
            let mut score = FoldScore {
                fold,
                training_subjects: training.subjects.len(),
                held_out_subjects: held_out.subjects.len(),
                training_converged: None,
                failure: None,
                failed_subjects: 0,
                nll: None,
                subject_terms: None,
            };
            let trained: std::result::Result<(ModelPackage, FitResult), String> =
                match (&candidate.model, candidate.kind) {
                    (Err(why), _) => Err(why.clone()),
                    (Ok(_), EntryKind::Teacher) => match inputs.fold_fits.get(fold) {
                        Some(Some(fit))
                            if fit
                                .population_evaluation
                                .subjects
                                .iter()
                                .map(|s| s.subject.0.clone())
                                .collect::<BTreeSet<_>>()
                                == subjects_of(&training) =>
                        {
                            Ok((inputs.package.clone(), (*fit).clone()))
                        }
                        Some(Some(_)) => {
                            Err("the teacher's fold fit was made on other training subjects".into())
                        }
                        _ => Err("no teacher fit was supplied for the fold".into()),
                    },
                    (Ok(bytes), _) => fit_model(
                        bytes,
                        &held_ids(&candidate.lowered),
                        inputs,
                        &training,
                        request.max_iterations,
                    )
                    .map_err(|e| e.to_string()),
                };
            match trained {
                Err(why) => score.failure = Some(why),
                Ok((package, fit)) => {
                    score.training_converged = Some(fit.converged);
                    match score_held_out(
                        &package,
                        &fit,
                        &held_ids(&candidate.lowered),
                        &held_out,
                        inputs,
                    ) {
                        Ok((terms, failed)) => {
                            score.nll = Some(terms.iter().map(|t| t.nll).sum());
                            score.failed_subjects = failed;
                            if request.held_out.as_ref().is_some_and(|h| h.subject_terms) {
                                score.subject_terms = Some(terms);
                            }
                        }
                        Err(error) => score.failure = Some(error.to_string()),
                    }
                }
            }
            Piece::Fold(score)
        },
    )?;

    let mut entries = Vec::new();
    let mut artifacts = Vec::new();
    let mut pieces = pieces.into_iter();
    for candidate in candidates {
        let Some(Piece::Full(full)) = pieces.next() else {
            unreachable!("a candidate's first piece is its full fit")
        };
        let fold_scores: Vec<FoldScore> = (0..fold_count)
            .map(|_| match pieces.next() {
                Some(Piece::Fold(score)) => score,
                _ => unreachable!("a candidate's later pieces are its folds"),
            })
            .collect();
        let held_out = folds.as_ref().map(|_| {
            let complete = fold_scores
                .iter()
                .all(|f| f.nll.is_some() && f.failed_subjects == 0);
            let subjects: usize = fold_scores.iter().map(|f| f.held_out_subjects).sum();
            HeldOutScore {
                score: complete.then(|| {
                    fold_scores.iter().filter_map(|f| f.nll).sum::<f64>() / subjects as f64
                }),
                unavailable: (!complete).then(|| {
                    fold_scores
                        .iter()
                        .find_map(|f| f.failure.clone())
                        .unwrap_or_else(|| "a held-out subject could not be evaluated".into())
                }),
                folds: fold_scores,
            }
        });
        let mut entry = RefitEntry {
            name: candidate.name.clone(),
            kind: candidate.kind,
            proposal: candidate.proposal,
            terms: candidate.terms,
            expression_text: candidate.expression_text,
            model_hash: None,
            operations: candidate.operations,
            lowered: candidate.lowered,
            status: RefitStatus::Failed,
            failure: None,
            objective: None,
            iterations: None,
            parameters: Vec::new(),
            boundary_diagnostics: Vec::new(),
            uncertainty_qualified: None,
            uncertainty_unavailable: None,
            added_covariance: None,
            held_out,
        };
        let mut fitted = None;
        match *full {
            Err(why) => entry.failure = Some(why),
            Ok((package, fit)) => {
                entry.status = if fit.converged {
                    RefitStatus::Converged
                } else {
                    RefitStatus::Unconverged
                };
                let mut at = package;
                at.scientific_model = fit.model.clone();
                entry.model_hash = at.semantic_hash().ok();
                entry.iterations = Some(fit.iterations.len());
                entry.parameters = fit
                    .model
                    .parameters
                    .iter()
                    .map(|p| ParameterEstimate {
                        id: p.id.0.clone(),
                        value: p.value,
                    })
                    .collect();
                entry.boundary_diagnostics = fit.boundary_diagnostics.clone();
                entry.uncertainty_unavailable = fit.uncertainty_unavailable.clone();
                // The teacher's objective on a confirmation split is its evaluation there.
                entry.objective = if candidate.kind == EntryKind::Teacher
                    && label == RefitLabel::ConfirmationSplit
                {
                    compile_with_held(&at, inputs.fit.held.as_ref(), &population)
                        .and_then(|plan| {
                            mantra_engine::evaluate_population(&plan, &population, inputs.policy)
                        })
                        .ok()
                        .and_then(|e| e.objective)
                } else {
                    Some(fit.objective)
                };
                if let Some(report) = &fit.uncertainty {
                    entry.uncertainty_qualified = Some(report.qualification.qualified);
                    let summary = &report.natural_matrix_summary;
                    let positions: Option<Vec<usize>> = entry
                        .lowered
                        .iter()
                        .map(|p| summary.parameters.iter().position(|id| *id == p.id))
                        .collect();
                    if let (Some(positions), Some(covariance)) = (positions, &summary.covariance) {
                        if !positions.is_empty() {
                            entry.added_covariance = Some(AddedCovariance {
                                parameters: entry.lowered.iter().map(|p| p.id.clone()).collect(),
                                covariance: positions
                                    .iter()
                                    .map(|&a| positions.iter().map(|&b| covariance[a][b]).collect())
                                    .collect(),
                            });
                        }
                    }
                }
                fitted = Some(fit);
            }
        }
        if let Ok(model) = candidate.model {
            artifacts.push(RefitArtifact {
                name: candidate.name,
                model,
                fit: fitted,
            });
        }
        entries.push(entry);
    }

    Ok((
        RefitReport {
            schema_version: REFIT_REPORT_SCHEMA.into(),
            maturity: MATURITY.into(),
            objective_name: mantra_model::quadrature::LAPLACE_CONTINUOUS_NAME.into(),
            label,
            proposal_digest: document.digest.clone(),
            teacher_fit_digest: canonical_digest(inputs.fit),
            subjects: population.subjects.len(),
            request: request.clone(),
            entries,
        },
        artifacts,
    ))
}

fn form_candidate(
    name: String,
    kind: EntryKind,
    operations: Vec<TransformOperation>,
    lowered: Vec<LoweredParameter>,
    base: &[u8],
) -> Candidate {
    let model = apply_operations(base, &operations, Gate::Compile)
        .map(|t| t.bytes)
        .map_err(|error| format!("{error:?}"));
    Candidate {
        name,
        kind,
        proposal: None,
        terms: None,
        expression_text: None,
        operations,
        lowered,
        model,
    }
}
