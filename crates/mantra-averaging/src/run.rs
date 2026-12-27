//! The analysis (issue #322): eligibility of every candidate before anything is combined, each
//! model's own answer, the mixture and the decision; or, for bootstrap selection, every candidate
//! refitted to every sample. A failed candidate, draw or replicate stays where it was asked for.
//!
//! # Parallel invariance
//!
//! Draws and replicates run under `mantra_exec::map_outer` in index order on streams keyed by
//! `(seed, "model-averaging-v1/<candidate>", draw or replicate, subject, purpose)`, and every sum
//! is taken over the results in that order, so a report is the same at any thread count.

use std::collections::BTreeMap;

use mantra_data::replication::{bootstrap_indices, resample_subjects};
use mantra_data::{compile_event_document, CanonicalEventDocument, EventKind, SegmentedPopulation};
use mantra_discrimination::dataset::fit_model;
use mantra_discrimination::request::FitSpec;
use mantra_engine::rng::derive_stream_seed;
use mantra_evidence::mie_be::counterfactual::{counterfactuals, Counterfactuals};
use mantra_evidence::mie_be::kernel::run_kernel;
use mantra_evidence::mie_be::request::{MieBeRequest, SimulationTarget};
use mantra_evidence::mie_be::roles::validate_roles;
use mantra_exec::Axis;
use mantra_fit::{AnyFitResult, EnsembleMember, UncertaintyEnsemble, UncertaintySource};
use mantra_interop::checkpoint::Checkpoint;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_project::comparison::{event_counts, likelihood_treatment_class};
use mantra_project::identity::canonical_sha256;
use mantra_project::information_criteria::{aic, bic, estimated_coordinates, refusal};
use mantra_types::{MantraError, Result};

use crate::combine::{aic_weights, combine, Combined, Component};
use crate::decision::{bioequivalence, first_scenario};
use crate::report::{
    BootstrapReport, CandidateReport, CombinedReport, DecisionReport, DecisionVerdict,
    ModelAveragingReport, OutputIdentity, RefitReport, ReplicateReport, ReportStatus,
    SensitivityReport, MODEL_AVERAGING_REPORT_SCHEMA, NON_CLAIMS,
};
use crate::request::{
    BootstrapSpec, Combination, Criterion, DuplicatePolicy, FailedCandidate, FailedFitPolicy,
    ModelAveragingRequest, ParameterUncertainty, ResamplingUnit, TargetSpec, WeightSpec,
};
use crate::target::{DrawAnswer, Target, STREAM_RUN};

/// How far a fit's objective, evaluated again on the request's events, may lie from the one it
/// reported, relative to its size: the conditional modes are found again.
const OBJECTIVE_TOLERANCE: f64 = 1e-5;

/// One candidate's files, read.
pub struct Candidate {
    pub package: ModelPackage,
    pub fit: Option<AnyFitResult>,
    /// The candidate's own events, where the request gives them.
    pub events: Option<CanonicalEventDocument>,
}

/// The files the target names, read.
pub enum Resolved {
    DerivedMetric {
        template: CanonicalEventDocument,
    },
    MieBioequivalence {
        request: Box<MieBeRequest>,
        template: CanonicalEventDocument,
    },
}

pub struct Inputs<'a> {
    pub request: &'a ModelAveragingRequest,
    /// In the request's order.
    pub candidates: &'a [Candidate],
    pub events: &'a CanonicalEventDocument,
    pub target: &'a Resolved,
    pub policy: &'a RuntimePolicy,
    /// Finished bootstrap replicates.
    pub checkpoint: Option<&'a Checkpoint<ReplicateReport>>,
}

/// The question as it is asked of a plan.
enum Question<'a> {
    Metric(Target<'a>),
    Mie {
        request: &'a MieBeRequest,
        scenarios: Counterfactuals,
    },
}

impl Question<'_> {
    fn outputs(&self) -> Vec<OutputIdentity> {
        match self {
            Self::Metric(target) => target
                .spec
                .scenarios
                .iter()
                .map(|scenario| OutputIdentity {
                    id: scenario.id.clone(),
                    value: Some(scenario.value),
                })
                .collect(),
            Self::Mie { request, .. } => request
                .metrics
                .iter()
                .map(|metric| OutputIdentity {
                    id: metric.metric.id.clone(),
                    value: None,
                })
                .collect(),
        }
    }

    /// Every member's answer, in order; `first` is the first member's index on the streams.
    fn answers(
        &self,
        members: &[EnsembleMember],
        candidate: &str,
        seed: u64,
        first: usize,
        policy: &RuntimePolicy,
    ) -> Result<Vec<DrawAnswer>> {
        match self {
            Self::Metric(target) => {
                mantra_exec::map_outer(Axis::Draw, policy.num_threads, members.len(), |draw| {
                    match &members[draw].plan {
                        Ok(plan) => target.answer(plan, candidate, seed, first + draw, policy),
                        Err(reason) => DrawAnswer::failed(target.outputs(), reason),
                    }
                })
            }
            Self::Mie { request, scenarios } => {
                // The kernel keys a draw by its place; the averaging seed, candidate and first
                // index key the call.
                let request = MieBeRequest {
                    seed: stream_seed(seed, candidate, first, "averaging/mie"),
                    ..(*request).clone()
                };
                Ok(run_kernel(&request, scenarios, members, policy)?
                    .into_iter()
                    .map(|draw| DrawAnswer {
                        subjects: vec![Vec::new(); draw.metrics.len()],
                        statistics: draw
                            .metrics
                            .iter()
                            .map(|metric| {
                                metric.gmr.ok_or_else(|| {
                                    draw.failed.clone().unwrap_or_else(|| {
                                        metric.failures.first().map_or_else(
                                            || "no ratio".into(),
                                            |f| {
                                                format!(
                                                    "virtual subject {}: {}",
                                                    f.virtual_subject, f.reason
                                                )
                                            },
                                        )
                                    })
                                })
                            })
                            .collect(),
                    })
                    .collect())
            }
        }
    }

    fn decide(
        &self,
        request: &ModelAveragingRequest,
        outputs: &[OutputIdentity],
        mixtures: &[Vec<Component<'_>>],
    ) -> Option<DecisionReport> {
        match self {
            Self::Metric(_) => request
                .decision
                .as_ref()
                .map(|spec| first_scenario(spec, outputs, mixtures)),
            Self::Mie { request, .. } => Some(bioequivalence(request, outputs, mixtures)),
        }
    }
}

fn stream_seed(seed: u64, candidate: &str, index: usize, purpose: &str) -> u64 {
    let run = format!("{STREAM_RUN}/{candidate}");
    let bytes = derive_stream_seed(seed, Some(&run), index, "__population__", purpose);
    u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes"))
}

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

/// A model's structure without its name or numbers: two candidates that share it are the same
/// model from different starts or fits.
fn structure_hash(package: &ModelPackage) -> Result<String> {
    let mut document = serde_json::to_value(&package.scientific_model)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    if let Some(model) = document.as_object_mut() {
        model.remove("id");
        for (list, fields) in [
            ("parameters", &["value"][..]),
            ("random_effects", &["covariance", "covariance_cholesky"][..]),
        ] {
            for entry in model
                .get_mut(list)
                .and_then(|v| v.as_array_mut())
                .into_iter()
                .flatten()
            {
                for field in fields {
                    entry.as_object_mut().map(|e| e.remove(*field));
                }
            }
        }
    }
    canonical_sha256(&document).map_err(MantraError::Validation)
}

fn fitted_package(package: &ModelPackage, fit: &AnyFitResult) -> ModelPackage {
    let mut fitted = package.clone();
    fitted.scientific_model = fit.model().clone();
    fitted
}

/// One candidate judged before anything is combined.
struct Judged {
    report: CandidateReport,
    /// Its plans, one per parameter draw.
    members: Vec<EnsembleMember>,
    qualified: bool,
}

struct Shared<'a> {
    inputs: &'a Inputs<'a>,
    question: Question<'a>,
    population: SegmentedPopulation,
}

impl Shared<'_> {
    fn blank(&self, index: usize) -> Result<CandidateReport> {
        let candidate = &self.inputs.candidates[index];
        Ok(CandidateReport {
            id: self.inputs.request.candidates[index].id.clone(),
            model_hash: candidate.package.semantic_hash()?,
            ineligible_because: Vec::new(),
            notes: Vec::new(),
            objective_name: None,
            objective: None,
            objective_on_events: None,
            estimated_coordinates: Vec::new(),
            aic: None,
            weight: None,
            draws_requested: 0,
            draws_with_values: 0,
            draw_failures: Vec::new(),
            outputs: Vec::new(),
            decision: None,
        })
    }

    /// Whether the plan can answer, as a reason it cannot.
    fn target_refusal(
        &self,
        package: &ModelPackage,
        plan: &ExecutableModelPlan,
        notes: &mut Vec<String>,
    ) -> Option<String> {
        match &self.question {
            Question::Metric(target) => match target.check(package, plan) {
                Ok(declared) => {
                    if !declared {
                        notes.push(format!(
                            "the model declares no unit for `{}`; the target's `{}` is taken on \
                             trust",
                            target.spec.endpoint, target.spec.unit
                        ));
                    }
                    None
                }
                Err(error) => Some(error.to_string()),
            },
            Question::Mie { request, .. } => {
                if !plan.group_chain.is_empty() || plan.population_mixture.is_some() {
                    return Some(
                        "a bioequivalence target is defined for single-level and occasion-level \
                         plans of one class"
                            .into(),
                    );
                }
                if matches!(request.target, SimulationTarget::Population { .. })
                    && (plan.occasion_block.is_some() || plan.period_block.is_some())
                    && request.iov_pairing.is_none()
                {
                    return Some(
                        "the plan has occasion-level effects and the bioequivalence request's \
                         population target declares no iov_pairing"
                            .into(),
                    );
                }
                validate_roles(request, plan, &self.population)
                    .err()
                    .map(|error| error.to_string())
            }
        }
    }

    fn judge(&self, index: usize) -> Result<Judged> {
        let request = self.inputs.request;
        let candidate = &self.inputs.candidates[index];
        let mut report = self.blank(index)?;
        let mut members = Vec::new();
        let mut qualified = true;
        let fit = candidate
            .fit
            .as_ref()
            .ok_or_else(|| invalid(format!("candidate `{}` has no fit", report.id)))?;
        let own;
        let population = match &candidate.events {
            Some(events) => {
                own = compile_event_document(events)?;
                &own
            }
            None => &self.population,
        };
        report.objective_name = Some(fit.objective_name());
        report.objective = Some(fit.objective());
        let mut why = Vec::new();
        if !fit.converged() {
            why.push("the fit did not converge".to_string());
        }
        why.extend(
            fit.boundary_diagnostics()
                .iter()
                .map(|line| format!("the fit reports: {line}")),
        );
        if let Some(audit) = fit.conditional_hessian_audit() {
            if !audit.flagged.is_empty() {
                why.push(format!(
                    "{} Laplace blocks are nearly singular against their prior",
                    audit.flagged.len()
                ));
            }
        }
        if !fit.objective().is_finite() {
            why.push("the fit's objective is not finite".into());
        }
        if let Some(record) = fit.group_lasso() {
            why.push(mantra_fit::group_lasso::penalized_refusal(
                &record.objective,
                "model averaging",
            ));
        }
        let fitted = fitted_package(&candidate.package, fit);
        match mantra_fit::compile_with_held(&fitted, fit.held(), population) {
            Err(error) => why.push(error.to_string()),
            Ok(plan) => {
                why.extend(self.target_refusal(&fitted, &plan, &mut report.notes));
                if matches!(request.weights, WeightSpec::AicRelative) {
                    self.criterion(index, fit, &fitted, &mut report, &mut why);
                }
                match request.parameter_uncertainty {
                    ParameterUncertainty::None => members.push(EnsembleMember {
                        source_draw: 0,
                        natural_values: None,
                        plan: Ok(plan),
                    }),
                    ParameterUncertainty::Recorded { allow_unqualified } => {
                        match UncertaintyEnsemble::from_fit(
                            &candidate.package,
                            fit,
                            population,
                            UncertaintySource::Recorded,
                            allow_unqualified,
                        ) {
                            Ok(ensemble) => {
                                qualified = ensemble.provenance.qualified;
                                if !qualified {
                                    report.notes.push(
                                        "its uncertainty report is not qualified and was allowed"
                                            .into(),
                                    );
                                }
                                members = ensemble.members;
                            }
                            Err(error) => why.push(error.to_string()),
                        }
                    }
                }
            }
        }
        report.ineligible_because = why;
        report.draws_requested = members.len();
        Ok(Judged {
            report,
            members,
            qualified,
        })
    }

    /// The candidate's AIC, or why it has none on these events.
    fn criterion(
        &self,
        index: usize,
        fit: &AnyFitResult,
        fitted: &ModelPackage,
        report: &mut CandidateReport,
        why: &mut Vec<String>,
    ) {
        if let Some(reason) = refusal(fit) {
            why.push(reason);
            return;
        }
        match estimated_coordinates(&self.inputs.candidates[index].package, fit.held()) {
            Ok(names) => report.estimated_coordinates = names,
            Err(reason) => {
                why.push(reason);
                return;
            }
        }
        // The objective of the fitted point on these records: a fit of another data cut, or
        // under another evaluation policy, does not give it back.
        let spec = FitSpec {
            max_iterations: 0,
            starts: Vec::new(),
            held: fit.held().cloned(),
            ..self.inputs.request.candidates[index].refit.clone()
        };
        match fit_model(fitted, &spec, &self.population, self.inputs.policy, None) {
            Ok(again) => {
                let (value, reported) = (again.result.objective(), fit.objective());
                report.objective_on_events = Some(value);
                if again.result.objective_name() != fit.objective_name() {
                    why.push(format!(
                        "the fit minimized {}, and the criterion is defined here for {}",
                        fit.objective_name(),
                        again.result.objective_name()
                    ));
                } else if (value - reported).abs() > OBJECTIVE_TOLERANCE * reported.abs().max(1.0) {
                    why.push(format!(
                        "its objective on these events is {value}, not the fit's {reported}: it \
                         was fitted to other records or under another policy"
                    ));
                } else {
                    report.aic = Some(aic(reported, report.estimated_coordinates.len()));
                }
            }
            Err(reason) => why.push(format!(
                "its objective has no value on these events: {reason}"
            )),
        }
    }

    /// The candidate's own answers and distribution, filled into its report.
    fn answer(&self, judged: &mut Judged) -> Result<Vec<Vec<f64>>> {
        let request = self.inputs.request;
        let answers = self.question.answers(
            &judged.members,
            &judged.report.id,
            request.seed,
            0,
            self.inputs.policy,
        )?;
        let values = usable(
            &answers,
            request.combination,
            &mut judged.report.draw_failures,
        );
        judged.report.draws_with_values = values.iter().map(|(count, _)| *count).min().unwrap_or(0);
        let failed = judged.report.draws_requested - judged.report.draws_with_values;
        let allowed =
            request.failures.max_failed_draw_fraction * judged.report.draws_requested as f64;
        if judged.report.draws_with_values == 0 || failed as f64 > allowed {
            judged.report.ineligible_because.push(format!(
                "{failed} of {} parameter draws have no value, above the declared fraction {}",
                judged.report.draws_requested, request.failures.max_failed_draw_fraction
            ));
            return Ok(Vec::new());
        }
        let values: Vec<Vec<f64>> = values.into_iter().map(|(_, values)| values).collect();
        judged.report.outputs = values
            .iter()
            .map(|values| {
                combine(
                    &[Component {
                        weight: 1.0,
                        values,
                    }],
                    request.interval_level,
                )
            })
            .collect();
        Ok(values)
    }
}

/// Each output's usable draws and the values the declared combination reads of them.
fn usable(
    answers: &[DrawAnswer],
    combination: Combination,
    failures: &mut Vec<String>,
) -> Vec<(usize, Vec<f64>)> {
    let outputs = answers.first().map_or(0, |a| a.statistics.len());
    let mut out = vec![(0, Vec::new()); outputs];
    for (draw, answer) in answers.iter().enumerate() {
        for (s, statistic) in answer.statistics.iter().enumerate() {
            let found: std::result::Result<&[f64], &str> = match combination {
                Combination::StatisticDistribution => statistic
                    .as_ref()
                    .map(std::slice::from_ref)
                    .map_err(String::as_str),
                Combination::SubjectDistribution if answer.subjects[s].is_empty() => {
                    Err(statistic.as_ref().err().map_or("no value", String::as_str))
                }
                Combination::SubjectDistribution => Ok(&answer.subjects[s]),
            };
            match found {
                Ok(values) => {
                    out[s].0 += 1;
                    out[s].1.extend_from_slice(values);
                }
                Err(reason) if failures.len() < 10 => {
                    failures.push(format!("draw {draw}, output {s}: {reason}"));
                }
                Err(_) => {}
            }
        }
    }
    out
}

/// One mixture per output of the models' `values` (`[model][output]`) under `weights`.
fn mixtures<'v>(
    weights: &[f64],
    values: &'v [Vec<Vec<f64>>],
    outputs: usize,
) -> Vec<Vec<Component<'v>>> {
    (0..outputs)
        .map(|s| {
            weights
                .iter()
                .zip(values)
                .filter(|(weight, _)| **weight > 0.0)
                .map(|(weight, model)| Component {
                    weight: *weight,
                    values: &model[s],
                })
                .collect()
        })
        .collect()
}

fn word(decision: &DecisionReport) -> String {
    match (decision.verdict, &decision.scenario) {
        (DecisionVerdict::Met, Some(scenario)) => scenario.clone(),
        (DecisionVerdict::Met, None) => "met".into(),
        (DecisionVerdict::NotMet, _) => "not_met".into(),
        (DecisionVerdict::Indeterminate, _) => "indeterminate".into(),
    }
}

fn question<'a>(inputs: &Inputs<'a>) -> Result<Question<'a>> {
    match (&inputs.request.target, inputs.target) {
        (TargetSpec::DerivedMetric(spec), Resolved::DerivedMetric { template }) => {
            Ok(Question::Metric(Target::new(spec, template)?))
        }
        (
            TargetSpec::MieBioequivalence { .. },
            Resolved::MieBioequivalence { request, template },
        ) => {
            request.validate()?;
            Ok(Question::Mie {
                scenarios: counterfactuals(template, request)?,
                request,
            })
        }
        _ => Err(invalid("the resolved target is not the request's")),
    }
}

/// The report with its candidates judged and nothing combined: what `--dry-run` prints.
pub fn inspect(inputs: &Inputs<'_>) -> Result<ModelAveragingReport> {
    prepare(inputs).map(|(report, _, _)| report)
}

fn prepare<'a>(inputs: &'a Inputs<'a>) -> Result<(ModelAveragingReport, Shared<'a>, Vec<Judged>)> {
    let request = inputs.request;
    request.validate()?;
    if inputs.candidates.len() != request.candidates.len() {
        return Err(invalid("one set of files is needed per candidate"));
    }
    let mut seen: BTreeMap<String, &str> = BTreeMap::new();
    let mut shared_structure = Vec::new();
    for (candidate, spec) in inputs.candidates.iter().zip(&request.candidates) {
        if let Some(other) = seen.insert(structure_hash(&candidate.package)?, &spec.id) {
            shared_structure.push(format!("`{other}` and `{}` are the same model", spec.id));
        }
    }
    if request.duplicates == DuplicatePolicy::Refuse {
        if let Some(line) = shared_structure.first() {
            return Err(invalid(format!(
                "{line} apart from its numbers, which would double its weight; declare \
                 duplicates `separate_units` to keep both"
            )));
        }
    }
    let shared = Shared {
        inputs,
        question: question(inputs)?,
        population: compile_event_document(inputs.events)?,
    };
    let bootstrap = matches!(request.weights, WeightSpec::BootstrapSelection(_));
    let mut judged = Vec::new();
    for index in 0..inputs.candidates.len() {
        if bootstrap {
            let mut report = shared.blank(index)?;
            let candidate = &inputs.candidates[index];
            let held = request.candidates[index].refit.held.as_ref();
            match mantra_fit::compile_with_held(&candidate.package, held, &shared.population) {
                Ok(plan) => {
                    let refusal =
                        shared.target_refusal(&candidate.package, &plan, &mut report.notes);
                    report.ineligible_because.extend(refusal);
                }
                Err(error) => report.ineligible_because.push(error.to_string()),
            }
            match estimated_coordinates(&candidate.package, held) {
                Ok(names) => report.estimated_coordinates = names,
                Err(reason) => report.ineligible_because.push(reason),
            }
            judged.push(Judged {
                report,
                members: Vec::new(),
                qualified: true,
            });
        } else {
            judged.push(shared.judge(index)?);
        }
    }
    if !matches!(request.weights, WeightSpec::Fixed { .. }) {
        // One objective and one treatment of the records, or the values are not comparable.
        let class =
            |i: usize| likelihood_treatment_class(&inputs.candidates[i].package.scientific_model);
        for i in 1..judged.len() {
            let mut why = Vec::new();
            if judged[i].report.objective_name != judged[0].report.objective_name {
                why.push(format!(
                    "its objective {:?} is not `{}`'s {:?}",
                    judged[i].report.objective_name,
                    judged[0].report.id,
                    judged[0].report.objective_name
                ));
            }
            if class(i) != class(0) {
                why.push(format!(
                    "its likelihood treats the records as {}, `{}`'s as {}",
                    class(i),
                    judged[0].report.id,
                    class(0)
                ));
            }
            judged[i].report.ineligible_because.extend(why);
        }
    }
    let interval_meaning = match (&request.weights, request.parameter_uncertainty) {
        (WeightSpec::BootstrapSelection(_), _) => {
            "the spread over bootstrap samples of the selected model's answer: sampling, \
             estimation and selection together"
        }
        (_, ParameterUncertainty::None) => {
            "the models' disagreement at their estimates and held weights; no parameter \
             uncertainty and no uncertainty of the weights"
        }
        (_, ParameterUncertainty::Recorded { .. }) => {
            "parameter uncertainty and the models' disagreement, conditional on the weights: that \
             the weights were estimated from the same data is not in it"
        }
    };
    let report = ModelAveragingReport {
        schema_version: MODEL_AVERAGING_REPORT_SCHEMA.into(),
        non_claims: NON_CLAIMS.into(),
        request: request.clone(),
        status: ReportStatus::Incomplete,
        qualified: false,
        unqualified_because: shared_structure,
        events_digest: canonical_sha256(inputs.events).map_err(invalid)?,
        outputs: shared.question.outputs(),
        candidates: judged.iter().map(|j| j.report.clone()).collect(),
        interval_meaning: interval_meaning.into(),
        combined: None,
        sensitivity: Vec::new(),
        bootstrap: None,
        decision: None,
        streams: format!(
            "KeyedRng(seed, {STREAM_RUN}/<candidate>, draw or replicate, virtual/<j>, purpose); \
             bootstrap samples under {STREAM_RUN}/bootstrap"
        ),
    };
    Ok((report, shared, judged))
}

/// Runs the declared analysis.
pub fn average_models(inputs: &Inputs<'_>) -> Result<ModelAveragingReport> {
    let (report, shared, judged) = prepare(inputs)?;
    match &inputs.request.weights {
        WeightSpec::BootstrapSelection(spec) => bootstrap(report, &shared, judged, spec),
        WeightSpec::Fixed { .. } | WeightSpec::AicRelative => weighted(report, &shared, judged),
    }
}

fn weighted(
    mut report: ModelAveragingReport,
    shared: &Shared<'_>,
    mut judged: Vec<Judged>,
) -> Result<ModelAveragingReport> {
    let request = shared.inputs.request;
    let outputs = report.outputs.len();
    let mut values = Vec::with_capacity(judged.len());
    for one in &mut judged {
        values.push(if one.report.ineligible_because.is_empty() {
            shared.answer(one)?
        } else {
            Vec::new()
        });
    }
    // The declared weights over the whole set: a failed model keeps the weight it was given, and
    // an AIC pool with a model that has none has no weights.
    let declared: Option<Vec<f64>> = match &request.weights {
        WeightSpec::Fixed { weights, .. } => {
            Some(judged.iter().map(|j| weights[&j.report.id]).collect())
        }
        _ => judged
            .iter()
            .map(|j| j.report.aic)
            .collect::<Option<Vec<f64>>>()
            .map(|values| aic_weights(&values)),
    };
    for (i, one) in judged.iter_mut().enumerate() {
        one.report.weight = declared.as_ref().map(|weights| weights[i]);
        if !values[i].is_empty() {
            let alone = mixtures(&[1.0], &values[i..=i], outputs);
            one.report.decision = shared
                .question
                .decide(request, &report.outputs, &alone)
                .map(|decision| word(&decision));
        }
    }
    let failed: Vec<usize> = (0..judged.len())
        .filter(|i| values[*i].is_empty())
        .collect();
    let needed = |i: &usize| declared.as_ref().is_none_or(|weights| weights[*i] > 0.0);
    let missing: Vec<usize> = failed.iter().copied().filter(needed).collect();
    let mut removed = 0.0;
    let weights = if missing.is_empty() {
        declared
    } else {
        for i in &missing {
            report.unqualified_because.push(format!(
                "candidate `{}` has no result: {}",
                judged[*i].report.id,
                judged[*i].report.ineligible_because.join("; ")
            ));
        }
        match request.failures.failed_candidate {
            FailedCandidate::Incomplete => None,
            FailedCandidate::ExploratorySurvivors => {
                let survivors: Vec<usize> =
                    (0..judged.len()).filter(|i| !failed.contains(i)).collect();
                let mut kept = vec![0.0; judged.len()];
                match &declared {
                    Some(declared) => {
                        let total: f64 = survivors.iter().map(|i| declared[*i]).sum();
                        removed = 1.0 - total;
                        if total > 0.0 {
                            survivors
                                .iter()
                                .for_each(|i| kept[*i] = declared[*i] / total);
                        }
                    }
                    None => {
                        let aics: Vec<f64> = survivors
                            .iter()
                            .filter_map(|i| judged[*i].report.aic)
                            .collect();
                        report.unqualified_because.push(
                            "the weight a failed candidate would have had is not known".into(),
                        );
                        for (i, weight) in survivors.iter().zip(aic_weights(&aics)) {
                            kept[*i] = weight;
                        }
                    }
                }
                (kept.iter().sum::<f64>() > 0.0).then_some(kept)
            }
        }
    };
    for one in judged.iter().filter(|one| !one.qualified) {
        report.unqualified_because.push(format!(
            "candidate `{}`'s uncertainty report is not qualified",
            one.report.id
        ));
    }
    if let Some(weights) = weights {
        let at = |weights: &[f64]| -> (Vec<Combined>, Option<DecisionReport>) {
            let mixtures = mixtures(weights, &values, outputs);
            (
                mixtures
                    .iter()
                    .map(|components| combine(components, request.interval_level))
                    .collect(),
                shared.question.decide(request, &report.outputs, &mixtures),
            )
        };
        let (combined, decision) = at(&weights);
        for (rule, weights) in alternatives(&weights, &judged) {
            let (outputs, decision) = at(&weights);
            report.sensitivity.push(SensitivityReport {
                rule,
                weights,
                outputs,
                decision: decision.as_ref().map(word),
            });
        }
        report.status = if missing.is_empty() {
            ReportStatus::Complete
        } else {
            ReportStatus::ExploratorySurvivors
        };
        report.combined = Some(CombinedReport {
            combination: request.combination,
            weights,
            removed_weight: removed,
            outputs: combined,
        });
        report.decision = decision;
    }
    report.candidates = judged.into_iter().map(|one| one.report).collect();
    close(&mut report);
    Ok(report)
}

/// The weights of the sensitivity results, over the models `weights` gives any.
fn alternatives(weights: &[f64], judged: &[Judged]) -> Vec<(String, Vec<f64>)> {
    let live: Vec<usize> = (0..weights.len()).filter(|i| weights[*i] > 0.0).collect();
    if live.len() < 2 {
        return Vec::new();
    }
    let only = |i: usize| {
        let mut one = vec![0.0; weights.len()];
        one[i] = 1.0;
        one
    };
    // The first of the highest.
    let winner = live
        .iter()
        .copied()
        .reduce(|a, b| if weights[b] > weights[a] { b } else { a })
        .expect("two or more");
    let mut equal = vec![0.0; weights.len()];
    live.iter()
        .for_each(|i| equal[*i] = 1.0 / live.len() as f64);
    let mut out = vec![
        ("winner_only".into(), only(winner)),
        ("equal".into(), equal),
    ];
    for i in &live {
        let mut rest = weights.to_vec();
        rest[*i] = 0.0;
        let total: f64 = rest.iter().sum();
        rest.iter_mut().for_each(|w| *w /= total);
        out.push((format!("without:{}", judged[*i].report.id), rest));
    }
    out
}

/// A decision of a result that is not whole or not qualified is indeterminate by name.
fn close(report: &mut ModelAveragingReport) {
    report.qualified =
        report.status == ReportStatus::Complete && report.unqualified_because.is_empty();
    if let Some(decision) = report.decision.as_mut().filter(|_| !report.qualified) {
        decision.reason = format!(
            "the result is not qualified ({}); the rule read: {}",
            report.unqualified_because.join("; "),
            decision.reason
        );
        decision.verdict = DecisionVerdict::Indeterminate;
        decision.scenario = None;
    }
}

/// The sampling units of `events`: each stratum's units, each unit its subjects.
fn sampling_units(
    events: &CanonicalEventDocument,
    spec: &BootstrapSpec,
) -> Result<BTreeMap<Vec<String>, Vec<Vec<String>>>> {
    let mut subjects: Vec<String> = Vec::new();
    let mut covariates: BTreeMap<(String, String), String> = BTreeMap::new();
    for record in &events.records {
        if subjects.last() != Some(&record.subject.0) && !subjects.contains(&record.subject.0) {
            subjects.push(record.subject.0.clone());
        }
        if let EventKind::CovariateValue {
            covariate,
            value: Some(value),
            ..
        } = &record.event
        {
            let value = serde_json::to_string(value)
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            covariates.insert((record.subject.0.clone(), covariate.clone()), value);
        }
    }
    subjects.sort();
    let of = |subject: &String, covariate: &String| {
        covariates
            .get(&(subject.clone(), covariate.clone()))
            .cloned()
            .ok_or_else(|| invalid(format!("subject {subject} has no value of `{covariate}`")))
    };
    let mut strata: BTreeMap<Vec<String>, BTreeMap<String, Vec<String>>> = BTreeMap::new();
    let mut place: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for subject in &subjects {
        let stratum = spec
            .strata
            .iter()
            .map(|covariate| of(subject, covariate))
            .collect::<Result<Vec<_>>>()?;
        let unit = match &spec.unit {
            ResamplingUnit::Subject => subject.clone(),
            ResamplingUnit::Cluster { covariate } => of(subject, covariate)?,
        };
        if place
            .insert(unit.clone(), stratum.clone())
            .is_some_and(|other| other != stratum)
        {
            return Err(invalid(format!(
                "cluster {unit} has subjects in two strata, so its draws belong to neither"
            )));
        }
        strata
            .entry(stratum)
            .or_default()
            .entry(unit)
            .or_default()
            .push(subject.clone());
    }
    if place.len() < 2 {
        return Err(invalid("a bootstrap needs at least two sampling units"));
    }
    Ok(strata
        .into_iter()
        .map(|(stratum, units)| (stratum, units.into_values().collect()))
        .collect())
}

/// Bootstrap sample `replicate`: each stratum's units drawn with replacement to its own size.
fn sample(
    events: &CanonicalEventDocument,
    units: &BTreeMap<Vec<String>, Vec<Vec<String>>>,
    seed: u64,
    replicate: usize,
) -> Result<CanonicalEventDocument> {
    let mut draws = Vec::new();
    for (stratum, members) in units {
        let seed = stream_seed(
            seed,
            "bootstrap",
            replicate,
            &format!("averaging/bootstrap/{}", stratum.join("|")),
        );
        for index in bootstrap_indices(members.len(), seed, members.len()) {
            for subject in &members[index] {
                draws.push((subject.clone(), format!("b{:05}", draws.len())));
            }
        }
    }
    resample_subjects(events, &draws)
}

fn replicate(
    shared: &Shared<'_>,
    spec: &BootstrapSpec,
    starts: &[ModelPackage],
    coordinates: &[usize],
    units: &BTreeMap<Vec<String>, Vec<Vec<String>>>,
    index: usize,
) -> ReplicateReport {
    let request = shared.inputs.request;
    let policy = shared.inputs.policy;
    let mut out = ReplicateReport {
        replicate: index,
        fits: Vec::new(),
        selected: None,
        outputs: Vec::new(),
        subjects: Vec::new(),
        failure: None,
    };
    let data = sample(shared.inputs.events, units, request.seed, index)
        .and_then(|document| Ok((event_counts(&document), compile_event_document(&document)?)));
    let (counts, data) = match data {
        Ok(found) => found,
        Err(error) => {
            out.failure = Some(error.to_string());
            return out;
        }
    };
    let mut best: Option<(f64, usize, usize, AnyFitResult)> = None;
    let mut names = std::collections::BTreeSet::new();
    for (i, candidate) in request.candidates.iter().enumerate() {
        let fitted = fit_model(&starts[i], &candidate.refit, &data, policy, None);
        let mut record = RefitReport {
            id: candidate.id.clone(),
            converged: false,
            objective: None,
            criterion: None,
            failure: None,
        };
        match fitted {
            Ok(fitted) => {
                let objective = fitted.result.objective();
                record.converged = fitted.result.converged();
                record.objective = Some(objective);
                record.failure = refusal(&fitted.result);
                let value = match spec.criterion {
                    Criterion::Aic => Ok(aic(objective, coordinates[i])),
                    Criterion::BicSubjects => bic(
                        objective,
                        coordinates[i],
                        counts.with_observations.len() as u64,
                    ),
                };
                match value {
                    Ok(value) if record.converged && record.failure.is_none() => {
                        record.criterion = Some(value);
                        names.insert(fitted.result.objective_name());
                        let better = best
                            .as_ref()
                            .is_none_or(|(v, k, _, _)| (value, coordinates[i]) < (*v, *k));
                        if better {
                            best = Some((value, coordinates[i], i, fitted.result));
                        }
                    }
                    Ok(_) => {}
                    Err(reason) => record.failure = Some(reason),
                }
            }
            Err(reason) => record.failure = Some(reason),
        }
        out.fits.push(record);
    }
    let lost: Vec<&str> = out
        .fits
        .iter()
        .filter(|fit| fit.criterion.is_none())
        .map(|fit| fit.id.as_str())
        .collect();
    if names.len() > 1 {
        out.failure = Some(format!(
            "the refits minimized different objectives: {names:?}"
        ));
        return out;
    }
    if !lost.is_empty() && spec.failed_fit == FailedFitPolicy::FailReplicate {
        out.failure = Some(format!("no converged fit of {}", lost.join(", ")));
        return out;
    }
    let Some((_, _, chosen, fit)) = best else {
        out.failure = Some("no candidate converged".into());
        return out;
    };
    let id = &request.candidates[chosen].id;
    out.selected = Some(id.clone());
    let answer =
        mantra_fit::compile_with_held(&fitted_package(&starts[chosen], &fit), fit.held(), &data)
            .and_then(|plan| {
                let member = EnsembleMember {
                    source_draw: index,
                    natural_values: None,
                    plan: Ok(plan),
                };
                shared
                    .question
                    .answers(&[member], id, request.seed, index, policy)
            });
    match answer {
        Ok(mut answers) => {
            let answer = answers.remove(0);
            match answer
                .statistics
                .into_iter()
                .collect::<std::result::Result<Vec<_>, _>>()
            {
                Ok(values) => out.outputs = values,
                Err(reason) => out.failure = Some(reason),
            }
            if request.combination == Combination::SubjectDistribution && out.failure.is_none() {
                out.subjects = answer.subjects;
            }
        }
        Err(error) => out.failure = Some(error.to_string()),
    }
    out
}

fn bootstrap(
    mut report: ModelAveragingReport,
    shared: &Shared<'_>,
    mut judged: Vec<Judged>,
    spec: &BootstrapSpec,
) -> Result<ModelAveragingReport> {
    let inputs = shared.inputs;
    let request = inputs.request;
    let refused: Vec<String> = judged
        .iter()
        .filter(|one| !one.report.ineligible_because.is_empty())
        .map(|one| {
            format!(
                "candidate `{}` cannot be part of the selection: {}",
                one.report.id,
                one.report.ineligible_because.join("; ")
            )
        })
        .collect();
    if !refused.is_empty() {
        report.unqualified_because.extend(refused);
        close(&mut report);
        return Ok(report);
    }
    let units = sampling_units(inputs.events, spec)?;
    // A refit starts from the original fit's estimates where there is one.
    let starts: Vec<ModelPackage> = inputs
        .candidates
        .iter()
        .map(|candidate| match &candidate.fit {
            Some(fit) => fitted_package(&candidate.package, fit),
            None => candidate.package.clone(),
        })
        .collect();
    let coordinates: Vec<usize> = judged
        .iter()
        .map(|one| one.report.estimated_coordinates.len())
        .collect();
    let outcomes: Vec<Result<ReplicateReport>> = mantra_exec::map_outer(
        Axis::Replicate,
        inputs.policy.num_threads,
        spec.replicates,
        |index| {
            if let Some(done) = inputs
                .checkpoint
                .and_then(|checkpoint| checkpoint.completed(&index.to_string()))
            {
                return Ok(done);
            }
            let outcome = replicate(shared, spec, &starts, &coordinates, &units, index);
            if let Some(checkpoint) = inputs.checkpoint {
                checkpoint.record(&outcome)?;
            }
            Ok(outcome)
        },
    )?;
    let replicates = outcomes.into_iter().collect::<Result<Vec<_>>>()?;
    let outputs = report.outputs.len();
    let usable: Vec<&ReplicateReport> = replicates.iter().filter(|r| r.failure.is_none()).collect();
    // The replicates by the model they selected: a mixture whose weights are the frequencies.
    let mut values: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); outputs]; judged.len()];
    let mut chosen = vec![0usize; judged.len()];
    for one in &usable {
        let model = request
            .candidates
            .iter()
            .position(|c| Some(&c.id) == one.selected.as_ref())
            .ok_or_else(|| invalid("a replicate names a model the request does not"))?;
        chosen[model] += 1;
        for (s, into) in values[model].iter_mut().enumerate() {
            match request.combination {
                Combination::StatisticDistribution => into.push(one.outputs[s]),
                Combination::SubjectDistribution => into.extend_from_slice(&one.subjects[s]),
            }
        }
    }
    let failed = replicates.len() - usable.len();
    let weights: Vec<f64> = chosen
        .iter()
        .map(|count| *count as f64 / usable.len().max(1) as f64)
        .collect();
    for ((one, weight), count) in judged.iter_mut().zip(&weights).zip(&chosen) {
        one.report.weight = Some(*weight);
        one.report.draws_requested = replicates.len();
        one.report.draws_with_values = *count;
    }
    let allowed = request.failures.max_failed_draw_fraction * replicates.len() as f64;
    if usable.is_empty() || failed as f64 > allowed {
        report.unqualified_because.push(format!(
            "{failed} of {} replicates have no value, above the declared fraction {}",
            replicates.len(),
            request.failures.max_failed_draw_fraction
        ));
    } else {
        let mixtures = mixtures(&weights, &values, outputs);
        report.status = ReportStatus::Complete;
        report.combined = Some(CombinedReport {
            combination: request.combination,
            weights: weights.clone(),
            removed_weight: 0.0,
            outputs: mixtures
                .iter()
                .map(|components| combine(components, request.interval_level))
                .collect(),
        });
        report.decision = shared.question.decide(request, &report.outputs, &mixtures);
    }
    report.bootstrap = Some(BootstrapReport {
        replicates_requested: replicates.len(),
        replicates_with_values: usable.len(),
        units: units.values().map(Vec::len).sum(),
        replicates,
    });
    report.candidates = judged.into_iter().map(|one| one.report).collect();
    close(&mut report);
    Ok(report)
}
