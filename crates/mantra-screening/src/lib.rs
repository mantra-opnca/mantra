//! Population-aware geometric model screening (issue #50): a typed evidence orchestrator over
//! ordinary compiled model packages. A screening request enumerates a bounded compositional model
//! space from a base package through the typed authoring vocabulary (issue #59) and model
//! composition (issue #34), keeps every candidate and failure, evaluates each candidate through
//! named evidence stages, and decides by a versioned policy whose inputs, thresholds and
//! calculations are all in the report. Maturity in v1 is `research_fixture`.
//!
//! The stages are executed per candidate in the order a fit allows: feasibility, local geometry
//! at the initial point, the fit, population geometry at the fitted point, uncertainty and the
//! predictive protocol; every record names its evaluation point.

pub mod candidates;
pub mod catalog;
pub mod covariate_score;
pub mod failure;
pub mod intended_use;
pub mod nesting;
pub mod policy;
pub mod project;
pub mod report;
pub mod request;
pub mod resume;
pub mod separation;
pub mod stages;

pub use candidates::{
    candidate_id_of_hash, enumerate, AxisArity, CandidateGraph, CandidateNode, ConstraintViolation,
    Derivation, DuplicateClass, GraphCounts, Materialization, ResourceEstimate,
    CANDIDATE_GRAPH_SCHEMA,
};
pub use catalog::{
    Catalog, CatalogAxis, CompatibilityRule, Mechanism, RuleKind, BASE_MECHANISM, CATALOG_V1_ID,
    CATALOG_V2_ID, SCREENING_CATALOG_SCHEMA,
};
pub use failure::{FailureClass, FailureRecord, Stage};
pub use intended_use::{
    IntendedUseDeclaration, IntendedUseReport, IntendedUseSummary, IntendedUseValue,
    RetainedEnvelope,
};
pub use nesting::{derivation_nested, nestings};
pub use policy::{
    decide, decide_all, decide_condition_eigenvalue_only, decide_objective_only, CandidateEvidence,
    Classification, DecisionOutcome, Decisions, IndeterminacyReason, Ledger, NestedPair,
    NestedRole, PolicyDecision, PolicyGate, UncertaintyDisqualifier,
};
pub use report::{
    CandidateRecord, CandidateStages, CatalogStamp, Denominators, Provenance, ScreeningReport,
    SCREENING_REPORT_SCHEMA,
};
pub use request::{
    Axis, BaseDeclaration, BaselinePolicy, CatalogReference, CompositionPin, Constraint, Construct,
    DataBindingIdentity, DataSupport, EquivalenceClass, ExtensionEquivalence, FitRequest,
    HeldOutSpec, LocalGeometrySpec, Maturity, MultistartSpec, NpdeSpec, ObjectiveSpec,
    OccasionInner, OccasionObjectiveSpec, PolicyLevers, PolicyPreset, PolicySpec,
    PopulationGeometrySpec, PopulationPoint, PredictiveProtocol, Proposal, Proposals,
    ReferenceChoice, ResourceLimits, RuntimeReference, ScreeningRequest, SearchPlan, SeparationLaw,
    StabilityArmRule, StabilitySpec, ThinningSpec, POLICY_ID, SCREENING_REQUEST_SCHEMA,
};
pub use resume::Checkpoint;
pub use separation::{PairSeparation, SeparationDeclaration, SEPARATION_NAME};
pub use stages::stability::{
    any_transition, apply_stability, arm_is_counted, arms_with_unconverged_refits,
    arms_without_leader, fold_refits_converged, multistart_arm_value, thinning_refits_converged,
    ArmDeclaration, StabilityArm as Arm, StartOutcome, Transition,
};
pub use stages::{StageRecord, StageStatus};

use std::collections::BTreeMap;

use mantra_data::{CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::diagnostics::PopulationDiagnostics;
use mantra_exec::{map_outer, Axis as ExecAxis};
use mantra_fit::FitResult;
use mantra_jobs::JobState;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_project::comparison::{
    check_values, commensurability, compare_loaded, event_counts, parameter_estimates,
    Candidate as ComparisonCandidate, Gate as ComparisonGate, Loaded, LoadedFit, Standing,
};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::stages::feasibility::compile_against;
use crate::stages::objective::{fold_assignment, FitSettings};
use crate::stages::stability::{thinned_population, StabilityArm};

/// Enumerates the canonical candidate graph of `request` over the base package, with its
/// compilation outcomes, duplicate classes and resource estimate, fitting nothing.
pub fn dry_run(base: &[u8], request: &ScreeningRequest) -> Result<CandidateGraph> {
    enumerate(base, request, &Catalog::for_reference(&request.catalog)?)
}

/// Controls of a run that are not analysis requests: where to checkpoint, and a budget.
#[derive(Debug, Default)]
pub struct Runtime {
    pub checkpoint: Option<Checkpoint>,
    /// Evaluate this many candidates (in canonical order), checkpoint them, and stop with an
    /// error naming the count; a later run resumes from the checkpoints. No report is written.
    pub stop_after_candidates: Option<usize>,
    /// The order the evaluation set is handed to the workers in. Scheduling is runtime policy:
    /// no identity, seed, evidence or decision depends on it, which `Schedule::Reversed` lets a
    /// test hold.
    pub schedule: Schedule,
}

/// The order a run hands its evaluation set to the execution layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Schedule {
    /// Canonical candidate order.
    #[default]
    Canonical,
    /// Reverse canonical order.
    Reversed,
}

/// A screening's report and the artifacts a bundle carries beside it, by published path.
pub struct Screened {
    pub report: ScreeningReport,
    pub artifacts: BTreeMap<String, Vec<u8>>,
}

/// One candidate's evaluation, whole: what a checkpoint stores and the report is assembled from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateEvaluation {
    pub record: CandidateRecord,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<FitResult>,
    /// The occasion-aware fit of a candidate with an occasion-level block, in place of `fit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion_fit: Option<mantra_fit::occasion_fit::OccasionFitResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_package: Option<ModelPackage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_model_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<PopulationDiagnostics>,
}

impl CandidateEvaluation {
    /// The candidate's fit, whichever fitter wrote it.
    pub fn fit_record(&self) -> Option<mantra_project::comparison::FitRecord> {
        self.fit
            .clone()
            .map(Into::into)
            .or_else(|| self.occasion_fit.clone().map(Into::into))
    }

    pub fn is_fitted(&self) -> bool {
        self.fit.is_some() || self.occasion_fit.is_some()
    }
}

/// Runs a screening request over the base package and the data.
pub fn screen(
    base: &[u8],
    events: &CanonicalEventDocument,
    population: &SegmentedPopulation,
    request: &ScreeningRequest,
    policy: &RuntimePolicy,
    runtime: &Runtime,
) -> Result<Screened> {
    let catalog = Catalog::for_reference(&request.catalog)?;
    request.validate(&catalog)?;
    let event_fingerprint = mantra_data::semantic_fingerprint(events)?;
    if event_fingerprint != request.base.data_binding.event_fingerprint {
        return Err(MantraError::Validation(format!(
            "the events fingerprint is {event_fingerprint}; the request pins {}",
            request.base.data_binding.event_fingerprint
        )));
    }
    let request_hash = request.hash()?;
    let graph = enumerate(base, request, &catalog)?;
    let compiled: Vec<usize> = (0..graph.nodes.len())
        .filter(|i| graph.nodes[*i].compiled())
        .collect();
    if let Some(limit) = request
        .runtime
        .as_ref()
        .and_then(|r| r.limits.max_fitted_candidates)
    {
        if compiled.len() > limit {
            return Err(MantraError::Validation(format!(
                "{} candidates compile; the request's limit on fitted candidates is {limit}",
                compiled.len()
            )));
        }
    }
    let config = request
        .objective
        .fit
        .config(request.objective.marginal_approximation);
    let occasion_config = request
        .objective
        .occasion
        .as_ref()
        .map(|o| o.config(config.clone()));
    let settings = FitSettings {
        optimizer: request.objective.optimizer,
        config: &config,
        approximation: request.objective.marginal_approximation,
        uncertainty: &request.objective.uncertainty,
        held_out: &request.predictive.held_out,
        npde: &request.predictive.in_sample_npde,
        occasion: occasion_config.as_ref(),
        occasion_uncertainty: request.objective.occasion.as_ref().map(|o| &o.uncertainty),
        record_parameter_intervals: request.policy.extension_equivalence.is_some(),
    };
    let assignment = fold_assignment(
        population,
        request.predictive.held_out.folds,
        request.predictive.held_out.seed,
        &event_fingerprint,
    );
    let thinned = match &request.stability.time_window_thinning {
        Some(spec) => Some(thinned_population(events, spec, &event_fingerprint)?),
        None => None,
    };
    let proposals_of = |node: &CandidateNode| -> Vec<(Axis, Proposal)> {
        let mut seen = std::collections::BTreeSet::new();
        let mut out = Vec::new();
        for derivation in &node.derivations {
            for (axis, id) in &derivation.axes {
                if seen.insert((*axis, id.clone())) {
                    if let Some(p) = request.proposals.find(*axis, id) {
                        out.push((*axis, p.clone()));
                    }
                }
            }
        }
        out
    };

    // Phase A: feasibility, serially, for every compiled candidate; then the evaluation set.
    struct Prepared {
        index: usize,
        package: ModelPackage,
        plan: Option<ExecutableModelPlan>,
        feasibility: StageRecord<stages::feasibility::FeasibilityOutput>,
    }
    let mut prepared: Vec<Prepared> = Vec::with_capacity(compiled.len());
    for &index in &compiled {
        let node = &graph.nodes[index];
        let package: ModelPackage = serde_json::from_slice(&node.bytes)
            .map_err(|e| MantraError::Serialization(e.to_string()))?;
        let (plan, feasibility) = match compile_against(&package, population) {
            Ok(plan) => {
                let record = stages::feasibility::run(
                    &node.candidate_id,
                    &plan,
                    &package,
                    events,
                    population,
                    &proposals_of(node),
                    catalog.version,
                    request.objective.occasion.is_some(),
                );
                (Some(plan), record)
            }
            Err(error) => (
                None,
                StageRecord::failed(
                    &node.candidate_id,
                    Stage::Feasibility,
                    FailureClass::CompileRejection,
                    stages::feasibility::OPERATOR,
                    "binding_failed",
                    error.to_string(),
                    None,
                ),
            ),
        };
        prepared.push(Prepared {
            index,
            package,
            plan,
            feasibility,
        });
    }
    let beam = match request.search {
        SearchPlan::Bounded { beam, .. } => beam,
        SearchPlan::Cartesian => None,
    };
    let mut feasible_seen = 0usize;
    let mut evaluate: Vec<bool> = Vec::with_capacity(prepared.len());
    let mut pruned: Vec<bool> = Vec::with_capacity(prepared.len());
    for p in &prepared {
        let feasible = p.feasibility.is_completed() && p.plan.is_some();
        let within_beam = beam.is_none_or(|b| feasible_seen < b);
        if feasible {
            feasible_seen += 1;
        }
        evaluate.push(feasible && within_beam);
        pruned.push(feasible && !within_beam);
    }

    // Phase B: the evaluation set, each candidate on its own worker, results in canonical order.
    let to_evaluate: Vec<usize> = (0..prepared.len()).filter(|i| evaluate[*i]).collect();
    let budget = runtime
        .stop_after_candidates
        .map_or(to_evaluate.len(), |k| k.min(to_evaluate.len()));
    let mut reused = Vec::new();
    let mut fresh = Vec::new();
    let mut work: Vec<&Prepared> = to_evaluate[..budget]
        .iter()
        .map(|i| &prepared[*i])
        .collect();
    if runtime.schedule == Schedule::Reversed {
        work.reverse();
    }
    let failed_candidates = mantra_exec::progress::counter(
        mantra_exec::progress::Unit::FailedCandidate,
        Some(work.len()),
    );
    let evaluations: Vec<Result<(CandidateEvaluation, bool)>> =
        map_outer(ExecAxis::Candidate, policy.num_threads, work.len(), |k| {
            let p = work[k];
            let node = &graph.nodes[p.index];
            if let Some(checkpoint) = &runtime.checkpoint {
                if let Some(stored) = checkpoint.load::<CandidateEvaluation>(&node.candidate_id)? {
                    return Ok((stored, true));
                }
            }
            let plan = p.plan.as_ref().expect("an evaluated candidate has a plan");
            let evaluation = evaluate_candidate(
                node,
                &p.package,
                plan,
                p.feasibility.clone(),
                events,
                population,
                thinned.as_ref(),
                request,
                policy,
                &settings,
                &assignment,
                &event_fingerprint,
            );
            if let Some(checkpoint) = &runtime.checkpoint {
                checkpoint.store(&node.candidate_id, &evaluation)?;
            }
            if evaluation.record.has_failure() {
                failed_candidates.tick();
            }
            Ok((evaluation, false))
        })?;
    let mut by_index: BTreeMap<usize, CandidateEvaluation> = BTreeMap::new();
    for (k, outcome) in evaluations.into_iter().enumerate() {
        let (evaluation, was_reused) = outcome?;
        let id = evaluation.record.candidate_id.clone();
        if was_reused {
            reused.push(id);
        } else {
            fresh.push(id);
        }
        by_index.insert(work[k].index, evaluation);
    }
    if let Some(checkpoint) = &runtime.checkpoint {
        checkpoint.note_reuse(&reused, &fresh)?;
        if !reused.is_empty() {
            eprintln!(
                "mantra screen-models: resumed {} candidate(s) from {}",
                reused.len(),
                checkpoint.dir().display()
            );
        }
    }
    if budget < to_evaluate.len() {
        return Err(MantraError::Validation(format!(
            "stopped after {budget} of {} candidates as requested; the checkpoints are written \
             and a later run resumes from them",
            to_evaluate.len()
        )));
    }

    // Phase C: the ledger in canonical order, the comparison, the separations.
    let mut ledger: Vec<CandidateRecord> = Vec::with_capacity(graph.nodes.len());
    let mut evaluations: BTreeMap<String, CandidateEvaluation> = BTreeMap::new();
    let mut prepared_by_index: BTreeMap<usize, usize> = BTreeMap::new();
    for (k, p) in prepared.iter().enumerate() {
        prepared_by_index.insert(p.index, k);
    }
    for (index, node) in graph.nodes.iter().enumerate() {
        if let Some(evaluation) = by_index.remove(&index) {
            let record = evaluation.record.clone();
            evaluations.insert(record.candidate_id.clone(), evaluation);
            ledger.push(record);
            continue;
        }
        let (feasibility, reason) = match prepared_by_index.get(&index) {
            Some(&k) => {
                let p = &prepared[k];
                let reason = if pruned[k] {
                    "beam_pruned"
                } else if p.feasibility.status == StageStatus::Unsupported {
                    "unsupported"
                } else {
                    "feasibility_failed"
                };
                (p.feasibility.clone(), reason)
            }
            None => (
                StageRecord::not_run(node.materialization.word()),
                node.materialization.word(),
            ),
        };
        ledger.push(unevaluated_record(node, feasibility, reason, request));
    }

    let objective_name = evaluations
        .values()
        .find_map(|e| {
            e.record
                .stages
                .objective
                .output
                .as_ref()
                .map(|o| o.fit.objective_name.clone())
        })
        .unwrap_or_else(|| {
            request
                .objective
                .marginal_approximation
                .objective_name()
                .to_string()
        });

    let reference = match &request.policy.reference {
        ReferenceChoice::Base => graph.base_node().map(|n| n.candidate_id.clone()),
        ReferenceChoice::Candidate { axes } => {
            graph.node_for_tuple(axes).map(|n| n.candidate_id.clone())
        }
    };
    let (comparison, comparison_unavailable) = match &reference {
        None => (
            None,
            Some("reference_not_enumerated: the policy's reference is not a candidate".into()),
        ),
        Some(reference) => {
            let fitted_reference = evaluations
                .get(reference)
                .is_some_and(CandidateEvaluation::is_fitted);
            if !fitted_reference {
                (
                    None,
                    Some(format!(
                        "reference_not_fitted: the reference {reference} has no fit to compare \
                         with"
                    )),
                )
            } else {
                let mut loaded: Vec<Loaded> = Vec::new();
                let order = std::iter::once(reference.clone()).chain(
                    ledger
                        .iter()
                        .filter(|r| r.candidate_id != *reference && r.compiled_node())
                        .map(|r| r.candidate_id.clone()),
                );
                for id in order {
                    let record = ledger.iter().find(|r| r.candidate_id == id).unwrap();
                    loaded.push(loaded_of(
                        record,
                        evaluations.get(&id),
                        &graph,
                        events,
                        policy,
                        &config,
                        &event_fingerprint,
                    ));
                }
                let body = compare_loaded(reference, &loaded);
                if body.is_ok() {
                    // The same algorithm, per candidate: the ranking-gated rules that fail.
                    let values: Vec<_> = loaded
                        .iter()
                        .map(|l| {
                            l.fit.as_ref().map(|fit| {
                                let counts = event_counts(&fit.events);
                                let estimates = parameter_estimates(fit);
                                check_values(fit, &counts, &estimates)
                            })
                        })
                        .collect();
                    if let Some(Some(reference_values)) = values.first() {
                        for (l, candidate_values) in loaded.iter().zip(&values) {
                            let Some(candidate_values) = candidate_values else {
                                continue;
                            };
                            let mismatches: Vec<String> =
                                commensurability(reference_values, candidate_values)
                                    .into_iter()
                                    .filter(|(rule, _, _)| {
                                        rule.gates().contains(&ComparisonGate::Ranking)
                                    })
                                    .map(|(rule, _, _)| rule.word().to_string())
                                    .collect();
                            if let Some(record) = ledger
                                .iter_mut()
                                .find(|r| r.candidate_id == l.candidate.attempt_id)
                            {
                                if let Some(output) = record.stages.objective.output.as_mut() {
                                    output.ranking_mismatches = mismatches;
                                }
                            }
                        }
                    }
                }
                match body {
                    Ok(body) => (Some(body), None),
                    Err(error) => (None, Some(format!("comparison_failed: {error}"))),
                }
            }
        }
    };

    let fitted_ids: Vec<String> = ledger
        .iter()
        .filter(|r| {
            evaluations
                .get(&r.candidate_id)
                .is_some_and(CandidateEvaluation::is_fitted)
        })
        .map(|r| r.candidate_id.clone())
        .collect();
    let mut fitted_plans: BTreeMap<String, ExecutableModelPlan> = BTreeMap::new();
    for id in &fitted_ids {
        let package = evaluations[id]
            .fitted_package
            .as_ref()
            .expect("a fitted candidate has its fitted package");
        fitted_plans.insert(id.clone(), compile_against(package, population)?);
    }
    let pairs: Vec<(String, String)> = fitted_ids
        .iter()
        .enumerate()
        .flat_map(|(i, a)| {
            fitted_ids[i + 1..]
                .iter()
                .map(move |b| (a.clone(), b.clone()))
        })
        .collect();
    // Pairs are not candidates: the candidate count an observer sees is the evaluation set's.
    let separations: Vec<PairSeparation> = mantra_exec::progress::nested(|| {
        map_outer(ExecAxis::Candidate, policy.num_threads, pairs.len(), |k| {
            let (a, b) = &pairs[k];
            separation::separation(
                a,
                b,
                &fitted_plans[a],
                &fitted_plans[b],
                population,
                policy.generic_ode_solver,
            )
        })
    })?;

    // The first-order marginal-law separations, only where the policy reads them.
    let population_separations: Vec<PairSeparation> =
        if request.policy.reads_population_separation() {
            mantra_exec::progress::nested(|| {
                map_outer(ExecAxis::Candidate, policy.num_threads, pairs.len(), |k| {
                    let (a, b) = &pairs[k];
                    separation::population_separation(
                        a,
                        b,
                        &fitted_plans[a],
                        &fitted_plans[b],
                        population,
                        policy.generic_ode_solver,
                    )
                })
            })?
        } else {
            Vec::new()
        };

    let denominators = denominators(&graph, &ledger, &pruned, &prepared_by_index);
    let failures = collect_failures(&ledger);
    let mut artifacts = BTreeMap::new();
    for node in &graph.nodes {
        if node.compiled() {
            artifacts.insert(
                format!("candidates/{}.model.json", node.candidate_id),
                node.bytes.clone(),
            );
        }
    }
    for (id, evaluation) in &evaluations {
        if let Some(fit) = &evaluation.fit {
            artifacts.insert(format!("candidates/{id}.fit.json"), pretty(fit)?);
        }
        if let Some(fit) = &evaluation.occasion_fit {
            artifacts.insert(format!("candidates/{id}.fit.json"), pretty(fit)?);
        }
        if let Some(package) = &evaluation.fitted_package {
            artifacts.insert(
                format!("candidates/{id}.fitted.model.json"),
                pretty(package)?,
            );
        }
        if let Some(diagnostics) = &evaluation.diagnostics {
            artifacts.insert(
                format!("candidates/{id}.diagnostics.json"),
                pretty(diagnostics)?,
            );
        }
    }
    let ledger = ledger
        .into_iter()
        .map(|mut record| {
            record.artifacts = artifacts
                .keys()
                .filter(|k| k.starts_with(&format!("candidates/{}.", record.candidate_id)))
                .cloned()
                .collect();
            record
        })
        .collect();

    let mut report = ScreeningReport {
        schema_version: SCREENING_REPORT_SCHEMA.into(),
        maturity: request.maturity,
        request_hash,
        catalog: CatalogStamp {
            id: catalog.id.clone(),
            version: catalog.version,
            sha256: catalog.sha256(),
        },
        provenance: Provenance {
            base_model_hash: graph.base_semantic_hash.clone(),
            event_fingerprint,
            engine_version: env!("CARGO_PKG_VERSION").into(),
            numerical_mode: match policy.execution.numerical_mode {
                mantra_types::NumericalMode::Strict => "strict".into(),
                mantra_types::NumericalMode::Relaxed => "relaxed".into(),
            },
            objective_name,
            optimizer: request.objective.optimizer.name().to_string(),
            reference: reference.filter(|_| comparison.is_some()),
        },
        universe: graph,
        ledger,
        comparison,
        comparison_unavailable,
        separation: SeparationDeclaration::default(),
        separations,
        population_separation: request
            .policy
            .reads_population_separation()
            .then(separation::PopulationSeparationDeclaration::default),
        population_separations,
        decisions: Decisions {
            ledger: Ledger {
                reference: None,
                candidates: BTreeMap::new(),
                separations: BTreeMap::new(),
                nestings: BTreeMap::new(),
                population_separations: BTreeMap::new(),
            },
            main: placeholder_decision(),
            main_before_stability: placeholder_decision(),
            baselines: Vec::new(),
            stability_transitions: Vec::new(),
        },
        stability: Vec::<StabilityArm>::new(),
        denominators,
        failures,
        intended_use: None,
    };
    let (decisions, arms) = decide_all(&report, &request.policy, &request.stability);
    report.decisions = decisions;
    report.stability = arms;
    if let Some(declaration) = &request.intended_use {
        let decisions: Vec<&PolicyDecision> = std::iter::once(&report.decisions.main)
            .chain(report.decisions.baselines.iter())
            .collect();
        report.intended_use = Some(intended_use::report(
            declaration,
            &fitted_plans,
            events,
            &decisions,
            policy.generic_ode_solver,
        ));
    }
    Ok(Screened { report, artifacts })
}

/// The decisions field before the policy runs over the assembled report.
fn placeholder_decision() -> PolicyDecision {
    PolicyDecision {
        policy: policy::PolicyIdentity {
            id: String::new(),
            version: None,
            preset: None,
            levers: None,
        },
        thresholds: policy::Thresholds {
            objective_margin: None,
            separation_threshold: None,
            nested_extension_band: None,
            extension_equivalence: None,
        },
        gates_applied: Vec::new(),
        gates: BTreeMap::new(),
        units: Vec::new(),
        margins: Vec::new(),
        separations_used: Vec::new(),
        nested_pairs: Vec::new(),
        outcome: DecisionOutcome::GeometricallyIndeterminate {
            retained: Vec::new(),
        },
        classification: BTreeMap::new(),
        reasons: Vec::new(),
        rationale: Vec::new(),
    }
}

fn pretty<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut bytes =
        serde_json::to_vec_pretty(value).map_err(|e| MantraError::Serialization(e.to_string()))?;
    bytes.push(b'\n');
    Ok(bytes)
}

impl CandidateRecord {
    /// Whether this record is of a compiled package (one that could have been evaluated).
    pub fn compiled_node(&self) -> bool {
        matches!(self.materialization, Materialization::Compiled { .. })
    }

    /// Every failure this record's stages recorded, in stage order: what the report's `failures`
    /// collects for it.
    pub fn failures(&self) -> Vec<FailureRecord> {
        let mut failures = Vec::new();
        let s = &self.stages;
        failures.extend(s.feasibility.failure.iter().cloned());
        failures.extend(s.local_geometry.failure.iter().cloned());
        for g in &s.population_geometry {
            failures.extend(g.failure.iter().cloned());
        }
        failures.extend(s.objective.failure.iter().cloned());
        if let Some(output) = &s.stability.output {
            if let Some(m) = &output.multistart {
                failures.extend(m.starts.iter().filter_map(|x| x.failure.clone()));
            }
            failures.extend(output.thinning.iter().filter_map(|t| t.failure.clone()));
        }
        if let Some(output) = &s.objective.output {
            failures.extend(output.uncertainty.failure.iter().cloned());
            let p = &output.predictive;
            failures.extend(p.held_out_leave_subjects_out.failure.iter().cloned());
            if let Some(held) = &p.held_out_leave_subjects_out.output {
                failures.extend(held.folds.iter().filter_map(|f| f.failure.clone()));
            }
            failures.extend(p.in_sample_npde.failure.iter().cloned());
        }
        failures
    }

    /// Whether any stage of this record recorded a failure.
    pub fn has_failure(&self) -> bool {
        !self.failures().is_empty()
    }
}

fn record_head(node: &CandidateNode) -> (BTreeMap<Axis, String>, BTreeMap<Axis, String>, bool) {
    let first = &node.derivations[0];
    (
        first.axes.clone(),
        first.mechanisms.clone(),
        node.derivations.iter().any(|d| d.prespecified),
    )
}

fn unevaluated_record(
    node: &CandidateNode,
    feasibility: StageRecord<stages::feasibility::FeasibilityOutput>,
    reason: &str,
    request: &ScreeningRequest,
) -> CandidateRecord {
    let (axes, mechanisms, prespecified) = record_head(node);
    CandidateRecord {
        candidate_id: node.candidate_id.clone(),
        semantic_hash: node.materialization.semantic_hash().map(str::to_string),
        derivations: node.derivations.clone(),
        axes,
        mechanisms,
        prespecified,
        materialization: node.materialization.clone(),
        stages: CandidateStages {
            feasibility,
            local_geometry: StageRecord::not_run(reason),
            population_geometry: request
                .population_geometry
                .evaluation_points
                .iter()
                .map(|p| StageRecord::not_run(reason).at(*p))
                .collect(),
            objective: StageRecord::not_run(reason),
            stability: StageRecord::not_run(reason),
        },
        artifacts: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_candidate(
    node: &CandidateNode,
    package: &ModelPackage,
    plan: &ExecutableModelPlan,
    feasibility: StageRecord<stages::feasibility::FeasibilityOutput>,
    events: &CanonicalEventDocument,
    population: &SegmentedPopulation,
    thinned: Option<&(SegmentedPopulation, u64, u64)>,
    request: &ScreeningRequest,
    policy: &RuntimePolicy,
    settings: &FitSettings<'_>,
    assignment: &BTreeMap<String, usize>,
    event_fingerprint: &str,
) -> CandidateEvaluation {
    let id = node.candidate_id.as_str();
    let model_hash = node
        .materialization
        .semantic_hash()
        .unwrap_or_default()
        .to_string();
    let local_geometry = stages::local_geometry::run(
        id,
        plan,
        population,
        &request.local_geometry.identifiability,
        request.local_geometry.finite_difference_step,
        policy,
        &model_hash,
        event_fingerprint,
    );
    let (objective, fitted) = stages::objective::run(
        id,
        package,
        plan,
        events,
        population,
        policy,
        settings,
        assignment,
        event_fingerprint,
    );
    let objective_name = objective
        .output
        .as_ref()
        .map(|o| o.fit.objective_name.clone())
        .unwrap_or_else(|| {
            request
                .objective
                .marginal_approximation
                .objective_name()
                .to_string()
        });
    let population_geometry: Vec<_> = request
        .population_geometry
        .evaluation_points
        .iter()
        .map(|point| match point {
            PopulationPoint::Initial => stages::population_geometry::run_initial(
                id,
                package,
                population,
                &request.population_geometry.geometry,
                policy,
                &objective_name,
            ),
            PopulationPoint::Fitted => match &fitted {
                Some(fitted) => stages::population_geometry::run_fitted(
                    id,
                    &fitted.fitted_package,
                    &fitted.fitted_plan,
                    plan,
                    population,
                    &request.population_geometry.identifiability,
                    &request.population_geometry.geometry,
                    policy,
                    &objective_name,
                    &model_hash,
                    &fitted.fitted_model_hash,
                    event_fingerprint,
                ),
                None => StageRecord::not_run("fit_failed").at(PopulationPoint::Fitted),
            },
        })
        .collect();
    let stability = if fitted.is_some() {
        stages::stability::run_candidate(
            id,
            plan,
            population,
            thinned,
            policy,
            settings,
            &request.stability,
            event_fingerprint,
        )
    } else {
        StageRecord::not_run("fit_failed")
    };
    let (axes, mechanisms, prespecified) = record_head(node);
    let record = CandidateRecord {
        candidate_id: id.into(),
        semantic_hash: Some(model_hash),
        derivations: node.derivations.clone(),
        axes,
        mechanisms,
        prespecified,
        materialization: node.materialization.clone(),
        stages: CandidateStages {
            feasibility,
            local_geometry,
            population_geometry,
            objective,
            stability,
        },
        artifacts: Vec::new(),
    };
    match fitted {
        Some(fitted) => CandidateEvaluation {
            record,
            fit: fitted.result.population().cloned(),
            occasion_fit: fitted.result.occasion().cloned(),
            fitted_package: Some(fitted.fitted_package),
            fitted_model_hash: Some(fitted.fitted_model_hash),
            diagnostics: fitted.diagnostics,
        },
        None => CandidateEvaluation {
            record,
            fit: None,
            occasion_fit: None,
            fitted_package: None,
            fitted_model_hash: None,
            diagnostics: None,
        },
    }
}

/// The comparison's view of a candidate: its fit where it has one, its standing otherwise.
fn loaded_of(
    record: &CandidateRecord,
    evaluation: Option<&CandidateEvaluation>,
    graph: &CandidateGraph,
    events: &CanonicalEventDocument,
    policy: &RuntimePolicy,
    config: &mantra_fit::FitConfig,
    event_fingerprint: &str,
) -> Loaded {
    let (standing, state, fit) = match evaluation.and_then(CandidateEvaluation::fit_record) {
        Some(fit) => {
            let node = graph
                .node(&record.candidate_id)
                .expect("a ledger record is a node");
            let package: ModelPackage =
                serde_json::from_slice(&node.bytes).expect("a compiled node's bytes load");
            (
                Standing::Compared,
                JobState::Completed,
                Some(LoadedFit {
                    result: fit,
                    config: Some(config.clone()),
                    policy: policy.clone(),
                    events: events.clone(),
                    model: package.scientific_model,
                    effective_digest: event_fingerprint.into(),
                }),
            )
        }
        None => {
            let objective = &record.stages.objective;
            let reason = objective
                .failure
                .as_ref()
                .map(|f| format!("{}: {}", f.code, f.message))
                .or_else(|| objective.reason.clone())
                .unwrap_or_else(|| "not evaluated".into());
            match objective.status {
                StageStatus::Failed => (Standing::Failed { reason }, JobState::Failed, None),
                _ => (
                    Standing::Indeterminate { reason },
                    JobState::Completed,
                    None,
                ),
            }
        }
    };
    Loaded {
        candidate: ComparisonCandidate {
            attempt_id: record.candidate_id.clone(),
            analysis_id: String::new(),
            revision_id: record.semantic_hash.clone().unwrap_or_default(),
            view_id: event_fingerprint.into(),
            run_id: None,
            execution_state: state,
            scientific_status: None,
            standing,
        },
        fit,
    }
}

fn denominators(
    graph: &CandidateGraph,
    ledger: &[CandidateRecord],
    pruned: &[bool],
    prepared_by_index: &BTreeMap<usize, usize>,
) -> Denominators {
    let mut d = Denominators {
        planned: graph.counts.enumerated,
        infeasible: graph.counts.infeasible,
        unmaterialized: graph.counts.transform_refused + graph.counts.no_op,
        does_not_compile: graph.counts.does_not_compile,
        compiled: graph.counts.unique_compiled,
        ..Denominators::default()
    };
    for (index, record) in ledger.iter().enumerate() {
        if let Some(&k) = prepared_by_index.get(&index) {
            if pruned[k] {
                d.beam_pruned += 1;
            }
        }
        match record.stages.feasibility.status {
            StageStatus::Completed => d.feasible += 1,
            StageStatus::Unsupported => d.unsupported += 1,
            _ => {}
        }
        if let Some(output) = &record.stages.objective.output {
            d.fitted += 1;
            if output.fit.converged {
                d.converged += 1;
            }
            if output
                .uncertainty
                .output
                .as_ref()
                .is_some_and(|u| u.qualification.qualified())
            {
                d.uncertainty_qualified += 1;
            }
            if output.predictive.held_out_leave_subjects_out.is_completed()
                && output.predictive.in_sample_npde.is_completed()
            {
                d.predictive_completed += 1;
            }
        }
    }
    for failure in collect_failures(ledger) {
        *d.failed_by_class.entry(failure.class).or_insert(0) += 1;
    }
    d
}

fn collect_failures(ledger: &[CandidateRecord]) -> Vec<FailureRecord> {
    ledger.iter().flat_map(CandidateRecord::failures).collect()
}
