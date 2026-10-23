//! Stage 5, stability: declared perturbations of the evidence, each re-decided by the same
//! policy on a ledger that differs from the main one in exactly the declared way, with every
//! classification transition and change of the retained set recorded. No arm removes a failed
//! candidate from the universe; an arm in which a candidate has no fit lists it as not evaluated.
//!
//! Per candidate (computed with the candidate, so a checkpoint carries them): the multistart
//! refits from perturbed starts and the refit on the thinned schedule. Per screening: the arms.

use std::collections::{BTreeMap, BTreeSet};

use super::objective::fit_candidate;
use mantra_data::{CanonicalEventDocument, EventKind, SegmentedPopulation};
use mantra_engine::rng::KeyedRng;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::objective::FitSettings;
use super::StageRecord;
use crate::failure::{FailureClass, FailureRecord, Stage};
use crate::policy::{
    decide, Classification, DecisionOutcome, IndeterminacyReason, Ledger, PolicyDecision,
};
use crate::report::ScreeningReport;
use crate::request::{Axis, PolicySpec, StabilityArmRule, StabilitySpec, ThinningSpec};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartOutcome {
    pub start: u64,
    /// The perturbed start in the free fixed-effect chart coordinates, by label.
    pub start_coordinates: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converged: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<FailureRecord>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MultistartOutcome {
    pub seed: u64,
    pub chart_radius: f64,
    /// `free fixed-effect chart coordinates`: the model-declared chart of the free structural
    /// parameters; covariance and residual coordinates start where the candidate declares them.
    pub chart: String,
    pub starts: Vec<StartOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_objective: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ThinningOutcome {
    pub keep_every: u64,
    pub seed: u64,
    pub kept_observation_records: u64,
    pub dropped_observation_records: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converged: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<FailureRecord>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateStabilityOutput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multistart: Option<MultistartOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinning: Option<ThinningOutcome>,
}

/// The thinned population: every `keep_every`-th observation-class record of each subject,
/// counted from a keyed offset; doses and every other record kept. The offset is keyed by the
/// seed, the subject and the events' semantic fingerprint, never by the request.
pub fn thinned_population(
    events: &CanonicalEventDocument,
    spec: &ThinningSpec,
    event_fingerprint: &str,
) -> Result<(SegmentedPopulation, u64, u64)> {
    let mut document = events.clone();
    let mut counters: BTreeMap<String, u64> = BTreeMap::new();
    let mut offsets: BTreeMap<String, u64> = BTreeMap::new();
    let (mut kept, mut dropped) = (0u64, 0u64);
    document.records.retain(|record| {
        let observation = matches!(
            record.event,
            EventKind::Observation { .. }
                | EventKind::CensoredObservation { .. }
                | EventKind::AggregateObservation { .. }
        );
        if !observation {
            return true;
        }
        let subject = record.subject.0.clone();
        let offset = *offsets.entry(subject.clone()).or_insert_with(|| {
            let mut rng = KeyedRng::new(
                spec.seed,
                Some(event_fingerprint),
                0,
                &subject,
                "screening.thinning",
            );
            (rng.sample_uniform() * spec.keep_every as f64).floor() as u64 % spec.keep_every as u64
        });
        let index = counters.entry(subject).or_insert(0);
        let keep = (*index + offset).is_multiple_of(spec.keep_every as u64);
        *index += 1;
        if keep {
            kept += 1;
        } else {
            dropped += 1;
        }
        keep
    });
    let population = mantra_data::compile_event_document(&document)?;
    Ok((population, kept, dropped))
}

/// The per-candidate refits of the declared arms. The multistart draws are keyed by the seed,
/// the candidate, the start and the events' semantic fingerprint, never by the request.
#[allow(clippy::too_many_arguments)]
pub fn run_candidate(
    candidate: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    thinned: Option<&(SegmentedPopulation, u64, u64)>,
    policy: &RuntimePolicy,
    settings: &FitSettings<'_>,
    spec: &StabilitySpec,
    event_fingerprint: &str,
) -> StageRecord<CandidateStabilityOutput> {
    let mut output = CandidateStabilityOutput::default();
    let failure = |operator: String, code: &str, message: String| FailureRecord {
        candidate: candidate.into(),
        stage: Stage::Stability,
        class: FailureClass::OptimizationNonconvergence,
        operator_or_objective: operator,
        code: code.into(),
        message,
        attempted_fallback: None,
        partial_usable: false,
    };
    if let Some(multistart) = &spec.multistart {
        let anchor = plan.free_fixed_coordinates();
        let labels = plan.free_fixed_coordinate_labels();
        let mut starts = Vec::with_capacity(multistart.starts);
        for start in 0..multistart.starts {
            let mut rng = KeyedRng::new(
                multistart.seed,
                Some(event_fingerprint),
                start,
                candidate,
                "screening.multistart",
            );
            let values: Vec<f64> = anchor
                .iter()
                .map(|c| c + multistart.chart_radius * (2.0 * rng.sample_uniform() - 1.0))
                .collect();
            let mut outcome = StartOutcome {
                start: start as u64,
                start_coordinates: labels.iter().cloned().zip(values.iter().copied()).collect(),
                converged: None,
                objective: None,
                failure: None,
            };
            let operator = format!("multistart start {start}");
            match plan
                .with_free_fixed_coordinates(&values)
                .and_then(|perturbed| fit_candidate(&perturbed, population, policy, settings))
            {
                Ok(fit) => {
                    outcome.converged = Some(fit.converged());
                    outcome.objective = Some(fit.objective());
                }
                Err(error) => {
                    outcome.failure = Some(failure(operator, "start_fit_error", error.to_string()));
                }
            }
            starts.push(outcome);
        }
        let best_objective = starts
            .iter()
            .filter_map(|s| s.objective)
            .min_by(|a, b| a.total_cmp(b));
        output.multistart = Some(MultistartOutcome {
            seed: multistart.seed,
            chart_radius: multistart.chart_radius,
            chart: "free fixed-effect chart coordinates".into(),
            starts,
            best_objective,
        });
    }
    if let (Some(spec), Some((thinned, kept, dropped))) = (&spec.time_window_thinning, thinned) {
        let mut outcome = ThinningOutcome {
            keep_every: spec.keep_every as u64,
            seed: spec.seed,
            kept_observation_records: *kept,
            dropped_observation_records: *dropped,
            converged: None,
            objective: None,
            failure: None,
        };
        match fit_candidate(plan, thinned, policy, settings) {
            Ok(fit) => {
                outcome.converged = Some(fit.converged());
                outcome.objective = Some(fit.objective());
            }
            Err(error) => {
                outcome.failure = Some(failure(
                    "time_window_thinning".into(),
                    "thinned_fit_error",
                    error.to_string(),
                ));
            }
        }
        output.thinning = Some(outcome);
    }
    StageRecord::completed(output)
}

// ---- the arms ------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ArmDeclaration {
    /// Every candidate refitted from its perturbed start `start`.
    Multistart {
        start: u64,
        seed: u64,
        chart_radius: f64,
    },
    /// Every candidate's objective is its training fit's on fold `fold`; the separations are
    /// those of the full fits.
    SubjectFold {
        fold: u64,
        held_out_subjects: Vec<String>,
    },
    /// The policy re-decided within the candidates sharing residual proposal `proposal`.
    ResidualStratum { proposal: String },
    /// The policy re-decided with every candidate derived through `proposal` left out.
    LeaveOneProposalOut { proposal: String },
    /// Every candidate refitted on the thinned schedule.
    TimeWindowThinning { keep_every: u64, seed: u64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Transition {
    pub candidate: String,
    pub from: Classification,
    pub to: Classification,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArmSummary {
    /// `preferred`, `plausible_alternatives` or `geometrically_indeterminate`.
    pub outcome: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leader: Option<String>,
    pub retained: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StabilityArm {
    pub label: String,
    pub declared: ArmDeclaration,
    pub candidates_in_arm: u64,
    pub decision: PolicyDecision,
    pub summary: ArmSummary,
    /// Classification transitions against the main decision, for candidates in the arm.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transitions: Vec<Transition>,
    pub leader_changed: bool,
    pub retained_set_changed: bool,
    /// Whether every member of the main decision's leading unit is in the arm. An arm built
    /// without the leader (a proposal left out that the leader carries) cannot test whether the
    /// preference holds; it is reported and never counted as a transition.
    pub leader_in_arm: bool,
    /// Whether every refit the arm reads converged. A subject-fold arm reads each fitted
    /// candidate's training refit on the fold, a thinning arm its refit on the thinned schedule;
    /// an arm in which any such refit did not converge within the budget, failed or is absent
    /// reads a candidate as unconverged where the main decision read a converged fit, which is
    /// no evidence against the preference. Such an arm is reported and never counted, under
    /// every policy, as `multistart_arm_value` already refuses a start that did not
    /// converge. An arm that reads no refit (multistart, residual stratum, leave one proposal
    /// out) is `true`.
    pub refits_converged_in_arm: bool,
    /// The objective margin the arm was decided at, where a `scaled_margin` rule scaled
    /// the request's by the fraction of the information the arm keeps; absent where the arm was
    /// decided at the request's own margin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_margin: Option<f64>,
}

/// Whether every fitted candidate's training refit on subject fold `fold` converged: a candidate
/// without a fold outcome, or whose outcome says the refit did not converge or does not say, is
/// no evidence.
pub fn fold_refits_converged(report: &ScreeningReport, fold: u64) -> bool {
    report.ledger.iter().filter(|r| r.fitted()).all(|record| {
        record
            .stages
            .objective
            .output
            .as_ref()
            .and_then(|o| o.predictive.held_out_leave_subjects_out.output.as_ref())
            .is_some_and(|h| {
                h.folds
                    .iter()
                    .any(|f| f.fold == fold && f.training_fit_converged == Some(true))
            })
    })
}

/// Whether every fitted candidate's refit on the thinned schedule converged, on the rule of
/// [`fold_refits_converged`].
pub fn thinning_refits_converged(report: &ScreeningReport) -> bool {
    report.ledger.iter().filter(|r| r.fitted()).all(|record| {
        record
            .stages
            .stability
            .output
            .as_ref()
            .and_then(|s| s.thinning.as_ref())
            .is_some_and(|t| t.converged == Some(true))
    })
}

/// What a multistart arm's ledger holds for a fitted candidate: the perturbed start's objective
/// where that start converged, else the main fit's own values. A start that did not converge
/// within the budget, failed, or was not run is no evidence of another optimum; a transition
/// needs a start that converged somewhere else.
pub fn multistart_arm_value(
    main_objective: Option<f64>,
    main_converged: bool,
    start: Option<&StartOutcome>,
) -> (Option<f64>, bool) {
    match start {
        Some(StartOutcome {
            converged: Some(true),
            objective: Some(objective),
            ..
        }) => (Some(*objective), true),
        _ => (main_objective, main_converged),
    }
}

/// The outcome word, the leading unit and the retained set of a decision.
pub fn summarize(decision: &PolicyDecision) -> ArmSummary {
    let (outcome, leader) = match &decision.outcome {
        DecisionOutcome::Preferred { candidates, class } => (
            "preferred".to_string(),
            Some(class.clone().map_or_else(
                || candidates.first().cloned().unwrap_or_default(),
                |c| format!("class:{c}"),
            )),
        ),
        DecisionOutcome::PlausibleAlternatives { leader, .. } => {
            ("plausible_alternatives".to_string(), leader.clone())
        }
        DecisionOutcome::GeometricallyIndeterminate { .. } => {
            ("geometrically_indeterminate".to_string(), None)
        }
    };
    let retained: Vec<String> = decision
        .classification
        .iter()
        .filter(|(_, c)| {
            matches!(
                c,
                Classification::Preferred | Classification::PlausibleAlternative
            )
        })
        .map(|(id, _)| id.clone())
        .collect();
    ArmSummary {
        outcome,
        leader,
        retained,
    }
}

fn arm(
    label: String,
    declared: ArmDeclaration,
    ledger: &Ledger,
    policy: &PolicySpec,
    main: &PolicyDecision,
    refits_converged: bool,
) -> StabilityArm {
    arm_at(
        label,
        declared,
        ledger,
        policy,
        main,
        refits_converged,
        None,
    )
}

/// [`arm`] decided at `information_fraction` of the data where the arm rule scales the
/// margin by it (`StabilityArmRule::ScaledMargin`); any other policy decides it at its own margin.
fn arm_at(
    label: String,
    declared: ArmDeclaration,
    ledger: &Ledger,
    policy: &PolicySpec,
    main: &PolicyDecision,
    refits_converged: bool,
    information_fraction: Option<f64>,
) -> StabilityArm {
    let fraction = information_fraction
        .filter(|_| arm_rule(policy).is_some_and(StabilityArmRule::scales_margin));
    let scaled = fraction.map(|f| policy.objective_margin * f);
    let scaled_policy;
    let policy = match fraction {
        Some(f) => {
            scaled_policy = PolicySpec {
                objective_margin: policy.objective_margin * f,
                // The band is in the margin's units; it scales with it.
                nested_extension_band: policy.nested_extension_band.map(|band| band * f),
                ..policy.clone()
            };
            &scaled_policy
        }
        None => policy,
    };
    let decision = decide(ledger, policy);
    let summary = summarize(&decision);
    let main_summary = summarize(main);
    let transitions: Vec<Transition> = decision
        .classification
        .iter()
        .filter_map(|(id, to)| {
            main.classification
                .get(id)
                .filter(|from| *from != to)
                .map(|from| Transition {
                    candidate: id.clone(),
                    from: from.clone(),
                    to: to.clone(),
                })
        })
        .collect();
    let in_arm: BTreeSet<&String> = ledger.candidates.keys().collect();
    let main_retained: BTreeSet<&String> = main_summary
        .retained
        .iter()
        .filter(|id| in_arm.contains(id))
        .collect();
    let arm_retained: BTreeSet<&String> = summary.retained.iter().collect();
    let leader_in_arm = main_summary.leader.as_ref().is_none_or(|leader| {
        main.units.iter().find(|u| u.id == *leader).map_or_else(
            || in_arm.contains(leader),
            |u| u.members.iter().all(|m| in_arm.contains(m)),
        )
    });
    StabilityArm {
        label,
        declared,
        candidates_in_arm: ledger.candidates.len() as u64,
        leader_changed: summary.leader != main_summary.leader,
        retained_set_changed: main_retained != arm_retained,
        leader_in_arm,
        refits_converged_in_arm: refits_converged,
        transitions,
        summary,
        decision,
        objective_margin: scaled,
    }
}

/// The arm rule a policy decides under, declared or from its preset (`StabilityArmRule::AnyChange`
/// decides as no rule does).
pub fn arm_rule(policy: &PolicySpec) -> Option<StabilityArmRule> {
    policy.levers().ok().map(|l| l.stability_arm_rule)
}

/// The fraction of the subjects a subject fold's training fits keep: the folds partition the
/// subjects, so every subject is held out by exactly one fold.
fn training_fraction(report: &ScreeningReport, fold: usize) -> Option<f64> {
    let folds = report
        .ledger
        .iter()
        .filter_map(|r| r.stages.objective.output.as_ref())
        .filter_map(|o| o.predictive.held_out_leave_subjects_out.output.as_ref())
        .find(|h| h.folds.len() > fold)?;
    let all: usize = folds.folds.iter().map(|f| f.held_out_subjects.len()).sum();
    let held_out = folds.folds[fold].held_out_subjects.len();
    (all > 0).then(|| (all - held_out) as f64 / all as f64)
}

/// The fraction of the observation records time-window thinning keeps.
fn thinning_fraction(report: &ScreeningReport) -> Option<f64> {
    report
        .ledger
        .iter()
        .filter_map(|r| r.stages.stability.output.as_ref())
        .filter_map(|s| s.thinning.as_ref())
        .map(|t| (t.kept_observation_records, t.dropped_observation_records))
        .find(|(kept, dropped)| kept + dropped > 0)
        .map(|(kept, dropped)| kept as f64 / (kept + dropped) as f64)
}

/// Whether a counted arm contradicts `main` (`StabilityArmRule::ContradictionOnly`): it leads
/// with another unit, or it retains candidates and none of them is a member of the main leader.
/// A main decision with no leader is contradicted by any change, as under every other rule.
pub fn contradicts(arm: &StabilityArm, main: &PolicyDecision) -> bool {
    let main_summary = summarize(main);
    let Some(leader) = main_summary.leader.as_ref() else {
        return arm.leader_changed
            || arm.retained_set_changed
            || arm.summary.outcome != main_summary.outcome;
    };
    let members: Vec<&String> = main
        .units
        .iter()
        .find(|u| u.id == *leader)
        .map_or_else(|| vec![leader], |u| u.members.iter().collect());
    let leads_another = arm.summary.leader.as_ref().is_some_and(|l| l != leader);
    let drops_leader = !arm.summary.retained.is_empty()
        && !members.iter().any(|m| arm.summary.retained.contains(m));
    leads_another || drops_leader
}

/// Every declared arm of `report`, each re-decided on its own ledger.
pub fn arms(
    report: &ScreeningReport,
    ledger: &Ledger,
    policy: &PolicySpec,
    spec: &StabilitySpec,
    main: &PolicyDecision,
) -> Vec<StabilityArm> {
    let mut arms = Vec::new();
    let stability_of = |id: &str| -> Option<&CandidateStabilityOutput> {
        report.candidate(id)?.stages.stability.output.as_ref()
    };
    // Multistart: one arm per start.
    if let Some(multistart) = &spec.multistart {
        for start in 0..multistart.starts as u64 {
            let mut arm_ledger = ledger.clone();
            for (id, e) in arm_ledger.candidates.iter_mut() {
                if !e.fitted {
                    continue;
                }
                let outcome = stability_of(id)
                    .and_then(|s| s.multistart.as_ref())
                    .and_then(|m| m.starts.iter().find(|s| s.start == start));
                let (objective, converged) =
                    multistart_arm_value(e.objective, e.converged, outcome);
                e.objective = objective;
                e.converged = converged;
            }
            arms.push(arm(
                format!("multistart start {start}"),
                ArmDeclaration::Multistart {
                    start,
                    seed: multistart.seed,
                    chart_radius: multistart.chart_radius,
                },
                &arm_ledger,
                policy,
                main,
                true,
            ));
        }
    }
    // Subject folds: one arm per fold, the training fits' objectives.
    if spec.subject_folds {
        let folds = report
            .ledger
            .iter()
            .filter_map(|r| r.stages.objective.output.as_ref())
            .filter_map(|o| o.predictive.held_out_leave_subjects_out.output.as_ref())
            .map(|h| h.folds.len())
            .max()
            .unwrap_or(0);
        for fold in 0..folds {
            let mut arm_ledger = ledger.clone();
            let mut held_out: Vec<String> = Vec::new();
            for (id, e) in arm_ledger.candidates.iter_mut() {
                if !e.fitted {
                    continue;
                }
                let outcome = report
                    .candidate(id)
                    .and_then(|r| r.stages.objective.output.as_ref())
                    .and_then(|o| o.predictive.held_out_leave_subjects_out.output.as_ref())
                    .and_then(|h| h.folds.get(fold));
                if let Some(outcome) = outcome {
                    held_out = outcome.held_out_subjects.clone();
                }
                match outcome
                    .and_then(|o| o.training_objective.map(|v| (v, o.training_fit_converged)))
                {
                    Some((objective, converged)) => {
                        e.objective = Some(objective);
                        e.converged = converged.unwrap_or(false);
                    }
                    None => {
                        e.fitted = false;
                        e.objective = None;
                    }
                }
            }
            arms.push(arm_at(
                format!("subject fold {fold}"),
                ArmDeclaration::SubjectFold {
                    fold: fold as u64,
                    held_out_subjects: held_out,
                },
                &arm_ledger,
                policy,
                main,
                fold_refits_converged(report, fold as u64),
                training_fraction(report, fold),
            ));
        }
    }
    // Residual strata: the policy within each residual proposal.
    if spec.residual_marginalization {
        let strata: BTreeSet<String> = report
            .ledger
            .iter()
            .filter_map(|r| r.axes.get(&Axis::Residual).cloned())
            .collect();
        for proposal in strata {
            let members: BTreeSet<&str> = report
                .ledger
                .iter()
                .filter(|r| r.axes.get(&Axis::Residual) == Some(&proposal))
                .map(|r| r.candidate_id.as_str())
                .collect();
            let mut arm_ledger = ledger.clone();
            arm_ledger
                .candidates
                .retain(|id, _| members.contains(id.as_str()));
            if !arm_ledger
                .reference
                .as_ref()
                .is_some_and(|r| members.contains(r.as_str()))
            {
                // The reference is outside the stratum: every member stays commensurate with it
                // or not as the main ledger says; the arm's reference is the stratum's first.
                arm_ledger.reference = arm_ledger.candidates.keys().next().cloned();
            }
            arms.push(arm(
                format!("residual stratum {proposal}"),
                ArmDeclaration::ResidualStratum {
                    proposal: proposal.clone(),
                },
                &arm_ledger,
                policy,
                main,
                true,
            ));
        }
    }
    // Leave one proposal out.
    if spec.leave_one_proposal_out {
        let proposals: BTreeSet<String> = report
            .ledger
            .iter()
            .flat_map(|r| r.derivations.iter().flat_map(|d| d.axes.values().cloned()))
            .collect();
        for proposal in proposals {
            let excluded: BTreeSet<&str> = report
                .ledger
                .iter()
                .filter(|r| {
                    r.derivations
                        .iter()
                        .any(|d| d.axes.values().any(|id| *id == proposal))
                })
                .map(|r| r.candidate_id.as_str())
                .collect();
            let mut arm_ledger = ledger.clone();
            arm_ledger
                .candidates
                .retain(|id, _| !excluded.contains(id.as_str()));
            if arm_ledger
                .reference
                .as_ref()
                .is_some_and(|r| excluded.contains(r.as_str()))
            {
                arm_ledger.reference = arm_ledger.candidates.keys().next().cloned();
            }
            arms.push(arm(
                format!("without proposal {proposal}"),
                ArmDeclaration::LeaveOneProposalOut {
                    proposal: proposal.clone(),
                },
                &arm_ledger,
                policy,
                main,
                true,
            ));
        }
    }
    // Thinning: one arm.
    if let Some(thinning) = &spec.time_window_thinning {
        let mut arm_ledger = ledger.clone();
        for (id, e) in arm_ledger.candidates.iter_mut() {
            if !e.fitted {
                continue;
            }
            let outcome = stability_of(id).and_then(|s| s.thinning.as_ref());
            match outcome.and_then(|o| o.objective.map(|v| (v, o.converged))) {
                Some((objective, converged)) => {
                    e.objective = Some(objective);
                    e.converged = converged.unwrap_or(false);
                }
                None => {
                    e.fitted = false;
                    e.objective = None;
                }
            }
        }
        arms.push(arm_at(
            "time-window thinning".into(),
            ArmDeclaration::TimeWindowThinning {
                keep_every: thinning.keep_every as u64,
                seed: thinning.seed,
            },
            &arm_ledger,
            policy,
            main,
            thinning_refits_converged(report),
            thinning_fraction(report),
        ));
    }
    arms
}

/// Whether an arm can test the preference: it holds the leading unit and every refit it reads
/// converged. Any other arm is reported, never counted.
pub fn arm_is_counted(arm: &StabilityArm) -> bool {
    arm.leader_in_arm && arm.refits_converged_in_arm
}

/// The arms that moved the leader or the retained set, or left `preferred`. An arm the leading
/// unit is absent from, or in which a refit did not converge, is never one of them: it is
/// reported, not counted ([`arm_is_counted`]).
pub fn any_transition(
    arms: &[StabilityArm],
    main: &PolicyDecision,
    rule: Option<StabilityArmRule>,
) -> Vec<String> {
    let main_summary = summarize(main);
    arms.iter()
        .filter(|a| arm_is_counted(a))
        .filter(|a| {
            a.leader_changed || a.retained_set_changed || a.summary.outcome != main_summary.outcome
        })
        .filter(|a| !rule.is_some_and(StabilityArmRule::contradiction_only) || contradicts(a, main))
        .map(|a| a.label.clone())
        .collect()
}

/// The arms the leading unit is absent from, by label.
pub fn arms_without_leader(arms: &[StabilityArm]) -> Vec<String> {
    arms.iter()
        .filter(|a| !a.leader_in_arm)
        .map(|a| a.label.clone())
        .collect()
}

/// The arms in which a refit the arm reads did not converge, by label.
pub fn arms_with_unconverged_refits(arms: &[StabilityArm]) -> Vec<String> {
    arms.iter()
        .filter(|a| !a.refits_converged_in_arm)
        .map(|a| a.label.clone())
        .collect()
}

/// The main decision under the stability requirement: a `preferred` outcome that any counted arm
/// moved (its leader, its retained set or its outcome) becomes geometrically indeterminate with
/// the reason `stability_transition` and the arms named; any other outcome is kept, with the
/// moving arms named in the rationale. An arm the leading unit is absent from, or in which a
/// refit did not converge, is named as reported only.
pub fn apply_stability(
    mut main: PolicyDecision,
    arms: &[StabilityArm],
    rule: Option<StabilityArmRule>,
) -> PolicyDecision {
    let moved = any_transition(arms, &main, rule);
    if rule.is_some_and(StabilityArmRule::contradiction_only) {
        let weakened: Vec<String> = any_transition(arms, &main, None)
            .into_iter()
            .filter(|label| !moved.contains(label))
            .collect();
        if !weakened.is_empty() {
            main.rationale.push(format!(
                "{} arm(s) weaken the decision without contradicting it and are reported, not \
                 counted (stability arm rule {}): {}",
                weakened.len(),
                rule.map_or("", StabilityArmRule::word),
                weakened.join(", ")
            ));
        }
    }
    if let Some(rule) = rule.filter(|r| r.scales_margin()) {
        let scaled: Vec<String> = arms
            .iter()
            .filter_map(|a| a.objective_margin.map(|m| format!("{} at {m:.4}", a.label)))
            .collect();
        if !scaled.is_empty() {
            main.rationale.push(format!(
                "{} arm(s) decided at the objective margin scaled by the information they keep \
                 (stability arm rule {}): {}",
                scaled.len(),
                rule.word(),
                scaled.join(", ")
            ));
        }
    }
    let omitted = arms_without_leader(arms);
    if !omitted.is_empty() {
        main.rationale.push(format!(
            "{} arm(s) omit the leading unit and are reported, not counted: {}",
            omitted.len(),
            omitted.join(", ")
        ));
    }
    let unconverged = arms_with_unconverged_refits(arms);
    if !unconverged.is_empty() {
        main.rationale.push(format!(
            "{} arm(s) have a refit that did not converge and are reported, not counted: {}",
            unconverged.len(),
            unconverged.join(", ")
        ));
    }
    let counted = arms.iter().filter(|a| arm_is_counted(a)).count();
    if moved.is_empty() {
        if counted > 0 {
            main.rationale.push(format!(
                "stable across {counted} arm(s): {}",
                arms.iter()
                    .filter(|a| arm_is_counted(a))
                    .map(|a| a.label.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        return main;
    }
    main.rationale.push(format!(
        "{} of {counted} arm(s) move the decision: {}",
        moved.len(),
        moved.join(", ")
    ));
    if let DecisionOutcome::Preferred { candidates, .. } = &main.outcome {
        let mut retained = candidates.clone();
        retained.extend(
            main.classification
                .iter()
                .filter(|(id, c)| {
                    **c == Classification::PlausibleAlternative && !candidates.contains(id)
                })
                .map(|(id, _)| id.clone()),
        );
        for id in candidates {
            main.classification
                .insert(id.clone(), Classification::PlausibleAlternative);
        }
        main.reasons.push(IndeterminacyReason::StabilityTransition);
        main.reasons.sort();
        main.reasons.dedup();
        main.rationale.push(
            "indeterminate: the preference did not hold across the declared perturbations".into(),
        );
        main.outcome = DecisionOutcome::GeometricallyIndeterminate { retained };
    }
    main
}
