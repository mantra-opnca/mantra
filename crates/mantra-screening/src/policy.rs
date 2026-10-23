//! The decision policies (issue #50): versioned, pure functions of a frozen ledger and declared
//! thresholds. Every gate, margin and separation the policy used is in its decision, so the
//! decision can be recomputed from the report alone; nothing reads iteration order (every
//! collection is a `BTreeMap`, ties break on the candidate id) and nothing collapses likelihood,
//! uncertainty, prediction and geometry into one unlabeled number.
//!
//! `population_screening_policy/1` decides on the objective margin and the local Fisher-Rao
//! quadratic separation of predicted laws, behind the mandatory gates. Its two baselines,
//! `objective_only/1` (gates and margin) and `condition_eigenvalue_only/1` (the rank gate of the
//! named expected-information operator), are reported beside it so the campaign compares them.
//! `population_screening_policy/2` keeps every gate, the margin, the separation and the stability
//! treatment and adds three rules over the declared nesting of candidates (`nesting.rs`): a
//! passing extension not ahead of a passing nested subset by the margin is an unsupported
//! extension, not a competitor; a gated extension within the margin whose only failed gates say
//! its added structure is not informed supports its subset instead of blocking; and a class is
//! preferred only where every member passes. The request's `policy.version` selects the
//! version and the decision names it.

use std::collections::{BTreeMap, BTreeSet};

use mantra_fit::metric_spectrum::MetricOutcome;
use mantra_identifiability::IdentifiabilityState;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::report::ScreeningReport;
use crate::request::{PolicySpec, POLICY_ID, POLICY_VERSIONS};
use crate::separation::PairSeparation;
use crate::stages::StageStatus;

/// What the policy reads of one candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateEvidence {
    pub compiles: bool,
    pub feasible: bool,
    pub fitted: bool,
    pub converged: bool,
    pub stopped_at_noise_floor: bool,
    pub flagged_audit_blocks: u64,
    pub stopped_short_blocks: u64,
    pub uncertainty_reported: bool,
    pub uncertainty_qualified: bool,
    /// Why the uncertainty report is not qualified, by condition; empty where it is qualified or
    /// absent. Version 2 reads it: an extension unqualified only by boundary diagnostics or the
    /// metric has structure the data do not inform.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub uncertainty_disqualifiers: Vec<UncertaintyDisqualifier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_outcome: Option<MetricOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifiability_state: Option<IdentifiabilityState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    /// The ranking-gated rules that do not hold against the reference, by word.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ranking_mismatches: Vec<String>,
    /// Whether the comparison compared it with the reference at all.
    pub compared: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equivalence_class: Option<String>,
    /// Version 6: every parameter of the fitted model with its natural-scale interval, where the
    /// report records them (`stages::objective::UncertaintySummary::parameters`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parameters: Vec<crate::stages::objective::ParameterInterval>,
}

/// A condition the uncertainty qualification did not meet (`mantra_fit::UncertaintyQualification`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum UncertaintyDisqualifier {
    /// The fit behind the report did not converge.
    FitNotConverged,
    /// A subject was not evaluated or failed.
    SubjectFailures,
    /// The fit carries boundary diagnostics (a collapsed variance, a near-singular Omega, a
    /// near-boundary correlation).
    BoundaryDiagnostics,
    /// The metric did not factor with full numerical rank and no ridge.
    Metric,
    /// Too many draws failed.
    Draws,
    /// The dOFV distribution was not adequate, or a draw was read at a stopped-short search.
    Dofv,
}

pub fn uncertainty_disqualifiers(
    qualification: &crate::stages::objective::Qualification,
) -> Vec<UncertaintyDisqualifier> {
    use crate::stages::objective::Qualification;
    // What each fitter's qualification says, read the same way: the occasion-aware one adds the
    // subjects whose joint mode did not converge, which are subject failures of its fit.
    let (converged, subjects_ok, boundary_ok, metric, draws, d_ofv) = match qualification {
        Qualification::Population(q) => (
            q.fit.converged,
            q.fit.all_subjects_evaluated && q.fit.no_subject_failures,
            q.fit.no_boundary_diagnostics,
            q.metric,
            q.draws.as_ref(),
            q.d_ofv.as_ref(),
        ),
        Qualification::Occasion(q) => (
            q.fit.converged,
            q.fit.all_subjects_evaluated
                && q.fit.no_subject_failures
                && q.fit.no_non_converged_subjects,
            q.fit.no_boundary_diagnostics,
            q.metric,
            q.draws.as_ref(),
            q.d_ofv.as_ref(),
        ),
    };
    let mut out = Vec::new();
    if !converged {
        out.push(UncertaintyDisqualifier::FitNotConverged);
    }
    if !subjects_ok {
        out.push(UncertaintyDisqualifier::SubjectFailures);
    }
    if !boundary_ok {
        out.push(UncertaintyDisqualifier::BoundaryDiagnostics);
    }
    if !metric.qualifies() {
        out.push(UncertaintyDisqualifier::Metric);
    }
    if draws.is_some_and(|d| !d.failure_fraction_adequate) {
        out.push(UncertaintyDisqualifier::Draws);
    }
    if d_ofv.is_some_and(|d| !d.cdf_adequate || d.unconverged_draws > 0) {
        out.push(UncertaintyDisqualifier::Dofv);
    }
    out
}

/// The frozen inputs of a decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Ledger {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    pub candidates: BTreeMap<String, CandidateEvidence>,
    /// Keyed `a|b` with `a < b`.
    pub separations: BTreeMap<String, PairSeparation>,
    /// Candidate id to the ids of the candidates it is strictly nested in (`nesting::nestings`,
    /// from the catalog's declared `nests_in` and the tuples that reached each candidate). Read
    /// by version 2; empty where nothing nests.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nestings: BTreeMap<String, Vec<String>>,
    /// The first-order marginal-law separations, keyed as `separations`; read from version 3 on.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub population_separations: BTreeMap<String, PairSeparation>,
}

fn pair_key(a: &str, b: &str) -> String {
    if a <= b {
        format!("{a}|{b}")
    } else {
        format!("{b}|{a}")
    }
}

impl Ledger {
    /// The ledger a report's evidence makes, with the request's equivalence classes resolved.
    pub fn from_report(report: &ScreeningReport, policy: &PolicySpec) -> Ledger {
        let compared: BTreeSet<String> = report
            .comparison
            .as_ref()
            .map(|body| body.compared().into_iter().map(str::to_string).collect())
            .unwrap_or_default();
        let classes: BTreeMap<String, String> = policy
            .equivalence_classes
            .iter()
            .flat_map(|class| {
                class.members.iter().filter_map(|member| {
                    report
                        .universe
                        .node_for_tuple(member)
                        .map(|node| (node.candidate_id.clone(), class.id.clone()))
                })
            })
            .collect();
        let candidates = report
            .ledger
            .iter()
            .map(|record| {
                let objective = record.stages.objective.output.as_ref();
                let uncertainty = objective.and_then(|o| o.uncertainty.output.as_ref());
                let fitted_geometry = record
                    .stages
                    .population_geometry
                    .iter()
                    .find(|g| g.evaluation_point == Some(crate::request::PopulationPoint::Fitted))
                    .and_then(|g| g.output.as_ref());
                let evidence = CandidateEvidence {
                    compiles: record.compiled_node(),
                    feasible: record.stages.feasibility.status == StageStatus::Completed,
                    fitted: objective.is_some(),
                    converged: objective.is_some_and(|o| o.fit.converged),
                    stopped_at_noise_floor: objective.is_some_and(|o| o.fit.stopped_at_noise_floor),
                    flagged_audit_blocks: objective
                        .and_then(|o| o.fit.conditional_hessian_audit.as_ref())
                        .map_or(0, |a| a.flagged.len() as u64),
                    stopped_short_blocks: objective
                        .and_then(|o| o.fit.block_evaluations.as_ref())
                        .map_or(0, |b| b.unconverged_block_evaluations as u64),
                    uncertainty_reported: uncertainty.is_some(),
                    uncertainty_qualified: uncertainty.is_some_and(|u| u.qualification.qualified()),
                    uncertainty_disqualifiers: uncertainty
                        .map(|u| uncertainty_disqualifiers(&u.qualification))
                        .unwrap_or_default(),
                    metric_outcome: uncertainty.map(|u| u.qualification.metric()),
                    identifiability_state: fitted_geometry.and_then(|g| g.identifiability_state),
                    objective: objective.map(|o| o.fit.objective),
                    ranking_mismatches: objective
                        .map(|o| o.ranking_mismatches.clone())
                        .unwrap_or_default(),
                    compared: compared.contains(&record.candidate_id),
                    equivalence_class: classes.get(&record.candidate_id).cloned(),
                    parameters: uncertainty
                        .map(|u| u.parameters.clone())
                        .unwrap_or_default(),
                };
                (record.candidate_id.clone(), evidence)
            })
            .collect();
        Ledger {
            reference: report.provenance.reference.clone(),
            candidates,
            separations: report
                .separations
                .iter()
                .map(|s| (pair_key(&s.a, &s.b), s.clone()))
                .collect(),
            nestings: crate::catalog::Catalog::shipped(&report.catalog.id, report.catalog.version)
                .map(|catalog| crate::nesting::nestings(&report.universe, &catalog))
                .unwrap_or_default(),
            population_separations: report
                .population_separations
                .iter()
                .map(|s| (pair_key(&s.a, &s.b), s.clone()))
                .collect(),
        }
    }

    pub fn separation(&self, a: &str, b: &str) -> Option<&PairSeparation> {
        self.separations.get(&pair_key(a, b))
    }

    /// The first-order marginal-law separation of `a` and `b`.
    pub fn population_separation(&self, a: &str, b: &str) -> Option<&PairSeparation> {
        self.population_separations.get(&pair_key(a, b))
    }

    /// The separation the rules read.
    fn separation_by(&self, kind: SeparationKind, a: &str, b: &str) -> Option<&PairSeparation> {
        match kind {
            SeparationKind::PredictedLaws => self.separation(a, b),
            SeparationKind::FirstOrderMarginalLaws => self.population_separation(a, b),
        }
    }

    /// Whether candidate `inner` is strictly nested in candidate `outer`.
    pub fn nested(&self, inner: &str, outer: &str) -> bool {
        self.nestings
            .get(inner)
            .is_some_and(|supersets| supersets.iter().any(|s| s == outer))
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum PolicyGate {
    Compiles,
    Feasible,
    Fitted,
    Converged,
    NoFlaggedLaplaceBlock,
    NoStoppedShortBlock,
    UncertaintyQualified,
    MetricQualifies,
    CommensurateWithReference,
    /// The named expected-information operator has full numerical rank at the fitted point.
    ExpectedInformationFullRank,
}

impl PolicyGate {
    pub fn word(&self) -> &'static str {
        match self {
            Self::Compiles => "compiles",
            Self::Feasible => "feasible",
            Self::Fitted => "fitted",
            Self::Converged => "converged",
            Self::NoFlaggedLaplaceBlock => "no_flagged_laplace_block",
            Self::NoStoppedShortBlock => "no_stopped_short_block",
            Self::UncertaintyQualified => "uncertainty_qualified",
            Self::MetricQualifies => "metric_qualifies",
            Self::CommensurateWithReference => "commensurate_with_reference",
            Self::ExpectedInformationFullRank => "expected_information_full_rank",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GateEvaluation {
    pub gate: PolicyGate,
    pub holds: bool,
    pub value: String,
}

fn evaluate_gate(gate: PolicyGate, e: &CandidateEvidence) -> GateEvaluation {
    let (holds, value) = match gate {
        PolicyGate::Compiles => (e.compiles, e.compiles.to_string()),
        PolicyGate::Feasible => (e.feasible, e.feasible.to_string()),
        PolicyGate::Fitted => (e.fitted, e.fitted.to_string()),
        PolicyGate::Converged => (
            e.converged && !e.stopped_at_noise_floor,
            format!(
                "converged {}, stopped at noise floor {}",
                e.converged, e.stopped_at_noise_floor
            ),
        ),
        PolicyGate::NoFlaggedLaplaceBlock => (
            e.flagged_audit_blocks == 0,
            format!("{} flagged blocks", e.flagged_audit_blocks),
        ),
        PolicyGate::NoStoppedShortBlock => (
            e.stopped_short_blocks == 0,
            format!("{} stopped-short block evaluations", e.stopped_short_blocks),
        ),
        PolicyGate::UncertaintyQualified => (
            e.uncertainty_qualified,
            if e.uncertainty_reported {
                format!("qualified {}", e.uncertainty_qualified)
            } else {
                "no uncertainty report".into()
            },
        ),
        PolicyGate::MetricQualifies => {
            let outcome = e.metric_outcome;
            (
                outcome.is_some_and(|o| o.qualifies()),
                outcome.map_or("no metric".into(), |o| format!("{o:?}")),
            )
        }
        PolicyGate::CommensurateWithReference => (
            e.compared && e.ranking_mismatches.is_empty(),
            if !e.compared {
                "not compared".into()
            } else if e.ranking_mismatches.is_empty() {
                "commensurate".into()
            } else {
                e.ranking_mismatches.join(", ")
            },
        ),
        PolicyGate::ExpectedInformationFullRank => (
            e.identifiability_state == Some(IdentifiabilityState::LocallyIdentifiedAtTestedPoints),
            e.identifiability_state
                .map_or("not assessed".into(), |s| format!("{s:?}")),
        ),
    };
    GateEvaluation { gate, holds, value }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Classification {
    Preferred,
    PlausibleAlternative,
    /// Behind the leader by the margin and separated from it: not retained.
    NotRetained,
    /// Version 2: a passing extension of the passing unit `of`, not ahead of it by the margin;
    /// the data do not support its added structure, so it does not compete.
    UnsupportedExtension {
        of: String,
    },
    /// Failed a mandatory gate.
    Gated {
        failed_gates: Vec<PolicyGate>,
    },
    /// Not fitted: nothing to classify.
    NotEvaluated,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum IndeterminacyReason {
    /// No candidate passed every gate.
    NoCandidatePassedGates,
    /// A fitted candidate within the margin of the leader failed the rank gate.
    RankDeficientInformation,
    /// A fitted candidate within the margin of the leader has unqualified uncertainty.
    UncertaintyUnqualified,
    /// A fitted candidate within the margin of the leader did not converge or has a flagged or
    /// stopped-short block.
    FitNotConverged,
    /// A fitted candidate within the margin of the leader is not commensurate with the
    /// reference.
    NoCommensuratePair,
    /// A retained pair's separation could not be computed.
    SeparationUnsupported,
    /// Every retained alternative is within the separation threshold of the leader.
    SeparationBelowThresholdEverywhere,
    /// A stability arm moved the decision.
    StabilityTransition,
    /// More than one unit passes the rank gate and nothing else is decided.
    NoUniqueRankPass,
    /// Version 2: a member of the leading class was not fitted (or did not compile or was
    /// infeasible), so the class cannot be preferred as a whole.
    ClassMemberNotEvaluated,
}

/// Version 2: what a nested pair the decision used says.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NestedRole {
    /// A passing extension not ahead of its passing subset by the margin: not a competitor.
    UnsupportedExtension,
    /// A gated extension within the margin whose only failed gates say its added structure is
    /// not informed: it supports its subset and does not block. From version 5, only where its
    /// first-order marginal law is not separated from the subset's.
    UninformedExtension,
    /// An unsupported extension that is nevertheless ahead of the leader by the margin through a
    /// chain of steps none of which is supported: it stays a plausible alternative.
    ChainAhead,
    /// Version 3: a passing extension within the margin of its passing subset whose first-order
    /// marginal law is separated from the subset's: it stays a competitor.
    SeparatedExtension,
    /// Version 5: a passing extension ahead of its passing subset by at least the declared
    /// `nested_extension_band` but not by the margin, and not separated from it: the data lean
    /// towards the extension without establishing it, so it stays a competitor.
    LeaningExtension,
    /// Version 6: an extension within the margin of its subset, passing or gated only
    /// informationally, a parameter of which it adds is not shown negligible by the declared
    /// `extension_equivalence`: a passing one stays a competitor, a gated one does not support the
    /// subset and its failed gates block.
    NotShownNegligibleExtension,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NestedPair {
    /// The nested unit or candidate.
    pub subset: String,
    /// The unit or candidate it is nested in.
    pub superset: String,
    /// `objective_superset - objective_subset`.
    pub difference: f64,
    pub role: NestedRole,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Unit {
    pub id: String,
    pub members: Vec<String>,
    /// Members passing every gate; the unit passes where this is not empty.
    pub passing: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    pub is_class: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Margin {
    pub leader: String,
    pub other: String,
    pub objective_leader: f64,
    pub objective_other: f64,
    /// `objective_other - objective_leader`.
    pub difference: f64,
    pub ahead: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeparationUse {
    pub leader: String,
    pub other: String,
    /// The separation read, by name, where it is not the eta-zero separation of the predicted
    /// laws (version 3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separation: Option<String>,
    pub status: StageStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum: Option<f64>,
    pub above_threshold: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionOutcome {
    Preferred {
        /// The preferred unit's passing members.
        candidates: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        class: Option<String>,
    },
    PlausibleAlternatives {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        leader: Option<String>,
        alternatives: Vec<String>,
    },
    GeometricallyIndeterminate {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        retained: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PolicyIdentity {
    pub id: String,
    pub version: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Thresholds {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_margin: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separation_threshold: Option<f64>,
    /// Version 3: the threshold its first-order marginal-law separation is compared with, in
    /// place of `separation_threshold` (which it records but does not read).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_separation_threshold: Option<f64>,
    /// Version 4: how its stability arms move the decision (`StabilityArmRule`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability_arm_rule: Option<crate::request::StabilityArmRule>,
    /// Version 5: the band below the margin an extension must lead its subset by to compete.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nested_extension_band: Option<f64>,
    /// Version 6: the margins within which an extension's added parameters are negligible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extension_equivalence: Option<crate::request::ExtensionEquivalence>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PolicyDecision {
    pub policy: PolicyIdentity,
    pub thresholds: Thresholds,
    pub gates_applied: Vec<PolicyGate>,
    /// Per candidate, every gate evaluated.
    pub gates: BTreeMap<String, Vec<GateEvaluation>>,
    pub units: Vec<Unit>,
    pub margins: Vec<Margin>,
    pub separations_used: Vec<SeparationUse>,
    /// Version 2: every nested pair the rules acted on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nested_pairs: Vec<NestedPair>,
    pub outcome: DecisionOutcome,
    pub classification: BTreeMap<String, Classification>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<IndeterminacyReason>,
    pub rationale: Vec<String>,
}

const MAIN_GATES: [PolicyGate; 10] = [
    PolicyGate::Compiles,
    PolicyGate::Feasible,
    PolicyGate::Fitted,
    PolicyGate::Converged,
    PolicyGate::NoFlaggedLaplaceBlock,
    PolicyGate::NoStoppedShortBlock,
    PolicyGate::UncertaintyQualified,
    PolicyGate::MetricQualifies,
    PolicyGate::CommensurateWithReference,
    PolicyGate::ExpectedInformationFullRank,
];

const OBJECTIVE_ONLY_GATES: [PolicyGate; 7] = [
    PolicyGate::Compiles,
    PolicyGate::Feasible,
    PolicyGate::Fitted,
    PolicyGate::Converged,
    PolicyGate::NoFlaggedLaplaceBlock,
    PolicyGate::NoStoppedShortBlock,
    PolicyGate::CommensurateWithReference,
];

const RANK_ONLY_GATES: [PolicyGate; 4] = [
    PolicyGate::Compiles,
    PolicyGate::Feasible,
    PolicyGate::Fitted,
    PolicyGate::ExpectedInformationFullRank,
];

fn reason_of(gate: PolicyGate) -> Option<IndeterminacyReason> {
    match gate {
        PolicyGate::Converged
        | PolicyGate::NoFlaggedLaplaceBlock
        | PolicyGate::NoStoppedShortBlock => Some(IndeterminacyReason::FitNotConverged),
        PolicyGate::UncertaintyQualified | PolicyGate::MetricQualifies => {
            Some(IndeterminacyReason::UncertaintyUnqualified)
        }
        PolicyGate::CommensurateWithReference => Some(IndeterminacyReason::NoCommensuratePair),
        PolicyGate::ExpectedInformationFullRank => {
            Some(IndeterminacyReason::RankDeficientInformation)
        }
        PolicyGate::Compiles | PolicyGate::Feasible | PolicyGate::Fitted => None,
    }
}

/// The units of a ledger: each equivalence class as one, every other candidate as its own.
fn units(ledger: &Ledger, gates: &BTreeMap<String, Vec<GateEvaluation>>) -> Vec<Unit> {
    let mut by_unit: BTreeMap<String, (Vec<String>, bool)> = BTreeMap::new();
    for (id, e) in &ledger.candidates {
        let (unit, is_class) = match &e.equivalence_class {
            Some(class) => (format!("class:{class}"), true),
            None => (id.clone(), false),
        };
        by_unit
            .entry(unit)
            .or_insert((Vec::new(), is_class))
            .0
            .push(id.clone());
    }
    by_unit
        .into_iter()
        .map(|(id, (members, is_class))| {
            let passing: Vec<String> = members
                .iter()
                .filter(|m| gates[*m].iter().all(|g| g.holds))
                .cloned()
                .collect();
            let objective = passing
                .iter()
                .filter_map(|m| ledger.candidates[m].objective)
                .min_by(|a, b| a.total_cmp(b));
            Unit {
                id,
                members,
                passing,
                objective,
                is_class,
            }
        })
        .collect()
}

/// Which separation a decision reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeparationKind {
    /// The eta-zero separation of the predicted laws (versions 1 and 2).
    PredictedLaws,
    /// The first-order marginal-law separation (version 3).
    FirstOrderMarginalLaws,
}

/// Which of the versioned rules a decision applies.
#[derive(Debug, Clone, Copy)]
struct Rules {
    /// Version 2: every member of the leading class must pass.
    class_members_block: bool,
    /// Version 2: unsupported and uninformed extensions over the declared nesting.
    nested_pairs: bool,
    /// Version 3: the separation read.
    separation: SeparationKind,
    /// Version 3: an extension within the margin of its subset is unsupported only where the
    /// separation does not separate the two; where it does, it competes.
    separated_extensions_compete: bool,
    /// Version 5: a gated extension supports its subset as uninformed only where the separation
    /// does not separate the two; where it does, its failed gates block as any other's.
    uninformed_extensions_read_separation: bool,
    /// Version 6: an extension within the margin gives way to its subset (unsupported, or
    /// uninformed support) only where the parameters it adds are shown negligible.
    extensions_shown_negligible: bool,
}

const RULES_V1: Rules = Rules {
    class_members_block: false,
    nested_pairs: false,
    separation: SeparationKind::PredictedLaws,
    separated_extensions_compete: false,
    uninformed_extensions_read_separation: false,
    extensions_shown_negligible: false,
};

const RULES_V2: Rules = Rules {
    class_members_block: true,
    nested_pairs: true,
    separation: SeparationKind::PredictedLaws,
    separated_extensions_compete: false,
    uninformed_extensions_read_separation: false,
    extensions_shown_negligible: false,
};

const RULES_V3: Rules = Rules {
    class_members_block: true,
    nested_pairs: true,
    separation: SeparationKind::FirstOrderMarginalLaws,
    separated_extensions_compete: true,
    uninformed_extensions_read_separation: false,
    extensions_shown_negligible: false,
};

const RULES_V5: Rules = Rules {
    uninformed_extensions_read_separation: true,
    ..RULES_V3
};

const RULES_V6: Rules = Rules {
    extensions_shown_negligible: true,
    ..RULES_V5
};

/// The main policy at the request's version: gates, the objective margin and the separation
/// (version 1), plus the nesting and whole-class rules (version 2).
pub fn decide(ledger: &Ledger, policy: &PolicySpec) -> PolicyDecision {
    let rules = match policy.version {
        1 => RULES_V1,
        2 => RULES_V2,
        // Version 4 decides a ledger as version 3 does; it differs in how its stability arms are
        // read (`stages::stability`).
        3 | 4 => RULES_V3,
        5 => RULES_V5,
        6 => RULES_V6,
        other => panic!(
            "policy version {other} is not implemented; the request validation names {POLICY_VERSIONS:?}"
        ),
    };
    let mut decision = decide_with(
        ledger,
        PolicyIdentity {
            id: POLICY_ID.into(),
            version: policy.version,
        },
        &MAIN_GATES,
        rules,
        Thresholds {
            objective_margin: Some(policy.objective_margin),
            separation_threshold: Some(policy.separation_threshold),
            // Read from version 3 on; an earlier version re-decided on a version 3 report records
            // no threshold it does not read, and the band likewise below version 5.
            population_separation_threshold: policy
                .population_separation_threshold
                .filter(|_| policy.version >= 3),
            stability_arm_rule: None,
            nested_extension_band: policy.nested_extension_band.filter(|_| policy.version >= 5),
            extension_equivalence: policy.extension_equivalence.filter(|_| policy.version >= 6),
        },
    );
    decision.thresholds.stability_arm_rule = crate::stages::stability::arm_rule(policy);
    decision
}

/// The `objective_only/1` baseline: gates and the margin, no geometry.
pub fn decide_objective_only(ledger: &Ledger, policy: &PolicySpec) -> PolicyDecision {
    decide_with(
        ledger,
        PolicyIdentity {
            id: "objective_only".into(),
            version: 1,
        },
        &OBJECTIVE_ONLY_GATES,
        RULES_V1,
        Thresholds {
            objective_margin: Some(policy.objective_margin),
            separation_threshold: None,
            population_separation_threshold: None,
            stability_arm_rule: None,
            nested_extension_band: None,
            extension_equivalence: None,
        },
    )
}

/// The `condition_eigenvalue_only/1` baseline: the rank gate of the named expected-information
/// operator alone. Exactly one passing unit is preferred; several are plausible alternatives
/// with no leader; none is indeterminate.
pub fn decide_condition_eigenvalue_only(ledger: &Ledger, _policy: &PolicySpec) -> PolicyDecision {
    let gates: BTreeMap<String, Vec<GateEvaluation>> = ledger
        .candidates
        .iter()
        .map(|(id, e)| {
            (
                id.clone(),
                RANK_ONLY_GATES
                    .iter()
                    .map(|g| evaluate_gate(*g, e))
                    .collect(),
            )
        })
        .collect();
    let units = units(ledger, &gates);
    let passing: Vec<&Unit> = units.iter().filter(|u| !u.passing.is_empty()).collect();
    let mut classification: BTreeMap<String, Classification> = BTreeMap::new();
    for (id, evaluations) in &gates {
        let failed: Vec<PolicyGate> = evaluations
            .iter()
            .filter(|g| !g.holds)
            .map(|g| g.gate)
            .collect();
        let class = if !ledger.candidates[id].fitted {
            Classification::NotEvaluated
        } else if !failed.is_empty() {
            Classification::Gated {
                failed_gates: failed,
            }
        } else if passing.len() == 1 {
            Classification::Preferred
        } else {
            Classification::PlausibleAlternative
        };
        classification.insert(id.clone(), class);
    }
    let (outcome, reasons, rationale) = match passing.as_slice() {
        [] => (
            DecisionOutcome::GeometricallyIndeterminate {
                retained: Vec::new(),
            },
            vec![IndeterminacyReason::RankDeficientInformation],
            vec![
                "no fitted candidate's named expected-information operator has full numerical \
                  rank at its fitted point"
                    .to_string(),
            ],
        ),
        [only] => (
            DecisionOutcome::Preferred {
                candidates: only.passing.clone(),
                class: only
                    .is_class
                    .then(|| only.id.trim_start_matches("class:").to_string()),
            },
            Vec::new(),
            vec![format!(
                "exactly one unit passes the rank gate: {}",
                only.passing.join(", ")
            )],
        ),
        several => (
            DecisionOutcome::PlausibleAlternatives {
                leader: None,
                alternatives: several.iter().flat_map(|u| u.passing.clone()).collect(),
            },
            vec![IndeterminacyReason::NoUniqueRankPass],
            vec![format!(
                "{} units pass the rank gate; the rank alone orders nothing",
                several.len()
            )],
        ),
    };
    PolicyDecision {
        policy: PolicyIdentity {
            id: "condition_eigenvalue_only".into(),
            version: 1,
        },
        thresholds: Thresholds {
            objective_margin: None,
            separation_threshold: None,
            population_separation_threshold: None,
            stability_arm_rule: None,
            nested_extension_band: None,
            extension_equivalence: None,
        },
        gates_applied: RANK_ONLY_GATES.to_vec(),
        gates,
        units,
        margins: Vec::new(),
        separations_used: Vec::new(),
        nested_pairs: Vec::new(),
        outcome,
        classification,
        reasons,
        rationale,
    }
}

/// Whether every failed gate of a candidate says only that its structure is not informed: the
/// rank gate, the metric gate, or the uncertainty gate failed through boundary diagnostics or
/// the metric alone.
fn informational_only(failed: &[PolicyGate], e: &CandidateEvidence) -> bool {
    failed.iter().all(|gate| match gate {
        PolicyGate::ExpectedInformationFullRank | PolicyGate::MetricQualifies => true,
        PolicyGate::UncertaintyQualified => {
            !e.uncertainty_disqualifiers.is_empty()
                && e.uncertainty_disqualifiers.iter().all(|d| {
                    matches!(
                        d,
                        UncertaintyDisqualifier::BoundaryDiagnostics
                            | UncertaintyDisqualifier::Metric
                    )
                })
        }
        _ => false,
    })
}

/// Decides `ledger` under `rules` at `thresholds` (the decision records them as given; the
/// stability arm rule is set by the caller after).
/// The two-sided 95% normal quantile version 6 reads an interval at.
const EQUIVALENCE_Z: f64 = 1.959_963_984_540_054;

/// Version 6: the first parameter `extension` adds over `subset` that the declared margins test
/// and that is not shown negligible, named; `None` where every tested one is negligible or none
/// is tested (an extension adding only untested kinds, or a ledger without intervals, is read as
/// version 5 reads it). A tested parameter without a finite estimate and standard deviation is
/// not shown negligible.
fn not_shown_negligible(
    ledger: &Ledger,
    subset: &str,
    extension: &str,
    margins: &crate::request::ExtensionEquivalence,
) -> Option<String> {
    use crate::stages::objective::ParameterIntervalKind as K;
    let inner = &ledger.candidates.get(subset)?.parameters;
    let outer = &ledger.candidates.get(extension)?.parameters;
    outer
        .iter()
        .filter(|p| !inner.iter().any(|q| q.parameter == p.parameter))
        .find_map(|p| {
            let negligible = match (p.kind, p.estimate, p.standard_deviation) {
                (K::Other, _, _) => return None,
                (_, Some(estimate), Some(sd)) => match p.kind {
                    K::Coefficient => {
                        estimate.abs() + EQUIVALENCE_Z * sd <= margins.coefficient_margin
                    }
                    K::RandomEffectVariance => {
                        (estimate + EQUIVALENCE_Z * sd).max(0.0).sqrt()
                            <= margins.standard_deviation_margin
                    }
                    K::Other => unreachable!(),
                },
                _ => false,
            };
            (!negligible).then(|| p.parameter.clone())
        })
}

fn decide_with(
    ledger: &Ledger,
    identity: PolicyIdentity,
    applied: &[PolicyGate],
    rules: Rules,
    thresholds: Thresholds,
) -> PolicyDecision {
    let Thresholds {
        objective_margin: margin,
        separation_threshold,
        population_separation_threshold,
        nested_extension_band,
        extension_equivalence,
        ..
    } = thresholds.clone();
    // Version 6: the margins an extension's added parameters are read against.
    let equivalence = extension_equivalence.filter(|_| rules.extensions_shown_negligible);
    // The threshold the rules' separation is compared with.
    let read_threshold = match rules.separation {
        SeparationKind::PredictedLaws => separation_threshold,
        SeparationKind::FirstOrderMarginalLaws => {
            separation_threshold.map(|_| population_separation_threshold.unwrap_or(f64::INFINITY))
        }
    };
    let separation_name = match rules.separation {
        SeparationKind::PredictedLaws => None,
        SeparationKind::FirstOrderMarginalLaws => {
            Some(crate::separation::POPULATION_SEPARATION_NAME.to_string())
        }
    };
    // The minimum separation of two units over their passing members, and its status.
    let unit_separation = |x: &Unit, y: &Unit| -> (StageStatus, Option<f64>) {
        let mut minimum: Option<f64> = None;
        let mut status = StageStatus::Completed;
        for a in &x.passing {
            for b in &y.passing {
                match ledger.separation_by(rules.separation, a, b) {
                    Some(s) if s.status == StageStatus::Completed => {
                        let m = s.minimum.unwrap_or(f64::INFINITY);
                        minimum = Some(minimum.map_or(m, |v: f64| v.min(m)));
                    }
                    Some(s) => status = s.status,
                    None => status = StageStatus::NotRun,
                }
            }
        }
        (status, minimum)
    };
    let gates: BTreeMap<String, Vec<GateEvaluation>> = ledger
        .candidates
        .iter()
        .map(|(id, e)| {
            (
                id.clone(),
                applied.iter().map(|g| evaluate_gate(*g, e)).collect(),
            )
        })
        .collect();
    let units = units(ledger, &gates);
    let mut rationale = Vec::new();
    let mut reasons: BTreeSet<IndeterminacyReason> = BTreeSet::new();
    let mut classification: BTreeMap<String, Classification> = BTreeMap::new();
    for (id, evaluations) in &gates {
        let failed: Vec<PolicyGate> = evaluations
            .iter()
            .filter(|g| !g.holds)
            .map(|g| g.gate)
            .collect();
        classification.insert(
            id.clone(),
            if !ledger.candidates[id].fitted {
                Classification::NotEvaluated
            } else if !failed.is_empty() {
                Classification::Gated {
                    failed_gates: failed,
                }
            } else {
                Classification::PlausibleAlternative
            },
        );
    }

    let margin_value = margin.unwrap_or(0.0);
    let passing_units: Vec<&Unit> = units
        .iter()
        .filter(|u| !u.passing.is_empty() && u.objective.is_some())
        .collect();

    // Version 2: a passing unit nested in another (every passing member nested in some passing
    // member of the other) and not behind it by the margin makes the other an unsupported
    // extension, which does not compete. Recorded against the lowest subset id.
    let mut nested_pairs: Vec<NestedPair> = Vec::new();
    let mut unsupported: BTreeMap<String, String> = BTreeMap::new();
    if rules.nested_pairs {
        for superset in &passing_units {
            for subset in &passing_units {
                let nested = subset.id != superset.id
                    && subset.passing.iter().all(|inner| {
                        superset
                            .passing
                            .iter()
                            .any(|outer| ledger.nested(inner, outer))
                    });
                if !nested {
                    continue;
                }
                let difference = superset.objective.unwrap() - subset.objective.unwrap();
                if difference > -margin_value && rules.separated_extensions_compete {
                    if let Some(threshold) = read_threshold {
                        let (status, minimum) = unit_separation(superset, subset);
                        if status == StageStatus::Completed
                            && minimum.is_some_and(|m| m >= threshold)
                        {
                            nested_pairs.push(NestedPair {
                                subset: subset.id.clone(),
                                superset: superset.id.clone(),
                                difference,
                                role: NestedRole::SeparatedExtension,
                            });
                            rationale.push(format!(
                                "{} extends {} within the margin (difference {difference}) and \
                                 their first-order marginal laws are separated ({} at least \
                                 {threshold}): it stays a competitor",
                                superset.id,
                                subset.id,
                                minimum.unwrap()
                            ));
                            continue;
                        }
                        if status != StageStatus::Completed {
                            rationale.push(format!(
                                "the first-order marginal-law separation of {} and {} is \
                                 {status:?}: version 2's rule applies to the pair",
                                superset.id, subset.id
                            ));
                        }
                    }
                }
                // Version 5: an extension ahead by the band, short of the margin, competes.
                if let Some(band) = nested_extension_band {
                    if difference > -margin_value && difference <= -band {
                        nested_pairs.push(NestedPair {
                            subset: subset.id.clone(),
                            superset: superset.id.clone(),
                            difference,
                            role: NestedRole::LeaningExtension,
                        });
                        rationale.push(format!(
                            "{} extends {} and is ahead of it by at least the band {band} but not \
                             by {margin_value} (difference {difference}), and their marginal laws \
                             are not shown separated: it stays a competitor",
                            superset.id, subset.id
                        ));
                        continue;
                    }
                }
                // Version 6: an extension whose added parameters are not shown negligible competes.
                if difference > -margin_value {
                    if let Some(margins) = equivalence {
                        let not_shown = subset.passing.iter().find_map(|inner| {
                            superset.passing.iter().find_map(|outer| {
                                ledger
                                    .nested(inner, outer)
                                    .then(|| not_shown_negligible(ledger, inner, outer, &margins))
                                    .flatten()
                            })
                        });
                        if let Some(parameter) = not_shown {
                            nested_pairs.push(NestedPair {
                                subset: subset.id.clone(),
                                superset: superset.id.clone(),
                                difference,
                                role: NestedRole::NotShownNegligibleExtension,
                            });
                            rationale.push(format!(
                                "{} extends {} within the margin (difference {difference}), but \
                                 the {parameter} it adds is not shown negligible: it stays a \
                                 competitor",
                                superset.id, subset.id
                            ));
                            continue;
                        }
                    }
                }
                if difference > -margin_value {
                    nested_pairs.push(NestedPair {
                        subset: subset.id.clone(),
                        superset: superset.id.clone(),
                        difference,
                        role: NestedRole::UnsupportedExtension,
                    });
                    unsupported
                        .entry(superset.id.clone())
                        .or_insert_with(|| subset.id.clone());
                    rationale.push(format!(
                        "{} extends {} and is not ahead of it by {margin_value} (difference \
                         {difference}): an unsupported extension, not a competitor",
                        superset.id, subset.id
                    ));
                }
            }
        }
    }
    let competitors: Vec<&Unit> = passing_units
        .iter()
        .copied()
        .filter(|u| !unsupported.contains_key(&u.id))
        .collect();

    // The leader: the competing unit with the lowest objective; ties break on the unit id.
    let leader = competitors.iter().copied().min_by(|a, b| {
        a.objective
            .unwrap()
            .total_cmp(&b.objective.unwrap())
            .then_with(|| a.id.cmp(&b.id))
    });
    let Some(leader) = leader else {
        reasons.insert(IndeterminacyReason::NoCandidatePassedGates);
        rationale.push("no candidate passes every mandatory gate".into());
        return PolicyDecision {
            policy: identity,
            thresholds: thresholds.clone(),
            gates_applied: applied.to_vec(),
            gates,
            units,
            margins: Vec::new(),
            separations_used: Vec::new(),
            nested_pairs,
            outcome: DecisionOutcome::GeometricallyIndeterminate {
                retained: Vec::new(),
            },
            classification,
            reasons: reasons.into_iter().collect(),
            rationale,
        };
    };
    let leader_objective = leader.objective.unwrap();
    rationale.push(format!(
        "leader {} at objective {leader_objective} ({} passing member(s))",
        leader.id,
        leader.passing.len()
    ));

    // A gated-out fitted candidate within the margin of the leader blocks the decision with the
    // reason of its failed gate; one behind the leader by the margin does not. Version 2: a
    // member of the leading class that fails a gate blocks whatever its margin (a class is
    // preferred as a whole), and a gated extension of a passing candidate, not ahead of it or
    // of the leader by the margin and failing only informational gates, supports its subset.
    for (id, e) in &ledger.candidates {
        let failed: Vec<PolicyGate> = gates[id]
            .iter()
            .filter(|g| !g.holds)
            .map(|g| g.gate)
            .collect();
        if leader.members.contains(id) {
            if !rules.class_members_block || failed.is_empty() {
                continue;
            }
            let class = leader.id.trim_start_matches("class:");
            if !e.fitted {
                reasons.insert(IndeterminacyReason::ClassMemberNotEvaluated);
                rationale.push(format!(
                    "{id} is a member of the leading class {class} and was not evaluated"
                ));
                continue;
            }
            for gate in failed {
                if let Some(reason) = reason_of(gate) {
                    reasons.insert(reason);
                    rationale.push(format!(
                        "{id} is a member of the leading class {class} and fails {}",
                        gate.word()
                    ));
                }
            }
            continue;
        }
        if !e.fitted || failed.is_empty() {
            continue;
        }
        let Some(objective) = e.objective else {
            continue;
        };
        if objective - leader_objective >= margin_value {
            continue;
        }
        if rules.nested_pairs
            && objective - leader_objective > -margin_value
            && informational_only(&failed, e)
        {
            let subset = ledger.candidates.iter().find(|(t, te)| {
                gates[*t].iter().all(|g| g.holds)
                    && ledger.nested(t, id)
                    && te
                        .objective
                        .is_some_and(|ot| objective - ot > -margin_value)
            });
            // Version 5: an extension whose marginal law is separated from its subset's is
            // informed by the data, whatever its gates say of its own coordinates.
            let separated_from = subset.and_then(|(subset, _)| {
                let threshold = read_threshold?;
                let s = ledger.separation_by(rules.separation, subset, id)?;
                (rules.uninformed_extensions_read_separation
                    && s.status == StageStatus::Completed
                    && s.minimum.is_some_and(|m| m >= threshold))
                .then(|| (subset.clone(), s.minimum.unwrap(), threshold))
            });
            if let Some((subset, minimum, threshold)) = &separated_from {
                rationale.push(format!(
                    "{id} extends {subset} within the margin and fails only informational gates, \
                     but their first-order marginal laws are separated ({minimum} at least \
                     {threshold}): it does not support {subset}"
                ));
            }
            // Version 6: nor does one whose added parameters are not shown negligible.
            let not_shown = subset
                .filter(|_| separated_from.is_none())
                .and_then(|(subset, se)| {
                    let margins = equivalence?;
                    not_shown_negligible(ledger, subset, id, &margins)
                        .map(|parameter| (subset.clone(), se.objective.unwrap(), parameter))
                });
            if let Some((subset, subset_objective, parameter)) = &not_shown {
                nested_pairs.push(NestedPair {
                    subset: subset.clone(),
                    superset: id.clone(),
                    difference: objective - subset_objective,
                    role: NestedRole::NotShownNegligibleExtension,
                });
                rationale.push(format!(
                    "{id} extends {subset} within the margin and fails only informational gates, \
                     but the {parameter} it adds is not shown negligible: it does not support \
                     {subset}"
                ));
            }
            if let Some((subset, se)) =
                subset.filter(|_| separated_from.is_none() && not_shown.is_none())
            {
                nested_pairs.push(NestedPair {
                    subset: subset.clone(),
                    superset: id.clone(),
                    difference: objective - se.objective.unwrap(),
                    role: NestedRole::UninformedExtension,
                });
                rationale.push(format!(
                    "{id} extends {subset} within the margin and fails only {}: its added \
                     structure is not informed and supports {subset}",
                    failed
                        .iter()
                        .map(|g| g.word())
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
                continue;
            }
        }
        for gate in failed {
            if let Some(reason) = reason_of(gate) {
                reasons.insert(reason);
                rationale.push(format!(
                    "{id} is within the margin of the leader and fails {}",
                    gate.word()
                ));
            }
        }
    }

    // Margins and separations of the leader against every other competing unit.
    let mut margins = Vec::new();
    let mut separations_used = Vec::new();
    let mut alternatives: Vec<String> = Vec::new();
    let mut all_ahead = true;
    let mut all_separated = true;
    let mut any_separation_below = false;
    // Version 2: an unsupported extension is classified so, unless it is ahead of the leader by
    // the margin through a chain of steps none of which is supported: then nothing is preferred
    // over it and it stays a plausible alternative.
    for (superset_id, subset_id) in &unsupported {
        let superset = units.iter().find(|u| u.id == *superset_id).unwrap();
        let difference = superset.objective.unwrap() - leader_objective;
        if difference <= -margin_value {
            nested_pairs.push(NestedPair {
                subset: leader.id.clone(),
                superset: superset.id.clone(),
                difference,
                role: NestedRole::ChainAhead,
            });
            rationale.push(format!(
                "{} is ahead of the leader {} by the margin through extensions none of which is \
                 supported step by step: it stays a plausible alternative",
                superset.id, leader.id
            ));
            all_ahead = false;
            alternatives.extend(superset.passing.iter().cloned());
            for member in &superset.passing {
                classification.insert(member.clone(), Classification::PlausibleAlternative);
            }
        } else {
            for member in &superset.passing {
                classification.insert(
                    member.clone(),
                    Classification::UnsupportedExtension {
                        of: subset_id.clone(),
                    },
                );
            }
        }
    }
    for other in competitors.iter().copied().filter(|u| u.id != leader.id) {
        let other_objective = other.objective.unwrap();
        let difference = other_objective - leader_objective;
        let ahead = difference >= margin_value;
        margins.push(Margin {
            leader: leader.id.clone(),
            other: other.id.clone(),
            objective_leader: leader_objective,
            objective_other: other_objective,
            difference,
            ahead,
        });
        let separated = match read_threshold {
            None => true,
            Some(threshold) => {
                // The separation of two units is the minimum over their passing members.
                let (status, minimum) = unit_separation(leader, other);
                let above = minimum.is_some_and(|m| m >= threshold);
                separations_used.push(SeparationUse {
                    leader: leader.id.clone(),
                    other: other.id.clone(),
                    separation: separation_name.clone(),
                    status,
                    minimum,
                    above_threshold: above,
                });
                if status != StageStatus::Completed || minimum.is_none() {
                    reasons.insert(IndeterminacyReason::SeparationUnsupported);
                    rationale.push(format!(
                        "the separation of {} and {} is {:?}",
                        leader.id, other.id, status
                    ));
                }
                if !above {
                    any_separation_below = true;
                }
                above
            }
        };
        if !(ahead && separated) {
            alternatives.extend(other.passing.iter().cloned());
            for member in &other.passing {
                classification.insert(member.clone(), Classification::PlausibleAlternative);
            }
        } else {
            for member in &other.passing {
                classification.insert(member.clone(), Classification::NotRetained);
            }
        }
        all_ahead &= ahead;
        all_separated &= separated;
    }
    if separation_threshold.is_some() && !margins.is_empty() && any_separation_below && !all_ahead {
        // Nothing is ahead and nothing is separated: the laws are the same to the data.
        if margins.iter().all(|m| !m.ahead) && separations_used.iter().all(|s| !s.above_threshold) {
            reasons.insert(IndeterminacyReason::SeparationBelowThresholdEverywhere);
            rationale.push(
                "every retained alternative is within both the margin and the separation \
                 threshold of the leader: the data do not distinguish the laws"
                    .into(),
            );
        }
    }

    let preferred = all_ahead && all_separated && reasons.is_empty();
    for member in &leader.passing {
        classification.insert(
            member.clone(),
            if preferred {
                Classification::Preferred
            } else {
                Classification::PlausibleAlternative
            },
        );
    }
    let outcome = if !reasons.is_empty() {
        let mut retained = leader.passing.clone();
        retained.extend(alternatives.iter().cloned());
        rationale.push(format!(
            "indeterminate: {}",
            reasons
                .iter()
                .map(|r| format!("{r:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        DecisionOutcome::GeometricallyIndeterminate { retained }
    } else if preferred {
        rationale.push(format!(
            "{} is ahead of every other passing unit by at least {margin_value} and separated \
             from each by at least {}",
            leader.id,
            separation_threshold
                .map_or("no threshold (not applied)".to_string(), |t| t.to_string())
        ));
        DecisionOutcome::Preferred {
            candidates: leader.passing.clone(),
            class: leader
                .is_class
                .then(|| leader.id.trim_start_matches("class:").to_string()),
        }
    } else {
        rationale.push(format!(
            "{} leads but {} alternative(s) stay within the margin or the separation threshold",
            leader.id,
            alternatives.len()
        ));
        DecisionOutcome::PlausibleAlternatives {
            leader: Some(leader.id.clone()),
            alternatives,
        }
    };
    PolicyDecision {
        policy: identity,
        thresholds: thresholds.clone(),
        gates_applied: applied.to_vec(),
        gates,
        units,
        margins,
        separations_used,
        nested_pairs,
        outcome,
        classification,
        reasons: reasons.into_iter().collect(),
        rationale,
    }
}

/// The decisions a report carries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Decisions {
    pub ledger: Ledger,
    /// The main policy's decision under the stability requirement (`apply_stability`).
    pub main: PolicyDecision,
    /// The main policy's decision on the main ledger alone, before the stability requirement.
    pub main_before_stability: PolicyDecision,
    pub baselines: Vec<PolicyDecision>,
    /// The arms that moved the decision, by label.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stability_transitions: Vec<String>,
}

/// Every decision of `report` under `policy`: the main one, re-decided on every declared
/// stability arm and held to them, and the declared baselines. A pure function of the report's
/// ledger, so a decision is recomputable from the report alone.
pub fn decide_all(
    report: &ScreeningReport,
    policy: &PolicySpec,
    stability: &crate::request::StabilitySpec,
) -> (Decisions, Vec<crate::stages::stability::StabilityArm>) {
    let ledger = Ledger::from_report(report, policy);
    let main_before_stability = decide(&ledger, policy);
    let arms =
        crate::stages::stability::arms(report, &ledger, policy, stability, &main_before_stability);
    let rule = crate::stages::stability::arm_rule(policy);
    let stability_transitions =
        crate::stages::stability::any_transition(&arms, &main_before_stability, rule);
    let main =
        crate::stages::stability::apply_stability(main_before_stability.clone(), &arms, rule);
    let baselines = policy
        .baselines
        .iter()
        .map(|b| match b {
            crate::request::BaselinePolicy::ObjectiveOnly => decide_objective_only(&ledger, policy),
            crate::request::BaselinePolicy::ConditionEigenvalueOnly => {
                decide_condition_eigenvalue_only(&ledger, policy)
            }
        })
        .collect();
    (
        Decisions {
            ledger,
            main,
            main_before_stability,
            baselines,
            stability_transitions,
        },
        arms,
    )
}
