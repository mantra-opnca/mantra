//! A scripted replay of programmed-network proposals (issue #447, `docs/neural-networks.md`,
//! "Programmed networks"): each proposal is one `mantra.network-edit/v1alpha1` against one frozen
//! parent, applied by the authoring operation, fitted on the training subjects and scored on
//! visible subjects the fit never saw. No proposal is generated here.
//!
//! Every attempt is journaled and spends one trial of the budget whatever became of it. The
//! network's slots are held: a fit moves the parameters the request frees and no other. A
//! candidate with an unconverged fit, a failed subject or an unqualified density has no score, so
//! no sum over the subjects that happened to work is ever compared. The hidden subjects are read
//! once, after the choice is frozen, and nothing computed from them enters the journal, its
//! fingerprint or the trace. Until then a run may stop at the choice ([`ReplayInputs::visible_only`])
//! and a later one go on with more proposals after those the journal holds; the journal is sealed
//! before the hidden subjects are read, and a sealed one takes no further attempt. Attempts run in order; the fits and densities inside one fan out over
//! subjects through `mantra_exec`, so the report is the same bits at any thread count.

use crate::samples::canonical_digest;
use crate::MATURITY;
use mantra_authoring::{apply_operations, CallSite, Gate, NetworkEdit, TransformOperation};
use mantra_data::replication::resample_subjects;
use mantra_data::{compile_event_document, semantic_fingerprint, CanonicalEventDocument};
use mantra_fit::posterior_sampling::{
    held_out_density, HeldOutDensityReport, HeldOutDensityRequest, HeldOutParameters,
};
use mantra_fit::uncertainty::compile_with_held;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_interop::checkpoint::{fingerprint, Checkpoint};
use mantra_model::held::{HeldParameterRequest, HeldTarget};
use mantra_model::networks::{NetworkDeclaration, WeightSlot};
use mantra_model::{ModelPackage, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

pub const REPLAY_REQUEST_SCHEMA: &str = "mantra.network-replay-request/v1alpha1";
pub const NETWORK_PROPOSALS_SCHEMA: &str = "mantra.network-proposals/v1alpha1";
pub const REPLAY_REPORT_SCHEMA: &str = "mantra.network-replay-report/v1alpha1";

/// What every proposal is held to, fixed before the first one is read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplayRequest {
    pub schema_version: String,
    /// The parent package's digest (`package_hash` of `mantra model check`).
    pub parent_digest: String,
    /// The one network a proposal may declare.
    pub network: String,
    /// The expressions a proposal may write.
    pub call_sites: Vec<CallSite>,
    pub limits: NetworkLimits,
    /// Attempts, whatever becomes of each.
    pub trials: usize,
    pub split: SubjectSplit,
    pub fit: ReplayFit,
    /// The density the visible and the hidden subjects are scored by.
    pub scoring: HeldOutDensityRequest,
    pub selection: ReplaySelection,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkLimits {
    /// Dense layers, the output layer included.
    pub layers: usize,
    /// Units over every layer.
    pub units: usize,
    /// Slots that are not the constant zero.
    pub nonzero_slots: usize,
}

/// Every subject of the events, in exactly one part.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectSplit {
    /// Fitted.
    pub train: Vec<String>,
    /// Scored after each fit; what the choice is made on.
    pub visible: Vec<String>,
    /// Scored once, after the choice.
    pub hidden: Vec<String>,
}

/// The `LaplaceContinuous` fit of the baseline and of every candidate. With nothing named to
/// estimate it is the fully specified control: every model is scored at the values it declares.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplayFit {
    /// The population parameters estimated. Every other one, and every parameter a network slot
    /// names, is held at the parent's value.
    pub parameters: Vec<String>,
    /// The random-effect blocks whose covariance is estimated; the others are held.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub random_effect_blocks: Vec<String>,
    pub max_iterations: usize,
}

/// The rule that chooses among scored candidates, in nats summed over the visible subjects.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplaySelection {
    /// The least gain over the baseline that is worth a network.
    pub minimum_gain: f64,
    /// Candidates this close to the best are tied: the fewest nonzero slots, then the lowest
    /// package digest, is taken.
    pub tie_margin: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkProposals {
    pub schema_version: String,
    /// In the order they are attempted.
    pub proposals: Vec<NetworkProposal>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkProposal {
    pub id: String,
    pub hypothesis: String,
    /// What each unit of the network is for: one entry per unit.
    pub units: Vec<UnitPurpose>,
    /// The `mantra.network-edit/v1alpha1`, read when it is attempted: one that does not parse is
    /// that attempt's rejection.
    #[schemars(with = "NetworkEdit")]
    pub edit: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnitPurpose {
    /// Counted from 1, as a weight's id counts them.
    pub layer: usize,
    /// Counted from 0.
    pub unit: usize,
    pub purpose: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AttemptStatus {
    /// The edit was not applied, or is outside what the request allows.
    Rejected,
    /// The edited package is one already attempted, or the parent.
    Duplicate,
    FitFailed,
    NotConverged,
    /// A visible subject has no density, or the density is not qualified.
    ScoringFailed,
    /// Scored, and short of the minimum gain.
    InsufficientGain,
    /// Scored, and eligible.
    Accepted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Estimate {
    pub id: String,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplayFitRecord {
    pub objective: f64,
    pub converged: bool,
    pub iterations: usize,
    pub failed_subjects: usize,
    /// The parameters the request frees.
    pub estimates: Vec<Estimate>,
    pub boundary_diagnostics: Vec<String>,
}

/// One package fitted and scored, or the reason it was not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Evaluation {
    pub fit: Option<ReplayFitRecord>,
    /// The visible subjects' density. Its sum is absent while any subject failed.
    pub visible: Option<HeldOutDensityReport>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Attempt {
    /// From 0, in the order the trials were spent.
    pub attempt: usize,
    pub proposal: String,
    pub proposal_digest: String,
    /// The edited package; none where the edit was not applied.
    pub package_digest: Option<String>,
    pub status: AttemptStatus,
    pub reason: Option<String>,
    pub nonzero_slots: Option<usize>,
    pub evaluation: Evaluation,
    /// The visible log density over the baseline's, in nats; higher is better.
    pub gain: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplayChoice {
    /// The chosen proposal; none retains the baseline.
    pub selected: Option<String>,
    pub attempt: Option<usize>,
    pub reason: String,
    /// The eligible proposals within the tie margin of the best, the best included.
    pub tied: Vec<String>,
}

/// The hidden subjects at the frozen training estimates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HiddenEvaluation {
    pub event_fingerprint: String,
    pub baseline: HeldOutDensityReport,
    pub selected: Option<HeldOutDensityReport>,
    /// The selected candidate's log density over the baseline's; none unless both are qualified
    /// over every hidden subject.
    pub gain: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplayReport {
    pub schema_version: String,
    pub maturity: String,
    /// The objective every package was fitted under.
    pub objective_name: String,
    /// The estimand every package was scored by.
    pub score_estimand: String,
    pub request: ReplayRequest,
    pub proposals_digest: String,
    /// The training and visible subjects' events.
    pub visible_event_fingerprint: String,
    pub baseline: Evaluation,
    pub attempts: Vec<Attempt>,
    /// Proposals the budget did not reach.
    pub not_attempted: Vec<String>,
    pub choice: ReplayChoice,
    /// The digest of the baseline, the attempts and the choice: everything seen before the hidden
    /// subjects were read.
    pub visible_trace_digest: String,
    /// Absent from a run that stopped at the choice: the hidden subjects were not read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden: Option<HiddenEvaluation>,
}

pub struct ReplayInputs<'a> {
    pub parent: &'a ModelPackage,
    pub events: &'a CanonicalEventDocument,
    pub policy: &'a RuntimePolicy,
    /// The NDJSON journal, resumed where it exists.
    pub journal: &'a Path,
    /// Stop at the choice, with the hidden subjects unread and the journal open to more proposals.
    pub visible_only: bool,
}

pub struct ReplayOutcome {
    pub report: ReplayReport,
    /// The chosen package at its training estimates; none where the baseline is retained.
    pub selected: Option<ModelPackage>,
}

/// A line of the journal: the baseline (no attempt number) or one attempt, with the fitted model
/// the hidden subjects are scored at.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    baseline: Option<(Evaluation, Option<String>)>,
    attempt: Option<Attempt>,
    fitted: Option<ScientificModel>,
    /// The visible trace's digest the journal was closed at, before the hidden subjects were read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sealed: Option<String>,
}

const SEAL_KEY: &str = "sealed";
const BASELINE_KEY: &str = "baseline";

impl Entry {
    fn key(&self) -> String {
        if self.sealed.is_some() {
            return SEAL_KEY.into();
        }
        self.attempt
            .as_ref()
            .map_or(BASELINE_KEY.into(), |a| a.attempt.to_string())
    }
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

fn json<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(|e| MantraError::Serialization(e.to_string()))
}

/// The events of `subjects` alone.
fn events_of(
    document: &CanonicalEventDocument,
    subjects: &[&String],
) -> Result<CanonicalEventDocument> {
    let keep: BTreeSet<&String> = subjects.iter().copied().collect();
    let mut seen = BTreeSet::new();
    let draws: Vec<(String, String)> = document
        .records
        .iter()
        .map(|record| &record.subject.0)
        .filter(|id| keep.contains(id) && seen.insert(*id))
        .map(|id| (id.clone(), id.clone()))
        .collect();
    resample_subjects(document, &draws)
}

fn check_split(split: &SubjectSplit, document: &CanonicalEventDocument) -> Result<()> {
    let present: BTreeSet<&String> = document.records.iter().map(|r| &r.subject.0).collect();
    let mut placed: BTreeSet<&String> = BTreeSet::new();
    for (part, subjects) in [
        ("train", &split.train),
        ("visible", &split.visible),
        ("hidden", &split.hidden),
    ] {
        if subjects.is_empty() {
            return Err(invalid(format!("the split's `{part}` part has no subject")));
        }
        for subject in subjects {
            if !present.contains(subject) {
                return Err(invalid(format!(
                    "the split's `{part}` part names subject {subject:?}, which the events do \
                     not hold"
                )));
            }
            if !placed.insert(subject) {
                return Err(invalid(format!(
                    "subject {subject:?} is in the split twice: its parts are disjoint"
                )));
            }
        }
    }
    if let Some(left) = present.difference(&placed).next() {
        return Err(invalid(format!(
            "subject {left:?} of the events is in no part of the split"
        )));
    }
    Ok(())
}

impl ReplayRequest {
    fn check(&self, parent: &ModelPackage, events: &CanonicalEventDocument) -> Result<()> {
        if self.schema_version != REPLAY_REQUEST_SCHEMA {
            return Err(invalid(format!(
                "the replay request declares schema {:?}, not {REPLAY_REQUEST_SCHEMA:?}",
                self.schema_version
            )));
        }
        let digest = parent.package_hash()?;
        if !digest.eq_ignore_ascii_case(&self.parent_digest) {
            return Err(invalid(format!(
                "the request was made for the parent with digest {}, and this one's is {digest}",
                self.parent_digest
            )));
        }
        if self.call_sites.is_empty() || self.trials == 0 || self.fit.max_iterations == 0 {
            return Err(invalid(
                "a replay needs a call site, a trial and a fit iteration".into(),
            ));
        }
        for (what, value) in [
            ("minimum_gain", self.selection.minimum_gain),
            ("tie_margin", self.selection.tie_margin),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(invalid(format!("{what} is nonnegative, not {value}")));
            }
        }
        self.scoring.validate()?;
        let model = &parent.scientific_model;
        for id in &self.fit.parameters {
            if !model.parameters.iter().any(|p| p.id.0 == *id) {
                return Err(invalid(format!(
                    "the parent has no parameter {id:?} to estimate"
                )));
            }
            if model
                .networks
                .iter()
                .flat_map(NetworkDeclaration::parameters)
                .any(|slot| slot.0 == *id)
            {
                return Err(invalid(format!(
                    "{id:?} is a network weight: a replay estimates no network slot"
                )));
            }
        }
        for id in &self.fit.random_effect_blocks {
            if !model.random_effects.iter().any(|b| b.id.0 == *id) {
                return Err(invalid(format!(
                    "the parent has no random-effect block {id:?} to estimate"
                )));
            }
        }
        check_split(&self.split, events)
    }

    /// Everything of `model` the fit does not free.
    fn held(&self, model: &ScientificModel) -> Option<HeldParameterRequest> {
        let parameters = model
            .parameters
            .iter()
            .filter(|p| !self.fit.parameters.contains(&p.id.0))
            .map(|p| HeldTarget::Parameter { id: p.id.clone() });
        let blocks = model
            .random_effects
            .iter()
            .filter(|b| !self.fit.random_effect_blocks.contains(&b.id.0))
            .map(|b| HeldTarget::RandomEffectGroup {
                block: b.id.clone(),
                effects: b.effects.clone(),
            });
        let held: Vec<HeldTarget> = parameters.chain(blocks).collect();
        (!held.is_empty()).then(|| HeldParameterRequest::new(held))
    }

    /// The edited package's bytes and its network's nonzero slots, or why the request does not
    /// allow it.
    fn admit(
        &self,
        parent: &[u8],
        proposal: &NetworkProposal,
    ) -> std::result::Result<(ModelPackage, usize), String> {
        let edit: NetworkEdit = serde_json::from_value(proposal.edit.clone())
            .map_err(|e| format!("the edit does not parse: {e}"))?;
        let network = &edit.network;
        if network.id.0 != self.network {
            return Err(format!(
                "the edit declares network `{}`, and the request allows `{}`",
                network.id.0, self.network
            ));
        }
        if let Some(call) = edit
            .calls
            .iter()
            .find(|c| !self.call_sites.contains(&c.site))
        {
            return Err(format!("the request does not allow the {}", call.site));
        }
        let units: usize = network.layers.iter().map(|layer| layer.width).sum();
        let nonzero = network
            .layers
            .iter()
            .flat_map(|layer| layer.weights.iter().chain(&layer.bias))
            .filter(|slot| !matches!(slot, WeightSlot::Constant(value) if *value == 0.0))
            .count();
        for (what, found, limit) in [
            ("layers", network.layers.len(), self.limits.layers),
            ("units", units, self.limits.units),
            ("nonzero slots", nonzero, self.limits.nonzero_slots),
        ] {
            if found > limit {
                return Err(format!(
                    "the network has {found} {what}, over the limit {limit}"
                ));
            }
        }
        if let Some(slot) = network
            .parameters()
            .iter()
            .find(|id| self.fit.parameters.contains(&id.0))
        {
            return Err(format!(
                "a network slot names `{}`, which the request estimates",
                slot.0
            ));
        }
        for (l, layer) in network.layers.iter().enumerate() {
            for unit in 0..layer.width {
                let stated = proposal
                    .units
                    .iter()
                    .filter(|u| (u.layer, u.unit) == (l + 1, unit))
                    .filter(|u| !u.purpose.trim().is_empty())
                    .count();
                if stated != 1 {
                    return Err(format!(
                        "unit {unit} of layer {} has {stated} stated purposes, not one",
                        l + 1
                    ));
                }
            }
        }
        if proposal.units.len() != units {
            return Err("`units` names a unit the network does not have".into());
        }
        let edited = apply_operations(
            parent,
            &[TransformOperation::ApplyNetwork {
                edit: Box::new(edit),
            }],
            Gate::Compile,
        )
        .map_err(|e| e.to_string())?;
        let package: ModelPackage =
            serde_json::from_slice(&edited.bytes).map_err(|e| e.to_string())?;
        if let Some(id) = self.fit.parameters.iter().find(|id| {
            !package
                .scientific_model
                .parameters
                .iter()
                .any(|p| p.id.0 == **id)
        }) {
            return Err(format!(
                "the edited model has no parameter `{id}` to estimate"
            ));
        }
        Ok((package, nonzero))
    }

    /// `model`'s density over `population`, at its own values.
    fn score(
        &self,
        package: &ModelPackage,
        population: &mantra_data::SegmentedPopulation,
        policy: &RuntimePolicy,
    ) -> Result<HeldOutDensityReport> {
        let plan = package.compile()?;
        held_out_density(
            &plan,
            population,
            policy,
            HeldOutParameters::Point,
            &self.scoring,
        )
    }
}

/// The populations a replay computes on before the choice is frozen.
struct Visible<'a> {
    request: &'a ReplayRequest,
    policy: &'a RuntimePolicy,
    train: mantra_data::SegmentedPopulation,
    visible: mantra_data::SegmentedPopulation,
}

/// What became of one package: the evaluation, the fitted model where it is scored, and the
/// status with its reason where it is not.
struct Evaluated {
    evaluation: Evaluation,
    fitted: Option<ScientificModel>,
    failure: Option<(AttemptStatus, String)>,
}

impl Visible<'_> {
    fn evaluate(&self, package: &ModelPackage) -> Evaluated {
        let mut evaluation = Evaluation {
            fit: None,
            visible: None,
        };
        let failed = |evaluation, status, reason| Evaluated {
            evaluation,
            fitted: None,
            failure: Some((status, reason)),
        };
        let held = self.request.held(&package.scientific_model);
        let config = FitConfig {
            max_iterations: self.request.fit.max_iterations,
            ..FitConfig::default()
        };
        let fit = match compile_with_held(package, held.as_ref(), &self.train).and_then(|plan| {
            fit_with_optimizer(OptimizerKind::Rtr, &plan, &self.train, self.policy, &config)
        }) {
            Ok(fit) => fit,
            Err(error) => return failed(evaluation, AttemptStatus::FitFailed, error.to_string()),
        };
        let value = |id: &String| {
            fit.model
                .parameters
                .iter()
                .find(|p| p.id == SemanticId(id.clone()))
                .map(|p| Estimate {
                    id: id.clone(),
                    value: p.value,
                })
        };
        let failed_subjects = fit.population_evaluation.failed_subjects;
        evaluation.fit = Some(ReplayFitRecord {
            objective: fit.objective,
            converged: fit.converged,
            iterations: fit.iterations.len(),
            failed_subjects,
            estimates: self
                .request
                .fit
                .parameters
                .iter()
                .filter_map(value)
                .collect(),
            boundary_diagnostics: fit.boundary_diagnostics.clone(),
        });
        if failed_subjects > 0 {
            let reason = format!("{failed_subjects} training subjects failed at the estimates");
            return failed(evaluation, AttemptStatus::FitFailed, reason);
        }
        if !fit.converged {
            let reason = format!(
                "the fit did not converge in {} iterations",
                self.request.fit.max_iterations
            );
            return failed(evaluation, AttemptStatus::NotConverged, reason);
        }
        let mut at = package.clone();
        at.scientific_model = fit.model;
        let report = match self.request.score(&at, &self.visible, self.policy) {
            Ok(report) => report,
            Err(error) => {
                return failed(evaluation, AttemptStatus::ScoringFailed, error.to_string())
            }
        };
        let scored = report.qualified && report.log_predictive_density.is_some();
        let mut reasons: Vec<String> = report
            .failures
            .iter()
            .map(|f| format!("subject {}: {}", f.subject.0, f.message))
            .collect();
        reasons.extend(report.reasons.iter().cloned());
        evaluation.visible = Some(report);
        if !scored {
            return failed(evaluation, AttemptStatus::ScoringFailed, reasons.join("; "));
        }
        Evaluated {
            evaluation,
            fitted: Some(at.scientific_model),
            failure: None,
        }
    }
}

fn density(evaluation: &Evaluation) -> Option<f64> {
    evaluation
        .visible
        .as_ref()
        .filter(|report| report.qualified)
        .and_then(|report| report.log_predictive_density)
}

/// The rule of [`ReplaySelection`] over the attempts.
fn choose(attempts: &[Attempt], rule: &ReplaySelection) -> ReplayChoice {
    let eligible: Vec<(&Attempt, f64)> = attempts
        .iter()
        .filter(|a| a.status == AttemptStatus::Accepted)
        .filter_map(|a| a.gain.map(|gain| (a, gain)))
        .collect();
    let Some(best) = eligible.iter().map(|(_, gain)| *gain).reduce(f64::max) else {
        return ReplayChoice {
            selected: None,
            attempt: None,
            reason: format!(
                "the baseline is retained: none of {} attempts was fitted, scored on every \
                 visible subject and at least {} nats better",
                attempts.len(),
                rule.minimum_gain
            ),
            tied: Vec::new(),
        };
    };
    let tied: Vec<&Attempt> = eligible
        .iter()
        .filter(|(_, gain)| best - gain <= rule.tie_margin)
        .map(|(attempt, _)| *attempt)
        .collect();
    let chosen = tied
        .iter()
        .min_by(|a, b| {
            (a.nonzero_slots, &a.package_digest).cmp(&(b.nonzero_slots, &b.package_digest))
        })
        .expect("the best candidate is tied with itself");
    ReplayChoice {
        selected: Some(chosen.proposal.clone()),
        attempt: Some(chosen.attempt),
        reason: match tied.len() {
            1 => "the highest visible density".into(),
            count => format!(
                "{count} candidates within {} nats of the best; fewest nonzero slots, then the \
                 lowest digest",
                rule.tie_margin
            ),
        },
        tied: tied.iter().map(|a| a.proposal.clone()).collect(),
    }
}

/// Holds a script to the attempts the journal already spent: each one's proposal is where it was,
/// unchanged, and a sealed journal's script is the whole of what it was sealed with.
fn check_script(
    journal: &Checkpoint<Entry>,
    request: &ReplayRequest,
    proposals: &NetworkProposals,
) -> Result<()> {
    let script = &proposals.proposals;
    let mut spent = 0;
    while let Some(attempt) = journal
        .completed(&spent.to_string())
        .and_then(|entry| entry.attempt)
    {
        match script.get(spent) {
            Some(proposal) if canonical_digest(proposal) == attempt.proposal_digest => spent += 1,
            found => {
                return Err(invalid(format!(
                    "the journal spent trial {spent} on proposal {:?}, and the script's is {}: a \
                     script may only grow",
                    attempt.proposal,
                    found.map_or("missing".into(), |p| format!("another, {:?}", p.id)),
                )))
            }
        }
    }
    let asked = script.len().min(request.trials);
    if journal.completed(SEAL_KEY).is_some() && asked > spent {
        return Err(invalid(format!(
            "the journal was sealed after {spent} trials, when the hidden subjects were read; no \
             proposal is tried after that"
        )));
    }
    Ok(())
}

/// Runs `proposals` in order under `request`, resuming the journal where it exists.
pub fn replay(
    inputs: &ReplayInputs<'_>,
    request: &ReplayRequest,
    proposals: &NetworkProposals,
) -> Result<ReplayOutcome> {
    request.check(inputs.parent, inputs.events)?;
    if proposals.schema_version != NETWORK_PROPOSALS_SCHEMA {
        return Err(invalid(format!(
            "the proposals declare schema {:?}, not {NETWORK_PROPOSALS_SCHEMA:?}",
            proposals.schema_version
        )));
    }
    let mut ids = BTreeSet::new();
    if let Some(twice) = proposals.proposals.iter().find(|p| !ids.insert(&p.id)) {
        return Err(invalid(format!("two proposals are named {:?}", twice.id)));
    }

    let split = &request.split;
    let seen: Vec<&String> = split.train.iter().chain(&split.visible).collect();
    let visible_events = events_of(inputs.events, &seen)?;
    let visible_event_fingerprint = semantic_fingerprint(&visible_events)?;
    let part = |subjects: &[String]| -> Result<mantra_data::SegmentedPopulation> {
        compile_event_document(&events_of(
            inputs.events,
            &subjects.iter().collect::<Vec<_>>(),
        )?)
    };
    let work = Visible {
        request,
        policy: inputs.policy,
        train: part(&split.train)?,
        visible: part(&split.visible)?,
    };
    // How a result is computed never changes it, so a journal is resumed under any thread count.
    let policy = RuntimePolicy {
        num_threads: None,
        ..inputs.policy.clone()
    };
    let bound = fingerprint(&[
        env!("CARGO_PKG_VERSION").as_bytes(),
        canonical_digest(request).as_bytes(),
        visible_event_fingerprint.as_bytes(),
        &json(&policy)?,
    ]);
    let journal = Checkpoint::open(inputs.journal, Some(&bound), Entry::key)?;
    check_script(&journal, request, proposals)?;
    // A finished entry is what the journal says it is, whether this run wrote it or an earlier one.
    let settle = |key: &str, compute: &dyn Fn() -> Entry| -> Result<Entry> {
        if let Some(done) = journal.completed(key) {
            return Ok(done);
        }
        let entry = compute();
        journal.record(&entry)?;
        serde_json::from_slice(&json(&entry)?)
            .map_err(|e| MantraError::Serialization(e.to_string()))
    };

    let first = settle(BASELINE_KEY, &|| {
        let done = work.evaluate(inputs.parent);
        Entry {
            baseline: Some((done.evaluation, done.failure.map(|(_, why)| why))),
            attempt: None,
            fitted: done.fitted,
            sealed: None,
        }
    })?;
    let (baseline, failure) = first
        .baseline
        .ok_or_else(|| invalid("the journal's baseline entry holds none".into()))?;
    let (Some(reference), Some(baseline_model)) = (density(&baseline), first.fitted) else {
        return Err(invalid(format!(
            "the baseline has no score to measure a gain from: {}",
            failure.unwrap_or_default()
        )));
    };

    let parent_bytes = json(inputs.parent)?;
    let mut attempts: Vec<Attempt> = Vec::new();
    let mut fitted: Vec<Option<ScientificModel>> = Vec::new();
    for (index, proposal) in proposals.proposals.iter().take(request.trials).enumerate() {
        let entry = settle(&index.to_string(), &|| {
            attempt_one(&work, &parent_bytes, index, proposal, &attempts, reference)
        })?;
        attempts.push(
            entry
                .attempt
                .ok_or_else(|| invalid(format!("the journal's entry {index} holds no attempt")))?,
        );
        fitted.push(entry.fitted);
    }
    let choice = choose(&attempts, &request.selection);
    let visible_trace_digest = canonical_digest(&(&baseline, &attempts, &choice));

    let selected = choice.attempt.map(|index| {
        let mut package = inputs.parent.clone();
        package.scientific_model = fitted[index]
            .clone()
            .expect("an accepted attempt holds its fitted model");
        package
    });
    let report = |hidden: Option<HiddenEvaluation>, score_estimand: String| ReplayReport {
        schema_version: REPLAY_REPORT_SCHEMA.into(),
        maturity: MATURITY.into(),
        objective_name: mantra_model::quadrature::LAPLACE_CONTINUOUS_NAME.into(),
        score_estimand,
        request: request.clone(),
        proposals_digest: canonical_digest(proposals),
        visible_event_fingerprint: visible_event_fingerprint.clone(),
        baseline: baseline.clone(),
        not_attempted: proposals
            .proposals
            .iter()
            .skip(request.trials)
            .map(|p| p.id.clone())
            .collect(),
        attempts: attempts.clone(),
        choice: choice.clone(),
        visible_trace_digest: visible_trace_digest.clone(),
        hidden,
    };
    let estimand = baseline
        .visible
        .as_ref()
        .map(|visible| visible.estimand.clone())
        .unwrap_or_default();
    if inputs.visible_only {
        return Ok(ReplayOutcome {
            report: report(None, estimand),
            selected,
        });
    }
    settle(SEAL_KEY, &|| Entry {
        baseline: None,
        attempt: None,
        fitted: None,
        sealed: Some(visible_trace_digest.clone()),
    })?;

    // The choice is frozen: the hidden subjects are read from here on.
    let hidden_events = events_of(inputs.events, &split.hidden.iter().collect::<Vec<_>>())?;
    let hidden_population = compile_event_document(&hidden_events)?;
    let mut at = inputs.parent.clone();
    at.scientific_model = baseline_model;
    let hidden_baseline = request.score(&at, &hidden_population, inputs.policy)?;
    let hidden_selected = selected
        .as_ref()
        .map(|package| request.score(package, &hidden_population, inputs.policy))
        .transpose()?;
    let qualified =
        |report: &HeldOutDensityReport| report.log_predictive_density.filter(|_| report.qualified);
    let gain = hidden_selected
        .as_ref()
        .and_then(qualified)
        .zip(qualified(&hidden_baseline))
        .map(|(candidate, base)| candidate - base);
    Ok(ReplayOutcome {
        report: report(
            Some(HiddenEvaluation {
                event_fingerprint: semantic_fingerprint(&hidden_events)?,
                baseline: hidden_baseline,
                selected: hidden_selected,
                gain,
            }),
            estimand,
        ),
        selected,
    })
}

/// One trial: `proposal` applied, compared with the attempts before it, fitted and scored.
fn attempt_one(
    work: &Visible<'_>,
    parent: &[u8],
    index: usize,
    proposal: &NetworkProposal,
    before: &[Attempt],
    reference: f64,
) -> Entry {
    let request = work.request;
    let mut attempt = Attempt {
        attempt: index,
        proposal: proposal.id.clone(),
        proposal_digest: canonical_digest(proposal),
        package_digest: None,
        status: AttemptStatus::Rejected,
        reason: None,
        nonzero_slots: None,
        evaluation: Evaluation {
            fit: None,
            visible: None,
        },
        gain: None,
    };
    let entry = |attempt, fitted| Entry {
        baseline: None,
        attempt: Some(attempt),
        fitted,
        sealed: None,
    };
    let admitted = request
        .admit(parent, proposal)
        .and_then(|(package, slots)| {
            let digest = package.canonical_digest().map_err(|e| e.to_string())?;
            Ok((package, slots, digest))
        });
    let (package, slots, digest) = match admitted {
        Ok(admitted) => admitted,
        Err(reason) => {
            attempt.reason = Some(reason);
            return entry(attempt, None);
        }
    };
    let same = if digest.eq_ignore_ascii_case(&request.parent_digest) {
        Some("the parent".to_string())
    } else {
        before
            .iter()
            .find(|a| a.package_digest.as_deref() == Some(&digest))
            .map(|a| format!("attempt {} (`{}`)", a.attempt, a.proposal))
    };
    attempt.package_digest = Some(digest);
    attempt.nonzero_slots = Some(slots);
    if let Some(same) = same {
        attempt.status = AttemptStatus::Duplicate;
        attempt.reason = Some(format!("the edited package is that of {same}"));
        return entry(attempt, None);
    }
    let done = work.evaluate(&package);
    attempt.evaluation = done.evaluation;
    if let Some((status, reason)) = done.failure {
        attempt.status = status;
        attempt.reason = Some(reason);
        return entry(attempt, None);
    }
    let gain = density(&attempt.evaluation).map(|value| value - reference);
    attempt.gain = gain;
    let least = request.selection.minimum_gain;
    if gain.is_some_and(|gain| gain >= least) {
        attempt.status = AttemptStatus::Accepted;
    } else {
        attempt.status = AttemptStatus::InsufficientGain;
        attempt.reason = Some(format!("the gain is under the declared minimum {least}"));
    }
    entry(attempt, done.fitted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scored(proposal: &str, gain: f64, slots: usize, digest: &str) -> Attempt {
        Attempt {
            attempt: 0,
            proposal: proposal.into(),
            proposal_digest: String::new(),
            package_digest: Some(digest.into()),
            status: AttemptStatus::Accepted,
            reason: None,
            nonzero_slots: Some(slots),
            evaluation: Evaluation {
                fit: None,
                visible: None,
            },
            gain: Some(gain),
        }
    }

    #[test]
    fn a_tie_goes_to_the_smaller_network_and_then_to_the_lower_digest() {
        let mut attempts = vec![
            scored("best", 3.0, 5, "a"),
            scored("small", 2.8, 2, "c"),
            scored("small-too", 2.7, 2, "b"),
            scored("smallest", 1.0, 1, "0"),
        ];
        let choose_at = |attempts: &[Attempt], tie_margin| {
            choose(
                attempts,
                &ReplaySelection {
                    minimum_gain: 0.5,
                    tie_margin,
                },
            )
        };
        assert_eq!(choose_at(&attempts, 0.0).selected.unwrap(), "best");
        let tied = choose_at(&attempts, 0.5);
        assert_eq!(tied.selected.unwrap(), "small-too");
        assert_eq!(tied.tied, ["best", "small", "small-too"]);
        // An attempt that is not eligible is no candidate, however it scored.
        attempts[0].status = AttemptStatus::ScoringFailed;
        assert_eq!(choose_at(&attempts, 0.0).selected.unwrap(), "small");
    }
}
