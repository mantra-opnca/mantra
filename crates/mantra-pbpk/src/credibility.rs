//! `mantra.pbpk-credibility-plan/v1alpha1` and `mantra.pbpk-credibility-report/v1alpha1`
//! (issue #342): a plan states the context of use, the model's risk, and the verification and
//! validation activities with their criteria before any result is read; the report records each
//! activity's outcome under its category, and states what it is not.

use crate::audit;
use crate::compile::Compiled;
use crate::compound::check_id;
use crate::model::PbpkModel;
use crate::protocol::PbpkProtocol;
use crate::refuse;
use crate::system::PbpkSystem;
use crate::trial::{self, TrialInputs, TrialReport};
use crate::{digest_of, NOT_AN_ENDORSEMENT};
use mantra_model::RuntimePolicy;
use mantra_qsp::protocol::ContextOfUse;
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const CREDIBILITY_PLAN_SCHEMA: &str = "mantra.pbpk-credibility-plan/v1alpha1";
pub const CREDIBILITY_REPORT_SCHEMA: &str = "mantra.pbpk-credibility-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CredibilityPlan {
    pub schema_version: String,
    pub id: String,
    pub context_of_use: ContextOfUse,
    pub model_risk: ModelRisk,
    pub verification: Vec<VerificationActivity>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub validation: Vec<ValidationActivity>,
    /// Where the model's evidence applies, in the plan's own words.
    pub applicability: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelRisk {
    /// How much the model's answer influences the decision.
    pub influence: RiskLevel,
    /// What a wrong decision costs.
    pub consequence: RiskLevel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RiskLevel {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
// No `deny_unknown_fields`: serde does not support it beside `flatten`; the flattened
// check refuses unknown fields itself.
pub struct VerificationActivity {
    pub id: String,
    #[serde(flatten)]
    pub check: VerificationCheck,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum VerificationCheck {
    /// The mass ledger of every compound stays within `tolerance` of the dose along each arm of
    /// the protocol, read from the states on a grid of `step`.
    MassConservation { tolerance: f64, step: f64 },
    /// The system's organ flows sum to the cardiac output within the system's tolerance.
    FlowBalance,
    /// Every unit of the compiled plan is verified.
    UnitAudit,
    /// The plan carries the compiler's proof that the derivatives are the reactions' `N v`.
    ReactionProof,
    /// The trial's bytes are the same at each of the listed thread counts.
    Reproducibility { threads: Vec<usize> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
// No `deny_unknown_fields`: serde does not support it beside `flatten`; the flattened
// check refuses unknown fields itself.
pub struct ValidationActivity {
    pub id: String,
    #[serde(flatten)]
    pub check: ValidationCheck,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ValidationCheck {
    /// The typical subject's exposure metric in an arm lies within `fold` of an observed value.
    ExposureWithinFold {
        arm: String,
        metric: String,
        observed: f64,
        fold: f64,
    },
    /// At least `fraction_required` of the observed concentrations lie within `fold` of the
    /// typical subject's prediction at their times.
    ConcentrationsWithinFold {
        arm: String,
        observation: String,
        observed: Vec<ObservedPoint>,
        fold: f64,
        fraction_required: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservedPoint {
    pub time: f64,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CredibilityReport {
    pub schema_version: String,
    pub plan: String,
    pub plan_digest: String,
    pub model_semantic_hash: String,
    pub protocol: String,
    pub context_of_use: ContextOfUse,
    pub model_risk: ModelRisk,
    pub applicability: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub limitations: Vec<String>,
    pub results: Vec<ActivityResult>,
    pub summary: Summary,
    /// What this report is not.
    pub statement: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ActivityResult {
    pub id: String,
    pub category: Category,
    pub kind: String,
    pub status: Status,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    /// The code solves the declared equations.
    Verification,
    /// The declared equations agree with observations, within the plan's criterion.
    Validation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Held,
    Failed,
    NotRun,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Summary {
    pub verification_held: usize,
    pub verification_failed: usize,
    pub validation_held: usize,
    pub validation_failed: usize,
    pub not_run: usize,
}

impl CredibilityPlan {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != CREDIBILITY_PLAN_SCHEMA {
            return Err(refuse(format!(
                "credibility plan `{}`: schema_version `{}` is not `{CREDIBILITY_PLAN_SCHEMA}`",
                self.id, self.schema_version
            )));
        }
        check_id(&self.id, "credibility plan")?;
        if self.context_of_use.question.trim().is_empty() {
            return Err(refuse(format!(
                "credibility plan `{}`: context_of_use.question is blank",
                self.id
            )));
        }
        if self.applicability.trim().is_empty() {
            return Err(refuse(format!(
                "credibility plan `{}`: applicability is blank",
                self.id
            )));
        }
        if self.verification.is_empty() {
            return Err(refuse(format!(
                "credibility plan `{}`: no verification activity",
                self.id
            )));
        }
        let mut ids = BTreeSet::new();
        for v in &self.verification {
            check_id(&v.id, &format!("credibility plan `{}` activity", self.id))?;
            if !ids.insert(v.id.clone()) {
                return Err(refuse(format!(
                    "credibility plan `{}`: activity `{}` is declared twice",
                    self.id, v.id
                )));
            }
            match &v.check {
                VerificationCheck::MassConservation { tolerance, step } => {
                    if !(tolerance.is_finite() && *tolerance > 0.0) {
                        return Err(refuse(format!(
                            "credibility plan `{}`: `{}` tolerance {tolerance} is not positive",
                            self.id, v.id
                        )));
                    }
                    if !(step.is_finite() && *step > 0.0) {
                        return Err(refuse(format!(
                            "credibility plan `{}`: `{}` step {step} is not positive",
                            self.id, v.id
                        )));
                    }
                }
                VerificationCheck::Reproducibility { threads }
                    if threads.len() < 2 || threads.contains(&0) =>
                {
                    return Err(refuse(format!(
                        "credibility plan `{}`: `{}` needs at least two positive thread counts",
                        self.id, v.id
                    )));
                }
                _ => {}
            }
        }
        for v in &self.validation {
            check_id(&v.id, &format!("credibility plan `{}` activity", self.id))?;
            if !ids.insert(v.id.clone()) {
                return Err(refuse(format!(
                    "credibility plan `{}`: activity `{}` is declared twice",
                    self.id, v.id
                )));
            }
            match &v.check {
                ValidationCheck::ExposureWithinFold { observed, fold, .. } => {
                    if !(observed.is_finite() && *observed > 0.0) {
                        return Err(refuse(format!(
                            "credibility plan `{}`: `{}` observed {observed} is not positive",
                            self.id, v.id
                        )));
                    }
                    if !(fold.is_finite() && *fold > 1.0) {
                        return Err(refuse(format!(
                            "credibility plan `{}`: `{}` fold {fold} is not above one",
                            self.id, v.id
                        )));
                    }
                }
                ValidationCheck::ConcentrationsWithinFold {
                    observed,
                    fold,
                    fraction_required,
                    ..
                } => {
                    if observed.is_empty() {
                        return Err(refuse(format!(
                            "credibility plan `{}`: `{}` has no observed point",
                            self.id, v.id
                        )));
                    }
                    if observed
                        .iter()
                        .any(|p| !(p.value.is_finite() && p.value > 0.0 && p.time.is_finite()))
                    {
                        return Err(refuse(format!(
                            "credibility plan `{}`: `{}` has an observed point that is not a \
                             positive finite value at a finite time",
                            self.id, v.id
                        )));
                    }
                    if !(fold.is_finite() && *fold > 1.0) {
                        return Err(refuse(format!(
                            "credibility plan `{}`: `{}` fold {fold} is not above one",
                            self.id, v.id
                        )));
                    }
                    if !(0.0..=1.0).contains(fraction_required) {
                        return Err(refuse(format!(
                            "credibility plan `{}`: `{}` fraction_required {fraction_required} \
                             is not in [0, 1]",
                            self.id, v.id
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

/// What the evaluation reads.
pub struct CredibilityInputs<'a> {
    pub system: &'a PbpkSystem,
    pub model: &'a PbpkModel,
    pub compounds: &'a [crate::compound::PbpkCompound],
    pub compiled: &'a Compiled,
    pub protocol: &'a PbpkProtocol,
    pub policy: &'a RuntimePolicy,
}

/// Evaluates every activity of the plan.
pub fn evaluate(
    plan: &CredibilityPlan,
    inputs: &CredibilityInputs<'_>,
) -> Result<CredibilityReport> {
    plan.validate()?;
    inputs.protocol.validate_against(inputs.model)?;
    // Every validation activity names an arm and a metric or observation the protocol and the
    // model declare; a name they do not is refused before anything runs.
    for activity in &plan.validation {
        let (arm, what, declared) = match &activity.check {
            ValidationCheck::ExposureWithinFold { arm, metric, .. } => (
                arm,
                format!("metric `{metric}`"),
                inputs
                    .protocol
                    .exposure_metrics
                    .iter()
                    .any(|m| &m.id == metric),
            ),
            ValidationCheck::ConcentrationsWithinFold {
                arm, observation, ..
            } => (
                arm,
                format!("observation `{observation}`"),
                inputs.model.observation(observation).is_some(),
            ),
        };
        if inputs.protocol.arm(arm).is_none() {
            return Err(refuse(format!(
                "credibility plan `{}`: `{}` reads arm `{arm}`, which protocol `{}` does not declare",
                plan.id, activity.id, inputs.protocol.id
            )));
        }
        if !declared {
            return Err(refuse(format!(
                "credibility plan `{}`: `{}` reads {what}, which is not declared",
                plan.id, activity.id
            )));
        }
    }
    let mut results = Vec::new();
    let trial_inputs = TrialInputs {
        system: inputs.system,
        model: inputs.model,
        compounds: inputs.compounds,
        compiled: inputs.compiled,
        protocol: inputs.protocol,
        ledger: None,
        policy: inputs.policy,
    };
    // The typical-subject trial every validation activity and the reproducibility check read.
    let mut typical: Option<TrialReport> = None;
    let needs_trial = plan
        .validation
        .iter()
        .any(|v| matches!(v.check, ValidationCheck::ExposureWithinFold { .. }))
        || plan
            .verification
            .iter()
            .any(|v| matches!(v.check, VerificationCheck::Reproducibility { .. }));
    if needs_trial {
        typical = Some(trial::run(&trial_inputs)?);
    }
    for activity in &plan.verification {
        let (status, detail, evidence) = match &activity.check {
            VerificationCheck::FlowBalance => {
                let flows = audit::flow_audit(inputs.system)?;
                (
                    if flows.balanced {
                        Status::Held
                    } else {
                        Status::Failed
                    },
                    format!(
                        "organ flows sum to {} {} against a cardiac output of {} {} (relative \
                         imbalance {:.3e}, tolerance {:.1e})",
                        flows.organ_flow_total,
                        flows.unit,
                        flows.cardiac_output,
                        flows.unit,
                        flows.relative_imbalance,
                        flows.tolerance
                    ),
                    Some(serde_json::to_value(&flows).map_err(|e| refuse(e.to_string()))?),
                )
            }
            VerificationCheck::UnitAudit => {
                let units = audit::unit_audit(inputs.compiled);
                (
                    if units.verified {
                        Status::Held
                    } else {
                        Status::Failed
                    },
                    if units.verified {
                        "every unit of the compiled plan is verified".to_string()
                    } else {
                        format!("unverified: {}", units.unverified.join(", "))
                    },
                    Some(serde_json::to_value(&units).map_err(|e| refuse(e.to_string()))?),
                )
            }
            VerificationCheck::ReactionProof => {
                let reactions = audit::reaction_audit(inputs.compiled);
                (
                    if reactions.proved {
                        Status::Held
                    } else {
                        Status::Failed
                    },
                    format!(
                        "{} states, {} reactions; derivatives proved equal to N v: {}",
                        reactions.states, reactions.reactions, reactions.proved
                    ),
                    Some(serde_json::to_value(&reactions).map_err(|e| refuse(e.to_string()))?),
                )
            }
            VerificationCheck::MassConservation { tolerance, step } => {
                let mut worst = 0.0f64;
                let mut failed_rows = 0usize;
                let mut arms = Vec::new();
                for arm in &inputs.protocol.arms {
                    if arm.perpetrator.is_some() {
                        continue;
                    }
                    let population = trial::typical_population(&trial_inputs, arm, None)?;
                    let end = inputs.protocol.horizon(arm);
                    let ledgers = audit::mass_ledgers(
                        inputs.compiled,
                        &population,
                        0.0,
                        end,
                        *step,
                        inputs.policy,
                    )?;
                    for ledger in ledgers {
                        worst = worst.max(ledger.max_relative_residual);
                        failed_rows += ledger.failed_rows;
                        arms.push(serde_json::json!({
                            "arm": arm.id,
                            "compound": ledger.compound,
                            "max_relative_residual": ledger.max_relative_residual,
                            "rows": ledger.rows.len(),
                            "failed_rows": ledger.failed_rows,
                        }));
                    }
                }
                let held = worst <= *tolerance && failed_rows == 0 && !arms.is_empty();
                (
                    if held { Status::Held } else { Status::Failed },
                    format!(
                        "largest relative mass-ledger residual {worst:.3e} against a tolerance of \
                         {tolerance:.1e}; {failed_rows} rows could not be read"
                    ),
                    Some(serde_json::json!({"arms": arms, "worst": worst})),
                )
            }
            VerificationCheck::Reproducibility { threads } => {
                let mut digests = Vec::new();
                for t in threads {
                    let mut policy = inputs.policy.clone();
                    policy.num_threads = Some(*t);
                    let report = trial::run(&TrialInputs {
                        policy: &policy,
                        ..trial_inputs
                    })?;
                    digests.push((*t, trial::result_digest(&report)?));
                }
                let same = digests.windows(2).all(|w| w[0].1 == w[1].1);
                (
                    if same { Status::Held } else { Status::Failed },
                    format!(
                        "trial result digests at {} threads: {}",
                        threads
                            .iter()
                            .map(|t| t.to_string())
                            .collect::<Vec<_>>()
                            .join(", "),
                        if same { "identical" } else { "different" }
                    ),
                    Some(serde_json::json!(digests)),
                )
            }
        };
        results.push(ActivityResult {
            id: activity.id.clone(),
            category: Category::Verification,
            kind: kind_name(
                &serde_json::to_value(&activity.check).map_err(|e| refuse(e.to_string()))?,
            ),
            status,
            detail,
            evidence,
        });
    }
    for activity in &plan.validation {
        let (status, detail, evidence) = match &activity.check {
            ValidationCheck::ExposureWithinFold {
                arm,
                metric,
                observed,
                fold,
            } => {
                let report = typical.as_ref().expect("built above");
                let predicted = report
                    .metrics
                    .iter()
                    .find(|m| {
                        &m.arm == arm && &m.metric == metric && m.subject == trial::TYPICAL_SUBJECT
                    })
                    .and_then(|m| m.value);
                match predicted {
                    Some(p) => {
                        let ratio = p / observed;
                        let held = ratio >= 1.0 / fold && ratio <= *fold;
                        (
                            if held { Status::Held } else { Status::Failed },
                            format!(
                                "predicted {p} against observed {observed}: ratio {ratio:.4}, \
                                 criterion [{:.4}, {fold}]",
                                1.0 / fold
                            ),
                            Some(
                                serde_json::json!({"predicted": p, "observed": observed, "ratio": ratio}),
                            ),
                        )
                    }
                    None => (
                        Status::NotRun,
                        format!(
                            "metric `{metric}` of arm `{arm}` has no value for the typical subject"
                        ),
                        None,
                    ),
                }
            }
            ValidationCheck::ConcentrationsWithinFold {
                arm,
                observation,
                observed,
                fold,
                fraction_required,
            } => {
                let arm_decl = inputs.protocol.arm(arm).ok_or_else(|| {
                    refuse(format!(
                        "credibility plan `{}`: `{}` reads arm `{arm}`, which the protocol does not \
                         declare",
                        plan.id, activity.id
                    ))
                })?;
                if inputs.model.observation(observation).is_none() {
                    return Err(refuse(format!(
                        "credibility plan `{}`: `{}` reads observation `{observation}`, which the \
                         model does not declare",
                        plan.id, activity.id
                    )));
                }
                let times: Vec<f64> = observed.iter().map(|p| p.time).collect();
                let predictions =
                    trial::typical_predictions(&trial_inputs, arm_decl, observation, &times)?;
                let mut within = 0usize;
                let mut rows = Vec::new();
                for (point, predicted) in observed.iter().zip(&predictions) {
                    let ratio = predicted.map(|p| p / point.value);
                    let ok = ratio.is_some_and(|r| r >= 1.0 / fold && r <= *fold);
                    within += ok as usize;
                    rows.push(serde_json::json!({
                        "time": point.time, "observed": point.value, "predicted": predicted, "ratio": ratio, "within": ok
                    }));
                }
                let fraction = within as f64 / observed.len() as f64;
                let held = fraction >= *fraction_required;
                (
                    if held { Status::Held } else { Status::Failed },
                    format!(
                        "{within} of {} observed concentrations within {fold}-fold of the typical \
                         prediction (fraction {fraction:.3}, required {fraction_required})",
                        observed.len()
                    ),
                    Some(serde_json::json!({"points": rows, "fraction": fraction})),
                )
            }
        };
        results.push(ActivityResult {
            id: activity.id.clone(),
            category: Category::Validation,
            kind: kind_name(
                &serde_json::to_value(&activity.check).map_err(|e| refuse(e.to_string()))?,
            ),
            status,
            detail,
            evidence,
        });
    }
    let mut summary = Summary::default();
    for r in &results {
        match (r.category, r.status) {
            (Category::Verification, Status::Held) => summary.verification_held += 1,
            (Category::Verification, Status::Failed) => summary.verification_failed += 1,
            (Category::Validation, Status::Held) => summary.validation_held += 1,
            (Category::Validation, Status::Failed) => summary.validation_failed += 1,
            (_, Status::NotRun) => summary.not_run += 1,
        }
    }
    Ok(CredibilityReport {
        schema_version: CREDIBILITY_REPORT_SCHEMA.into(),
        plan: plan.id.clone(),
        plan_digest: digest_of(plan)?,
        model_semantic_hash: inputs.compiled.package.semantic_hash()?,
        protocol: inputs.protocol.id.clone(),
        context_of_use: plan.context_of_use.clone(),
        model_risk: plan.model_risk.clone(),
        applicability: plan.applicability.clone(),
        limitations: plan.limitations.clone(),
        results,
        summary,
        statement: NOT_AN_ENDORSEMENT.into(),
    })
}

fn kind_name(value: &serde_json::Value) -> String {
    value
        .get("kind")
        .and_then(|k| k.as_str())
        .unwrap_or("unknown")
        .to_string()
}
