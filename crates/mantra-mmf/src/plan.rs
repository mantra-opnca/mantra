//! `mantra.mmf-evidence-plan/v1alpha1`: the criteria, pinned to the request before the results.

use crate::assessment::FindingCode;
use crate::request::{date, nonempty, party, plain_id, sha256_hex, unique, MmfRequest, Party};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MMF_EVIDENCE_PLAN_SCHEMA: &str = "mantra.mmf-evidence-plan/v1alpha1";

/// What a piece of evidence can speak to. Software verification is about the engine and never
/// about a model; every other class needs a run of a model the request pins.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceClass {
    SoftwareVerification,
    ModelEstimation,
    ParameterRecovery,
    PredictiveValidation,
    ExternalValidation,
    SensitivityUncertainty,
    Applicability,
}

impl EvidenceClass {
    pub const ALL: [Self; 7] = [
        Self::SoftwareVerification,
        Self::ModelEstimation,
        Self::ParameterRecovery,
        Self::PredictiveValidation,
        Self::ExternalValidation,
        Self::SensitivityUncertainty,
        Self::Applicability,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::SoftwareVerification => "software_verification",
            Self::ModelEstimation => "model_estimation",
            Self::ParameterRecovery => "parameter_recovery",
            Self::PredictiveValidation => "predictive_validation",
            Self::ExternalValidation => "external_validation",
            Self::SensitivityUncertainty => "sensitivity_uncertainty",
            Self::Applicability => "applicability",
        }
    }

    /// Whether the class is a claim about a model rather than about the software.
    pub fn about_a_model(self) -> bool {
        match self {
            Self::SoftwareVerification => false,
            Self::ModelEstimation
            | Self::ParameterRecovery
            | Self::PredictiveValidation
            | Self::ExternalValidation
            | Self::SensitivityUncertainty
            | Self::Applicability => true,
        }
    }
}

/// A piece of evidence the plan calls for, before it exists. Its position is its place in the
/// execution order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlannedEvidence {
    pub id: String,
    pub class: EvidenceClass,
    /// The planned method in words.
    pub method: String,
    /// The command that makes it, with paths relative to the packet's sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// The planned evidence it reads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<String>,
}

/// A number read from an artifact. The denominators come with it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "quantity", rename_all = "snake_case", deny_unknown_fields)]
pub enum Measure {
    /// A fitted population parameter on its natural scale.
    ParameterEstimate { parameter: String },
    /// Its relative standard error in percent, from the fit's own uncertainty report.
    ParameterRsePercent { parameter: String },
    /// A random effect's shrinkage of the empirical Bayes estimates' SD, in percent.
    EtaShrinkagePercent { effect: String },
    /// Subjects without an evaluation, of all subjects.
    FailedSubjectFraction,
    /// Blocks the conditional-Hessian audit flags or could not audit, of all blocks.
    FlaggedBlockFraction,
    /// Subject tasks of a simulation that failed, of `replicates * subjects`.
    FailedSimulationFraction,
    /// Observed quantiles of a binned VPC outside their simulated interval, of all bins and
    /// quantiles; one with no value on either side stays in the denominator as a finding.
    VpcQuantilesOutsideInterval,
    /// A number a report states, by RFC 6901 pointer, with the pointer of its denominator.
    ReportedValue {
        pointer: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        denominator: Option<String>,
    },
}

/// A property a fit reports of itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FitState {
    Converged,
    AllSubjectsEvaluated,
    AllModeSearchesConverged,
    ConditionalHessianAuditClear,
    UncertaintyQualified,
}

impl FitState {
    pub fn words(self) -> &'static str {
        match self {
            Self::Converged => "the fit converged",
            Self::AllSubjectsEvaluated => "every subject was evaluated",
            Self::AllModeSearchesConverged => "every conditional-mode search converged",
            Self::ConditionalHessianAuditClear => "the conditional-Hessian audit names no block",
            Self::UncertaintyQualified => "the parameter uncertainty is qualified",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Rule {
    /// Met where `lower <= value <= upper`, each bound given or left open.
    Range {
        measure: Measure,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lower: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        upper: Option<f64>,
        /// Fewer units than this leave the criterion indeterminate.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        minimum_denominator: Option<u64>,
    },
    State {
        state: FitState,
    },
    /// Decided by a named person's recorded assertion, never by MANTRA.
    HumanJudgement {
        rule: String,
    },
}

/// A finding the plan accepts in advance for one criterion, with the reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AcceptedFinding {
    pub finding: FindingCode,
    pub rationale: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Criterion {
    pub id: String,
    pub class: EvidenceClass,
    /// The context of use it applies to, by the request's id.
    pub context: String,
    pub statement: String,
    pub rationale: String,
    /// The planned evidence that decides it.
    pub evidence: String,
    pub rule: Rule,
    /// Findings that do not stop it from being met. Any other finding does.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub accepts: Vec<AcceptedFinding>,
}

/// Which results the author had seen when the plan was revised.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResultsSeen {
    /// The author states that no result had been seen.
    None,
    Seen {
        /// Planned evidence ids whose results had been seen.
        evidence: Vec<String>,
        statement: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanRevision {
    /// The SHA-256 of the superseded plan's bytes.
    pub supersedes_sha256: String,
    pub reason: String,
    pub results_seen: ResultsSeen,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "MANTRA Model Master File evidence plan")]
pub struct MmfEvidencePlan {
    /// Always `mantra.mmf-evidence-plan/v1alpha1`.
    pub schema_version: String,
    pub plan_id: String,
    /// 1 for the first plan. A later one says what it supersedes.
    pub version: u32,
    /// `YYYY-MM-DD`. Evidence made before this day must be named as seen.
    pub declared_on: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_by: Option<Party>,
    /// The SHA-256 of the request's bytes.
    pub request_sha256: String,
    pub evidence: Vec<PlannedEvidence>,
    pub criteria: Vec<Criterion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<PlanRevision>,
}

impl Rule {
    fn validate(&self) -> Result<(), String> {
        match self {
            Self::Range { lower, upper, .. } => {
                let finite = |bound: &Option<f64>| bound.is_none_or(f64::is_finite);
                if !finite(lower) || !finite(upper) {
                    return Err("a bound is not finite".into());
                }
                match (lower, upper) {
                    (None, None) => Err("a range rule needs a lower or an upper bound".into()),
                    (Some(lower), Some(upper)) if lower > upper => Err(format!(
                        "the lower bound {lower} is above the upper {upper}"
                    )),
                    _ => Ok(()),
                }
            }
            Self::State { .. } => Ok(()),
            Self::HumanJudgement { rule } => nonempty("the qualitative rule", rule),
        }
    }
}

impl MmfEvidencePlan {
    /// The plan's own checks.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MMF_EVIDENCE_PLAN_SCHEMA {
            return Err(format!(
                "schema version `{}` is not {MMF_EVIDENCE_PLAN_SCHEMA}",
                self.schema_version
            ));
        }
        plain_id("the plan id", &self.plan_id)?;
        date("the plan's declared_on", &self.declared_on)?;
        sha256_hex("request_sha256", &self.request_sha256)?;
        if let Some(by) = &self.declared_by {
            party("declared_by", by)?;
        }
        match (self.version, &self.revision) {
            (0, _) => return Err("plan versions start at 1".into()),
            (1, None) => {}
            (1, Some(_)) => return Err("version 1 supersedes no plan".into()),
            (version, None) => {
                return Err(format!(
                    "version {version} says in `revision` which plan it supersedes and which results were seen"
                ))
            }
            (_, Some(revision)) => {
                sha256_hex("revision.supersedes_sha256", &revision.supersedes_sha256)?;
                nonempty("the revision's reason", &revision.reason)?;
            }
        }
        if self.criteria.is_empty() {
            return Err("a plan declares at least one criterion".into());
        }
        unique("evidence", self.evidence.iter().map(|e| e.id.as_str()))?;
        let mut earlier: BTreeMap<&str, EvidenceClass> = BTreeMap::new();
        for evidence in &self.evidence {
            plain_id("evidence", &evidence.id)?;
            nonempty(
                &format!("the method of `{}`", evidence.id),
                &evidence.method,
            )?;
            for read in &evidence.reads {
                if !earlier.contains_key(read.as_str()) {
                    return Err(format!(
                        "evidence `{}` reads `{read}`, which is not planned before it",
                        evidence.id
                    ));
                }
            }
            earlier.insert(&evidence.id, evidence.class);
        }
        if let Some(PlanRevision {
            results_seen: ResultsSeen::Seen { evidence, .. },
            ..
        }) = &self.revision
        {
            for id in evidence {
                if !earlier.contains_key(id.as_str()) {
                    return Err(format!("the revision saw `{id}`, which is not planned"));
                }
            }
        }
        unique("criterion", self.criteria.iter().map(|c| c.id.as_str()))?;
        for criterion in &self.criteria {
            let named = |why: String| format!("criterion `{}`: {why}", criterion.id);
            plain_id("criterion", &criterion.id)?;
            nonempty("its statement", &criterion.statement).map_err(named)?;
            nonempty("its rationale", &criterion.rationale).map_err(named)?;
            criterion.rule.validate().map_err(named)?;
            let Some(class) = earlier.get(criterion.evidence.as_str()) else {
                return Err(named(format!(
                    "its evidence `{}` is not planned",
                    criterion.evidence
                )));
            };
            if *class != criterion.class {
                return Err(named(format!(
                    "it is a {} criterion, and `{}` is planned as {} evidence",
                    criterion.class.name(),
                    criterion.evidence,
                    class.name()
                )));
            }
            for accepted in &criterion.accepts {
                nonempty("an accepted finding's rationale", &accepted.rationale).map_err(named)?;
                if !accepted.finding.acceptable() {
                    return Err(named(format!(
                        "`{}` cannot be accepted in advance: it means the evidence is not about this subject, or is not there",
                        accepted.finding.name()
                    )));
                }
            }
        }
        Ok(())
    }

    /// The plan against the request it pins.
    pub fn validate_against(
        &self,
        request: &MmfRequest,
        request_sha256: &str,
    ) -> Result<(), String> {
        if self.request_sha256 != request_sha256 {
            return Err(format!(
                "the plan pins the request {}, and this request is {request_sha256}: a changed request needs a new plan version",
                self.request_sha256
            ));
        }
        for criterion in &self.criteria {
            if criterion.context != request.context_of_use.id {
                return Err(format!(
                    "criterion `{}` applies to context `{}`, and the request declares `{}`",
                    criterion.id, criterion.context, request.context_of_use.id
                ));
            }
        }
        Ok(())
    }

    pub fn planned(&self, id: &str) -> Option<&PlannedEvidence> {
        self.evidence.iter().find(|e| e.id == id)
    }
}
