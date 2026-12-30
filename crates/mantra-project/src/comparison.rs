//! Comparisons (issue #290, Stage 2): a saved assessment over exact attempts. A comparison
//! names a reference attempt and candidate attempts, records every eligibility check as the
//! values it compared (never a bare bool), says whether the candidates' objectives may enter one
//! ranking (`ranking`) and whether their estimates and uncertainty are commensurate
//! (`uncertainty`), and carries what each compared result reports: the objective by its name,
//! the estimates with the uncertainty the report declares, the metric spectrum under its
//! operator and chart with its null cutoff, the conditional-Hessian audit, and every subject's
//! term of the objective with failed and observation-less subjects kept in the denominator.
//! A candidate that cannot be compared stays listed with its standing and is counted. A
//! comparison is an assessment, never an ancestry (`provenance.rs`).

use crate::identity::{canonical_sha256, content_id, IdKind};
use crate::manifests::*;
use crate::store::{PayloadState, Store, StoreError};
use crate::Recorder;
use mantra_data::EventKind;
use mantra_fit::uncertainty::ParameterUncertaintyReport;
use mantra_fit::{AnyFitResult, FitConfig};
use mantra_interop::bundle::RunBundleStatus;
use mantra_jobs::JobState;
use mantra_model::{ParameterDomain, ParameterRole, RuntimePolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const COMPARISON_SCHEMA: &str = "mantra.comparison/v1alpha1";

/// The null cutoff every metric spectrum states: `mantra_fit::metric_spectrum`'s relative
/// tolerance, repeated here so the comparison names it beside the spectrum.
pub const NULL_EIGENVALUE_RELATIVE_TOLERANCE: f64 =
    mantra_fit::metric_spectrum::NULL_EIGENVALUE_RELATIVE_TOLERANCE;

/// The eligibility rules, each recorded with the values it compared.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CheckRule {
    /// The view's effective dataset digest.
    DataCut,
    /// The records by state and the subjects the events hold.
    EffectiveObservations,
    /// The objective by its name with its quadrature declaration.
    ObjectiveDeclaration,
    /// Each endpoint's likelihood treatment: its prediction source and the class of its
    /// observation law. The five built-in normal kinds (additive, proportional, combined,
    /// power, SD-additive) are one class, `normal_family`: densities of the same observed value
    /// on the same scale, with the same censored contribution, so their objectives are
    /// comparable and the residual structure is part of the model being compared (issue #50).
    /// Every other likelihood is its own class, by its declaration's canonical hash, censored
    /// slots included: a log-normal, transform-both-sides, custom or discrete law scores the
    /// observation on another scale or measure. The recorded value names the declaration
    /// (kind and hash) and its class.
    LikelihoodTreatment,
    /// The runtime policy's numerical mode.
    NumericalMode,
    /// The chart of every parameter the candidates share by id.
    ParameterCharts,
    /// The metric operator, chart and provenance of the uncertainty report.
    UncertaintyDefinition,
    /// The population prior a fit maximized the posterior under, by digest, or none (issue
    /// #202): objectives under different priors, or one with and one without, are different
    /// functions and are neither ranked nor set side by side.
    PopulationPrior,
    /// The penalty a fit was penalized under (issue #368): none, or the group LASSO's objective,
    /// its `lambda` and the digest of its groups, weights and units. A penalized objective and a
    /// marginal one, or two under different penalties, are different functions and are neither
    /// ranked nor set side by side.
    GroupLasso,
    /// The partition of the subjects into the independent units the objective is summed over
    /// (issue #316): each subject of a single-level or occasion-level fit, each group of a
    /// group-level fit, each root unit of a group chain. It holds where one candidate's partition
    /// refines the other's (subjects refine sites), compared by member sets, never by labels;
    /// the recorded value names the units' covariate, their count and the digest of
    /// `{label: members}`.
    FactorPartition,
}

impl CheckRule {
    pub const ALL: [CheckRule; 10] = [
        Self::DataCut,
        Self::EffectiveObservations,
        Self::ObjectiveDeclaration,
        Self::LikelihoodTreatment,
        Self::NumericalMode,
        Self::ParameterCharts,
        Self::UncertaintyDefinition,
        Self::PopulationPrior,
        Self::GroupLasso,
        Self::FactorPartition,
    ];

    pub fn word(self) -> &'static str {
        match self {
            Self::DataCut => "data cut",
            Self::EffectiveObservations => "effective observations",
            Self::ObjectiveDeclaration => "objective declaration",
            Self::LikelihoodTreatment => "likelihood treatment",
            Self::NumericalMode => "numerical mode",
            Self::ParameterCharts => "parameter charts",
            Self::UncertaintyDefinition => "uncertainty definition",
            Self::PopulationPrior => "population prior",
            Self::GroupLasso => "group lasso penalty",
            Self::FactorPartition => "factor partition",
        }
    }

    /// What a failing check withholds.
    pub fn gates(self) -> Vec<Gate> {
        match self {
            Self::ParameterCharts | Self::UncertaintyDefinition => vec![Gate::Uncertainty],
            _ => vec![Gate::Ranking, Gate::Uncertainty],
        }
    }
}

/// What a check gates: a common ranking of objectives, or estimates and uncertainty side by side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Gate {
    Ranking,
    Uncertainty,
}

/// One rule, evaluated as values: the reference's and each compared candidate's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Check {
    pub rule: CheckRule,
    pub gates: Vec<Gate>,
    pub holds: bool,
    pub reference: String,
    /// By attempt id, for the compared candidates.
    pub candidates: BTreeMap<String, String>,
}

/// Why a candidate is, or is not, compared. Every candidate is listed and counted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Standing {
    Compared,
    /// The attempt or its result failed.
    Failed {
        reason: String,
    },
    /// Nothing to compare: not a fit, no result, a payload not present here.
    Indeterminate {
        reason: String,
    },
}

impl Standing {
    pub fn word(&self) -> &'static str {
        match self {
            Self::Compared => "compared",
            Self::Failed { .. } => "failed",
            Self::Indeterminate { .. } => "indeterminate",
        }
    }
}

/// A candidate of the comparison, by its exact attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub attempt_id: String,
    pub analysis_id: String,
    pub revision_id: String,
    pub view_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    pub execution_state: JobState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scientific_status: Option<RunBundleStatus>,
    pub standing: Standing,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub candidates: u64,
    pub compared: u64,
    pub failed: u64,
    pub indeterminate: u64,
}

/// Whether the compared objectives may enter one ranking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "verdict", rename_all = "snake_case", deny_unknown_fields)]
pub enum RankingVerdict {
    Commensurate,
    Incompatible { reasons: Vec<String> },
}

/// Whether the estimates and their uncertainty are commensurate side by side.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "verdict", rename_all = "snake_case", deny_unknown_fields)]
pub enum UncertaintyVerdict {
    Commensurate,
    Incompatible {
        reasons: Vec<String>,
    },
    /// A compared result has no uncertainty report.
    Unavailable {
        attempts: Vec<String>,
    },
}

/// An interval the uncertainty report declares: the outermost draw quantiles, where draws were
/// taken. Nothing else is an interval; none is derived here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Interval {
    pub definition: String,
    pub lower: f64,
    pub upper: f64,
}

/// One parameter's estimate as a result reports it, with the uncertainty its report declares.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterEstimate {
    /// The parameter id, or the uncertainty report's name of an Omega cell
    /// (`omega_variance[ETA]`, `omega_covariance[A,B]`).
    pub id: String,
    /// `fixed_positive`, `residual_scale`, `omega_variance`, ... as the uncertainty report's
    /// descriptor kinds name them; `fixed`, `residual`, `omega_variance`, `omega_covariance`
    /// from the model where there is no report.
    pub kind: String,
    pub chart: String,
    pub estimate: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_deviation: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rse_percent: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<Interval>,
}

/// The metric spectrum of the uncertainty report, under its operator and chart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Spectrum {
    pub operator: String,
    pub chart: String,
    /// Ascending, as the report lists them.
    pub eigenvalues: Vec<f64>,
    /// The null cutoff: `NULL_EIGENVALUE_RELATIVE_TOLERANCE` of the largest eigenvalue.
    pub rank_tolerance: f64,
    pub numerical_rank: u64,
    pub outcome: String,
    pub qualified: bool,
}

/// A block the conditional-Hessian audit flagged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AuditFlag {
    pub block: String,
    pub finding: String,
    pub smallest_prior_whitened_eigenvalue: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_ratio_to_prior: Option<f64>,
}

/// A block the audit could not audit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AuditGap {
    pub block: String,
    pub reason: String,
    pub detail: String,
}

/// The fit's conditional-Hessian audit (issue #271), preserved as the result reports it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Audit {
    pub statistic: String,
    pub objective: String,
    pub flag_below: f64,
    pub total_blocks: u64,
    pub audited_blocks: u64,
    pub blocks_without_evaluation: u64,
    pub flagged: Vec<AuditFlag>,
    pub not_audited: Vec<AuditGap>,
    pub message: String,
}

/// A subject's part in a result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SubjectStatus {
    Evaluated,
    Failed {
        stage: String,
        error_kind: String,
    },
    /// In the events with no observed, censored or aggregate record, and not evaluated.
    NoObservations,
    /// In the events, neither evaluated nor failed by the result.
    NotEvaluated,
    /// Evaluated inside its unit's term, which a group-level fit does not split by subject
    /// (issue #316).
    InGroupTerm {
        unit: String,
    },
}

impl SubjectStatus {
    pub fn word(&self) -> &'static str {
        match self {
            Self::Evaluated => "evaluated",
            Self::Failed { .. } => "failed",
            Self::NoObservations => "no observations",
            Self::NotEvaluated => "not evaluated",
            Self::InGroupTerm { .. } => "in its group's term",
        }
    }
}

/// One subject's term of the objective in one result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectTerm {
    pub subject: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub term: Option<f64>,
    pub status: SubjectStatus,
}

/// One unit's term of a group-level objective in one result (issue #316): a group of a group- or
/// group- and occasion-level fit, a root unit of a group chain. A fitted group-level result has
/// every unit evaluated: a unit that fails fails the evaluation it is in, so no fit reports one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupTerm {
    pub unit: String,
    pub subjects: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub term: Option<f64>,
    pub status: SubjectStatus,
}

/// The analysis requests a fit ran under, as recorded in its result and configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub marginal_approximation: String,
    pub latent_coordinates: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_flag_below: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance_pivot_floor: Option<f64>,
    /// Whether the fit was declared to run with fewer subjects than Omega has free coordinates
    /// (issue #502).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_fewer_subjects_than_omega_coordinates: bool,
    pub fixed_effect_metric: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u64>,
    pub held: bool,
    pub numerical_mode: String,
    /// The `generic_ode` pair the fit chose for itself (issue #476); absent for a fit on its
    /// declared solver. Shown, and gating nothing: two fits that chose apart agree to the solver
    /// tolerance they share.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ode_solver: Option<String>,
    /// How the Laplace treatment integrates the random effects, where it is not the subject-level
    /// block alone: `joint_laplace` over the subject and occasion effects of an occasion-aware
    /// fit, with its inner treatment (issue #50).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_treatment: Option<String>,
    /// The saddle audit the fit was run under (issue #286), when one was declared: a fit that
    /// escaped a saddle is a different attempt from one that stopped at it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saddle_audit: Option<mantra_fit::SaddleAuditRequest>,
}

/// The quadrature declaration of an adaptive Gauss-Hermite objective.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Quadrature {
    pub nodes_per_dimension: u64,
    pub grid_factor: String,
}

/// What one compared result reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateResult {
    pub attempt_id: String,
    pub objective: f64,
    pub objective_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadrature: Option<Quadrature>,
    pub converged: bool,
    pub stopped_at_noise_floor: bool,
    pub optimizer: String,
    pub settings: Settings,
    pub parameters: Vec<ParameterEstimate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectrum: Option<Spectrum>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<Audit>,
    pub subjects: Vec<SubjectTerm>,
    /// Each unit's term of a group-level objective (issue #316); empty, and omitted, for a fit
    /// summed over subjects.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<GroupTerm>,
}

/// A candidate's term and difference for one subject.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectCandidateTerm {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub term: Option<f64>,
    /// Candidate minus reference, where both have a term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub difference: Option<f64>,
    pub status: SubjectStatus,
}

/// One subject's row of the differences.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectDifference {
    pub subject: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_term: Option<f64>,
    pub reference_status: SubjectStatus,
    pub candidates: BTreeMap<String, SubjectCandidateTerm>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectTotals {
    pub subjects: u64,
    /// Evaluated in the reference and in every compared candidate.
    pub compared: u64,
    pub failed_in_any: u64,
    pub without_observations: u64,
}

/// Per-subject objective differences, present only where the ranking is commensurate; every
/// subject of the data cut is a row, failed and observation-less ones included.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectDifferences {
    pub objective_name: String,
    pub rows: Vec<SubjectDifference>,
    pub totals: SubjectTotals,
}

/// One unit's row of the group differences (issue #316): a block of the partition every compared
/// fit's partition refines, with each fit's term for it (a group's own term, or the sum of its
/// member subjects' terms) and status (failed where a member failed, no observations where no
/// member has one).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupDifference {
    pub unit: String,
    pub subjects: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_term: Option<f64>,
    pub reference_status: SubjectStatus,
    pub candidates: BTreeMap<String, SubjectCandidateTerm>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupTotals {
    pub units: u64,
    /// Evaluated in the reference and in every compared candidate.
    pub compared: u64,
    pub failed_in_any: u64,
    pub without_observations: u64,
}

/// Per-unit objective differences where a compared fit's objective is summed over groups (issue
/// #316), present only where the ranking is commensurate; every unit is a row, failed and
/// observation-less ones included and counted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupDifferences {
    pub objective_name: String,
    /// The units: the value the factor-partition rule records for them.
    pub partition: String,
    pub rows: Vec<GroupDifference>,
    pub totals: GroupTotals,
}

/// The assessment a comparison carries, apart from its record metadata: what `compare_loaded`
/// computes over in-memory fits. A screening report (issue #50) embeds one verbatim, with
/// candidate ids in place of attempt ids; a project comparison records one with its id, time
/// and agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparisonBody {
    /// The candidate every other is compared with.
    pub reference: String,
    /// Every candidate named, the reference first.
    pub candidates: Vec<Candidate>,
    pub counts: Counts,
    pub checks: Vec<Check>,
    pub ranking: RankingVerdict,
    pub uncertainty: UncertaintyVerdict,
    /// The compared results, the reference first.
    pub results: Vec<CandidateResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_differences: Option<SubjectDifferences>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_differences: Option<GroupDifferences>,
}

impl ComparisonBody {
    /// The ids whose standing is `compared`, the reference first.
    pub fn compared(&self) -> Vec<&str> {
        self.candidates
            .iter()
            .filter(|c| c.standing == Standing::Compared)
            .map(|c| c.attempt_id.as_str())
            .collect()
    }

    pub fn candidate(&self, id: &str) -> Option<&Candidate> {
        self.candidates.iter().find(|c| c.attempt_id == id)
    }

    pub fn result(&self, id: &str) -> Option<&CandidateResult> {
        self.results.iter().find(|r| r.attempt_id == id)
    }

    pub fn check(&self, rule: CheckRule) -> Option<&Check> {
        self.checks.iter().find(|c| c.rule == rule)
    }

    /// The invariants of the assessment itself; the ids are whatever the caller named them.
    pub fn validate(&self) -> Result<(), String> {
        if self.candidates.first().map(|c| c.attempt_id.as_str()) != Some(self.reference.as_str()) {
            return Err("a comparison lists its reference as its first candidate".into());
        }
        let mut seen = BTreeSet::new();
        for candidate in &self.candidates {
            if !seen.insert(candidate.attempt_id.as_str()) {
                return Err(format!(
                    "candidate {} is listed twice",
                    candidate.attempt_id
                ));
            }
        }
        let compared = self.compared();
        if compared.first() != Some(&self.reference.as_str()) {
            return Err(format!(
                "reference {} is not a compared candidate",
                self.reference
            ));
        }
        let counts = Counts {
            candidates: self.candidates.len() as u64,
            compared: compared.len() as u64,
            failed: self
                .candidates
                .iter()
                .filter(|c| matches!(c.standing, Standing::Failed { .. }))
                .count() as u64,
            indeterminate: self
                .candidates
                .iter()
                .filter(|c| matches!(c.standing, Standing::Indeterminate { .. }))
                .count() as u64,
        };
        if counts != self.counts {
            return Err("the counts are not the candidates' standings".into());
        }
        let results: Vec<&str> = self.results.iter().map(|r| r.attempt_id.as_str()).collect();
        if results != compared {
            return Err("the results are the compared candidates, in order".into());
        }
        if self.subject_differences.is_some() && self.ranking != RankingVerdict::Commensurate {
            return Err("subject differences exist only where the ranking is commensurate".into());
        }
        if self.group_differences.is_some() && self.ranking != RankingVerdict::Commensurate {
            return Err("group differences exist only where the ranking is commensurate".into());
        }
        if self.group_differences.is_some() && self.subject_differences.is_some() {
            return Err("a comparison's differences are by subject or by group, not both".into());
        }
        if self.ranking == RankingVerdict::Commensurate
            && self
                .checks
                .iter()
                .any(|c| !c.holds && c.gates.contains(&Gate::Ranking))
        {
            return Err("a failing ranking check and a commensurate ranking".into());
        }
        Ok(())
    }
}

/// `manifests/comparisons/<id>.json`: a comparison over exact attempts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra comparison")]
pub struct Comparison {
    /// Always `mantra.comparison/v1alpha1`.
    pub schema_version: String,
    /// `cmp:<64 hex>`, the content id of this manifest without this field.
    pub comparison_id: String,
    /// The attempt every candidate is compared with.
    pub reference: String,
    /// Every candidate named, the reference first.
    pub candidates: Vec<Candidate>,
    pub counts: Counts,
    pub checks: Vec<Check>,
    pub ranking: RankingVerdict,
    pub uncertainty: UncertaintyVerdict,
    /// The compared results, the reference first.
    pub results: Vec<CandidateResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_differences: Option<SubjectDifferences>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_differences: Option<GroupDifferences>,
    /// RFC 3339 UTC.
    pub recorded_at: String,
    pub agent: Agent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl Comparison {
    pub fn computed_id(&self) -> Result<String, String> {
        content_id(IdKind::Comparison, self)
    }

    pub fn with_id(mut self) -> Result<Self, String> {
        self.comparison_id = self.computed_id()?;
        Ok(self)
    }

    /// The assessment without the record's id, time, agent and note.
    pub fn body(&self) -> ComparisonBody {
        ComparisonBody {
            reference: self.reference.clone(),
            candidates: self.candidates.clone(),
            counts: self.counts.clone(),
            checks: self.checks.clone(),
            ranking: self.ranking.clone(),
            uncertainty: self.uncertainty.clone(),
            results: self.results.clone(),
            subject_differences: self.subject_differences.clone(),
            group_differences: self.group_differences.clone(),
        }
    }

    /// A record of `body`, before its id is computed.
    pub fn from_body(body: ComparisonBody, recorder: &Recorder, note: Option<String>) -> Self {
        Comparison {
            schema_version: COMPARISON_SCHEMA.into(),
            comparison_id: String::new(),
            reference: body.reference,
            candidates: body.candidates,
            counts: body.counts,
            checks: body.checks,
            ranking: body.ranking,
            uncertainty: body.uncertainty,
            results: body.results,
            subject_differences: body.subject_differences,
            group_differences: body.group_differences,
            recorded_at: recorder.recorded_at.clone(),
            agent: recorder.agent.clone(),
            note,
        }
    }

    /// The attempt ids whose standing is `compared`, the reference first.
    pub fn compared(&self) -> Vec<&str> {
        self.candidates
            .iter()
            .filter(|c| c.standing == Standing::Compared)
            .map(|c| c.attempt_id.as_str())
            .collect()
    }

    pub fn candidate(&self, attempt_id: &str) -> Option<&Candidate> {
        self.candidates.iter().find(|c| c.attempt_id == attempt_id)
    }

    pub fn result(&self, attempt_id: &str) -> Option<&CandidateResult> {
        self.results.iter().find(|r| r.attempt_id == attempt_id)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != COMPARISON_SCHEMA {
            return Err(format!("comparison schema `{}`", self.schema_version));
        }
        IdKind::Comparison.validate(&self.comparison_id)?;
        if self.computed_id()? != self.comparison_id {
            return Err(format!(
                "comparison id {} is not its content's id",
                self.comparison_id
            ));
        }
        mantra_jobs::JobId::parse(&self.reference)?;
        for candidate in &self.candidates {
            mantra_jobs::JobId::parse(&candidate.attempt_id)?;
        }
        self.body().validate()
    }
}

// ---- building a comparison -----------------------------------------------------------------

type StoreResult<T> = std::result::Result<T, StoreError>;

/// Everything a compared fit result holds: read from the store's objects by `compare`, or
/// supplied in memory to `compare_loaded`.
#[derive(Debug, Clone)]
pub struct LoadedFit {
    /// The fit, whichever fitter wrote it, by its own result type behind the `latent_structure`
    /// tag (issues #50, #185), never one forged into another's.
    pub result: AnyFitResult,
    pub config: Option<FitConfig>,
    pub policy: RuntimePolicy,
    pub events: mantra_data::CanonicalEventDocument,
    pub model: mantra_model::ScientificModel,
    /// The data cut: the view's effective digest, or the event document's fingerprint.
    pub effective_digest: String,
}

/// A candidate with its fit where it can be compared; `candidate.standing` says why not.
#[derive(Debug, Clone)]
pub struct Loaded {
    pub candidate: Candidate,
    pub fit: Option<LoadedFit>,
}

fn invalid(message: impl Into<String>) -> StoreError {
    StoreError::Invalid(message.into())
}

/// Resolves an attempt to its candidate record and, where it can be compared, its fit: what a
/// comparison reads of each candidate, for a reader that scores candidates by the same values
/// (issue #176: a tuning sweep's gates and commensurability read the fits as the comparison it
/// records does).
pub fn load_attempt(store: &Store, attempt_id: &str) -> StoreResult<Loaded> {
    load(store, attempt_id)
}

/// Resolves an attempt to its candidate record and, where it can be compared, its fit.
fn load(store: &Store, attempt_id: &str) -> StoreResult<Loaded> {
    let attempt = store.attempt(attempt_id)?;
    let analysis = store.analysis(&attempt.analysis_id)?;
    let view = store.view(&analysis.data)?;
    let mut candidate = Candidate {
        attempt_id: attempt.attempt_id.clone(),
        analysis_id: analysis.analysis_id.clone(),
        revision_id: analysis.model.clone(),
        view_id: analysis.data.clone(),
        run_id: attempt.run_id.clone(),
        execution_state: attempt.execution.state,
        scientific_status: attempt.scientific_status,
        standing: Standing::Compared,
    };
    let standing = (|| -> std::result::Result<LoadedFit, Standing> {
        if !matches!(
            attempt.execution.state,
            JobState::Completed | JobState::Partial
        ) {
            return Err(Standing::Failed {
                reason: format!("attempt {}", attempt.execution.state.word()),
            });
        }
        if attempt.scientific_status == Some(RunBundleStatus::Failed) {
            return Err(Standing::Failed {
                reason: "the result's status is failed".into(),
            });
        }
        if analysis.command != "fit" {
            return Err(Standing::Indeterminate {
                reason: format!("command `{}` is not a fit", analysis.command),
            });
        }
        let run_id = attempt
            .run_id
            .clone()
            .ok_or_else(|| Standing::Indeterminate {
                reason: "no result was recorded".into(),
            })?;
        let run = store.run(&run_id).map_err(|e| Standing::Indeterminate {
            reason: e.to_string(),
        })?;
        let read = |digest: &crate::identity::Digest, what: &str| match store.payload_state(digest)
        {
            PayloadState::Present | PayloadState::Derivable { .. } => store
                .read_object(digest)
                .map_err(|e| Standing::Indeterminate {
                    reason: format!("{what}: {e}"),
                }),
            other => Err(Standing::Indeterminate {
                reason: format!("{what} ({digest}) is {}", other.word()),
            }),
        };
        // The run's one fit result (issue #339): a fit's estimates, or a stage result that is a
        // marginal fit; any other stage is indeterminate here, under its own objective's name.
        let estimates =
            mantra_interop::bundle::the_fit_artifact(&run.artifacts, |a| &a.kind, |a| &a.path)
                .map_err(|why| Standing::Indeterminate {
                    reason: format!("the run holds {why}"),
                })?;
        let estimates_bytes = read(&estimates.digest, &estimates.path)?;
        let result = mantra_fit::stage::FitDocument::from_json(&estimates_bytes)
            .map_err(|e| Standing::Failed {
                reason: format!("{} does not parse as a fit result: {e}", estimates.path),
            })?
            .into_marginal_fit()
            .map_err(|refused| Standing::Indeterminate {
                reason: refused.describe("the run's result"),
            })?;
        // A fitted block states its covariance, as the matrix or its factor; a result whose
        // block states neither (or a ragged one) has no estimate to report for its cells, and
        // nothing is made up for them.
        for block in &result.model().random_effects {
            let n = block.effects.len();
            let covariance = block_covariance(block);
            if covariance.len() != n || covariance.iter().any(|row| row.len() != n) {
                return Err(Standing::Failed {
                    reason: format!(
                        "{} declares no {n} x {n} covariance for block {}: neither the matrix nor its Cholesky factor",
                        estimates.path, block.id.0
                    ),
                });
            }
        }
        let config = match run.artifacts.iter().find(|a| a.kind == "fit_configuration") {
            Some(entry) => {
                let bytes = read(&entry.digest, &entry.path)?;
                // The configuration of the fitter the result's tag names.
                let parsed = match &result {
                    AnyFitResult::SingleLevel(_) => serde_json::from_slice::<FitConfig>(&bytes),
                    AnyFitResult::Occasion(_) => serde_json::from_slice::<
                        mantra_fit::occasion_fit::OccasionFitConfig,
                    >(&bytes)
                    .map(|c| c.fit),
                    AnyFitResult::Group(_) => {
                        serde_json::from_slice::<mantra_fit::group_fit::GroupFitConfig>(&bytes)
                            .map(|c| c.fit)
                    }
                    AnyFitResult::GroupChain(_) => serde_json::from_slice::<
                        mantra_fit::group_chain_fit::GroupChainFitConfig,
                    >(&bytes)
                    .map(|c| c.fit),
                    AnyFitResult::GroupOccasion(_) => serde_json::from_slice::<
                        mantra_fit::group_occasion_fit::GroupOccasionFitConfig,
                    >(&bytes)
                    .map(|c| c.fit),
                    AnyFitResult::SegmentedOccasion(_) => serde_json::from_slice::<
                        mantra_fit::segmented_fit::SegmentedFitConfig,
                    >(&bytes)
                    .map(|c| c.fit),
                };
                Some(parsed.map_err(|e| Standing::Failed {
                    reason: format!("{} does not parse as a fit configuration: {e}", entry.path),
                })?)
            }
            None => None,
        };
        let policy: RuntimePolicy =
            serde_json::from_slice(&read(&run.runtime_policy.digest, &run.runtime_policy.path)?)
                .map_err(|e| Standing::Failed {
                    reason: format!("{} does not parse: {e}", run.runtime_policy.path),
                })?;
        let events = mantra_data::load_event_document(&read(&run.events.digest, &run.events.path)?)
            .map_err(|e| Standing::Failed {
                reason: format!("{} does not load: {e}", run.events.path),
            })?
            .document;
        let model = mantra_model::load_model_package(&read(&run.model.digest, &run.model.path)?)
            .map_err(|e| Standing::Failed {
                reason: format!("{} does not load: {e}", run.model.path),
            })?
            .package
            .scientific_model;
        Ok(LoadedFit {
            result,
            config,
            policy,
            events,
            model,
            effective_digest: view.effective.digest.to_string(),
        })
    })();
    match standing {
        Ok(fit) => Ok(Loaded {
            candidate,
            fit: Some(fit),
        }),
        Err(standing) => {
            candidate.standing = standing;
            Ok(Loaded {
                candidate,
                fit: None,
            })
        }
    }
}

/// The observation-class records by state and the subjects a document holds.
#[derive(Debug, Clone, Default)]
pub struct EventCounts {
    pub observed: u64,
    pub censored: u64,
    pub aggregate: u64,
    pub excluded: u64,
    pub missing: u64,
    pub subjects: BTreeSet<String>,
    /// Subjects with at least one observed, censored or aggregate record.
    pub with_observations: BTreeSet<String>,
}

pub fn event_counts(events: &mantra_data::CanonicalEventDocument) -> EventCounts {
    let mut counts = EventCounts::default();
    for record in &events.records {
        counts.subjects.insert(record.subject.0.clone());
        let informative = match &record.event {
            EventKind::Observation { .. } => {
                counts.observed += 1;
                true
            }
            EventKind::CensoredObservation { .. } => {
                counts.censored += 1;
                true
            }
            EventKind::AggregateObservation { .. } => {
                counts.aggregate += 1;
                true
            }
            EventKind::ExcludedObservation { .. } => {
                counts.excluded += 1;
                false
            }
            EventKind::MissingObservation => {
                counts.missing += 1;
                false
            }
            _ => false,
        };
        if informative {
            counts.with_observations.insert(record.subject.0.clone());
        }
    }
    counts
}

fn enum_word<T: Serialize>(value: &T) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(s)) => s,
        Ok(other) => other.to_string(),
        Err(e) => e.to_string(),
    }
}

/// The objective by its name with its quadrature declaration.
pub fn objective_declaration(fit: &LoadedFit) -> (String, Option<Quadrature>) {
    declared_objective(&fit.result)
}

/// The same of a fit result on its own (issue #328).
pub fn declared_objective(fit: &AnyFitResult) -> (String, Option<Quadrature>) {
    let mut name = fit.objective_name();
    let Some(population) = fit.single_level() else {
        return (name, None);
    };
    // Issue #212: a FREM fit's objective is the joint density of the responses and the observed
    // covariates; under its own name it is never ranked against a response-only objective.
    if let Some(frem) = &population.population_evaluation.frem {
        let covariates: Vec<&str> = frem
            .covariates
            .iter()
            .map(|covariate| covariate.covariate.0.as_str())
            .collect();
        name = format!(
            "{name} + FREM covariate density ({})",
            covariates.join(", ")
        );
    }
    let declaration = population.marginal_approximation.as_ref().or(population
        .population_evaluation
        .marginal_approximation
        .as_deref());
    match declaration {
        Some(d) if d.nodes_per_dimension > 1 => {
            let quadrature = Quadrature {
                nodes_per_dimension: d.nodes_per_dimension as u64,
                grid_factor: d.grid_factor.name().to_string(),
            };
            // The one declared name every surface states (issue #339); the grid factor is the
            // quadrature's own field.
            let declared = mantra_model::ApproximationKind::AdaptiveGaussHermite(
                mantra_model::AgqSpec::new(d.nodes_per_dimension, d.grid_factor),
            )
            .declared_objective_name();
            let selected = population
                .entry_law
                .as_ref()
                .is_some_and(|record| record.selection.is_some());
            let declared = if selected {
                mantra_fit::entry_selection::survival_selected_objective_name(&declared)
            } else {
                declared
            };
            (declared, Some(quadrature))
        }
        _ => (name, None),
    }
}

/// The class of an endpoint's observation law for the likelihood-treatment rule: the five
/// built-in normal kinds are `normal_family`; any other law is `declaration`, its own class.
fn likelihood_class(likelihood: &mantra_model::ObservationLikelihood) -> &'static str {
    use mantra_model::ObservationLikelihood as L;
    match likelihood {
        L::AdditiveNormal { .. }
        | L::ProportionalNormal { .. }
        | L::CombinedNormal { .. }
        | L::PowerNormal { .. }
        | L::CombinedSdNormal { .. } => "normal_family",
        _ => "declaration",
    }
}

/// Per endpoint: the declaration (kind and canonical hash of prediction and likelihood) and its
/// class. The recorded value of the likelihood-treatment rule.
pub fn likelihood_treatment(model: &mantra_model::ScientificModel) -> String {
    let mut parts = Vec::new();
    for endpoint in &model.endpoints {
        let kind = serde_json::to_value(&endpoint.likelihood)
            .ok()
            .and_then(|v| v.get("kind").and_then(|k| k.as_str()).map(str::to_string))
            .unwrap_or_default();
        let hash = canonical_sha256(&serde_json::json!({
            "prediction": endpoint.prediction,
            "likelihood": endpoint.likelihood,
        }))
        .unwrap_or_default();
        parts.push(format!(
            "{}: {kind} {hash}; class {}",
            endpoint.id.0,
            likelihood_class(&endpoint.likelihood)
        ));
    }
    parts.join("; ")
}

/// What the likelihood-treatment rule compares: per endpoint, the prediction source and the
/// class, where a `declaration` class is the declaration's own hash.
pub fn likelihood_treatment_class(model: &mantra_model::ScientificModel) -> String {
    let mut parts = Vec::new();
    for endpoint in &model.endpoints {
        let prediction = canonical_sha256(&endpoint.prediction).unwrap_or_default();
        let class = match likelihood_class(&endpoint.likelihood) {
            "normal_family" => "normal_family".to_string(),
            _ => canonical_sha256(&endpoint.likelihood).unwrap_or_default(),
        };
        parts.push(format!("{}: {prediction} {class}", endpoint.id.0));
    }
    parts.join("; ")
}

/// A block's covariance: as declared, or the product of its declared Cholesky factor.
/// A random-effect block's covariance, from `covariance` or from its declared factor.
pub fn block_covariance(block: &mantra_model::RandomEffectBlock) -> Vec<Vec<f64>> {
    if !block.covariance.is_empty() {
        return block.covariance.clone();
    }
    let Some(factor) = &block.covariance_cholesky else {
        return Vec::new();
    };
    let n = factor.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    (0..n)
                        .map(|k| {
                            factor[i].get(k).copied().unwrap_or(0.0)
                                * factor[j].get(k).copied().unwrap_or(0.0)
                        })
                        .sum()
                })
                .collect()
        })
        .collect()
}

fn residual_chart(domain: &ParameterDomain) -> &'static str {
    match domain {
        ParameterDomain::Nonnegative => ParameterDomain::Positive.chart_name(),
        other => other.chart_name(),
    }
}

/// The estimates a result reports: from its uncertainty report where there is one (every
/// descriptor, with the standard deviation, RSE and the declared interval), else from the fitted
/// model with the chart its domain declares and no uncertainty.
pub fn parameter_estimates(fit: &LoadedFit) -> Vec<ParameterEstimate> {
    macro_rules! from_report {
        ($report:expr) => {{
            let report = $report;
            report
                .parameter_summaries
                .iter()
                .map(|summary| {
                    let quantiles = &summary.natural.quantiles;
                    let interval = match (quantiles.first(), quantiles.last()) {
                        (Some(low), Some(high)) if quantiles.len() >= 2 => Some(Interval {
                            definition: format!(
                                "draw quantiles {} and {} of {} successful {} draws",
                                low.probability,
                                high.probability,
                                report.counts.successful,
                                report
                                    .provenance
                                    .draw_construction
                                    .as_ref()
                                    .map(enum_word)
                                    .unwrap_or_else(|| "undeclared".into())
                            ),
                            lower: low.value,
                            upper: high.value,
                        }),
                        _ => None,
                    };
                    ParameterEstimate {
                        id: summary.descriptor.parameter.clone(),
                        kind: enum_word(&summary.descriptor.kind),
                        chart: summary.descriptor.chart.clone(),
                        estimate: summary.natural.estimate,
                        standard_deviation: summary.natural.standard_deviation,
                        rse_percent: summary.relative_standard_error_percent,
                        interval,
                    }
                })
                .collect()
        }};
    }
    let reported: Option<Vec<ParameterEstimate>> = match &fit.result {
        AnyFitResult::SingleLevel(r) => r.uncertainty.as_ref().map(|u| from_report!(u)),
        AnyFitResult::Occasion(r) => r.uncertainty.as_ref().map(|u| from_report!(u)),
        AnyFitResult::Group(r) => r.uncertainty.as_ref().map(|u| from_report!(u)),
        AnyFitResult::GroupChain(r) => r.uncertainty.as_ref().map(|u| from_report!(u)),
        AnyFitResult::GroupOccasion(r) => r.uncertainty.as_ref().map(|u| from_report!(u)),
        // Its report is in the fit's chart; the estimates are the model's (issue #293).
        AnyFitResult::SegmentedOccasion(_) => None,
    };
    if let Some(estimates) = reported {
        return estimates;
    }
    let model = fit.result.model();
    let mut estimates: Vec<ParameterEstimate> = model
        .parameters
        .iter()
        .map(|p| ParameterEstimate {
            id: p.id.0.clone(),
            kind: match p.role {
                ParameterRole::Structural => "fixed".into(),
                ParameterRole::Residual => "residual".into(),
                ParameterRole::CovariateMean => "covariate_mean".into(),
                ParameterRole::CovariateLevelShift => "covariate_level_shift".into(),
                ParameterRole::CovariateCellLogit => "covariate_cell_logit".into(),
                ParameterRole::CovariateThreshold => "covariate_threshold".into(),
            },
            chart: match p.role {
                ParameterRole::Structural
                | ParameterRole::CovariateMean
                | ParameterRole::CovariateLevelShift
                | ParameterRole::CovariateCellLogit
                | ParameterRole::CovariateThreshold => p.domain.chart_name().to_string(),
                ParameterRole::Residual => residual_chart(&p.domain).to_string(),
            },
            estimate: p.value,
            standard_deviation: None,
            rse_percent: None,
            interval: None,
        })
        .collect();
    for block in &model.random_effects {
        let covariance = block_covariance(block);
        for (i, effect) in block.effects.iter().enumerate() {
            for j in 0..=i {
                let value = covariance
                    .get(i)
                    .and_then(|row| row.get(j))
                    .copied()
                    .unwrap_or(f64::NAN);
                let (id, kind) = if i == j {
                    (format!("omega_variance[{}]", effect.0), "omega_variance")
                } else {
                    (
                        format!("omega_covariance[{},{}]", effect.0, block.effects[j].0),
                        "omega_covariance",
                    )
                };
                estimates.push(ParameterEstimate {
                    id,
                    kind: kind.into(),
                    chart: "row_major_log_cholesky_to_omega_lower_triangle".into(),
                    estimate: value,
                    standard_deviation: None,
                    rse_percent: None,
                    interval: None,
                });
            }
        }
    }
    estimates
}

/// The metric spectrum of the uncertainty report, where there is one.
pub fn spectrum(fit: &LoadedFit) -> Option<Spectrum> {
    macro_rules! of_report {
        ($r:expr) => {{
            let report = $r.uncertainty.as_ref()?;
            (
                &report.metric_spectrum,
                report.provenance.chart.clone(),
                report.qualification.qualified,
            )
        }};
    }
    let (spectrum, chart, qualified) = match &fit.result {
        AnyFitResult::SingleLevel(r) => of_report!(r),
        AnyFitResult::Occasion(r) => of_report!(r),
        AnyFitResult::Group(r) => of_report!(r),
        AnyFitResult::GroupChain(r) => of_report!(r),
        AnyFitResult::GroupOccasion(r) => of_report!(r),
        AnyFitResult::SegmentedOccasion(r) => {
            let report = r.uncertainty.as_ref()?;
            (
                &report.metric_spectrum,
                "the segmented fit's chart: occasion theta, then the count law's additive log \
                 ratios"
                    .to_string(),
                report.qualification.qualified,
            )
        }
    };
    Some(Spectrum {
        operator: spectrum.operator.clone(),
        chart,
        eigenvalues: spectrum.directions.iter().map(|d| d.eigenvalue).collect(),
        rank_tolerance: spectrum.rank_tolerance,
        numerical_rank: spectrum.numerical_rank as u64,
        outcome: enum_word(&spectrum.outcome),
        qualified,
    })
}

/// The conditional-Hessian audit as the result reports it.
pub fn audit(fit: &LoadedFit) -> Option<Audit> {
    let audit = fit.result.conditional_hessian_audit()?;
    Some(Audit {
        statistic: audit.statistic.clone(),
        objective: audit.objective.clone(),
        flag_below: audit.flag_below,
        total_blocks: audit.total_blocks as u64,
        audited_blocks: audit.audited_blocks as u64,
        blocks_without_evaluation: audit.blocks_without_evaluation as u64,
        flagged: audit
            .flagged
            .iter()
            .map(|f| AuditFlag {
                block: f.block.clone(),
                finding: enum_word(&f.finding),
                smallest_prior_whitened_eigenvalue: f.smallest_prior_whitened_eigenvalue,
                variance_ratio_to_prior: f.variance_ratio_to_prior,
            })
            .collect(),
        not_audited: audit
            .not_audited
            .iter()
            .map(|u| AuditGap {
                block: u.block.clone(),
                reason: enum_word(&u.reason),
                detail: u.detail.clone(),
            })
            .collect(),
        message: audit.message.clone(),
    })
}

/// The uncertainty definition of a fit's report, whichever fitter wrote it; where its uncertainty
/// step ended in a named error, that error (issue #323).
pub fn fit_uncertainty_definition(result: &AnyFitResult) -> String {
    if let Some(reason) = result.uncertainty_unavailable() {
        return format!("no uncertainty report: unavailable, {reason}");
    }
    macro_rules! structured_definition {
        ($name:expr, $r:expr) => {
            match $r.uncertainty.as_ref() {
                Some(report) => format!(
                    "{} provider {}; request chart {}; {}; spectrum of {}",
                    $name,
                    enum_word(&report.request.provider),
                    enum_word(&report.request.chart),
                    report.provenance.chart,
                    report.metric_spectrum.operator
                ),
                None => "no uncertainty report".into(),
            }
        };
    }
    match result {
        AnyFitResult::SingleLevel(r) => uncertainty_definition(r.uncertainty.as_ref()),
        AnyFitResult::Occasion(r) => structured_definition!("occasion-aware", r),
        AnyFitResult::Group(r) => structured_definition!("group-level", r),
        AnyFitResult::GroupChain(r) => structured_definition!("group-chain", r),
        AnyFitResult::GroupOccasion(r) => structured_definition!("group- and occasion-level", r),
        AnyFitResult::SegmentedOccasion(r) => match &r.uncertainty {
            Some(report) => report.information.clone(),
            None => "no uncertainty report".to_string(),
        },
    }
}

/// The uncertainty definition: operator, chart, provenance.
pub fn uncertainty_definition(report: Option<&ParameterUncertaintyReport>) -> String {
    match report {
        Some(report) => format!(
            "metric operator {}; request chart {}; {}; spectrum of {}",
            enum_word(&report.request.metric_operator),
            enum_word(&report.request.chart),
            report.provenance.chart,
            report.metric_spectrum.operator
        ),
        None => "no uncertainty report".into(),
    }
}

/// Every subject of the data cut with its term and status in this result.
pub fn subject_terms(fit: &LoadedFit, counts: &EventCounts) -> Vec<SubjectTerm> {
    let (evaluated, failed): (BTreeMap<String, f64>, BTreeMap<String, (String, String)>) =
        match &fit.result {
            AnyFitResult::SingleLevel(r) => {
                let evaluation = &r.population_evaluation;
                // Issue #401: a survival-selected objective's term is the scored one less the
                // subject's survival to entry.
                let at_entry: BTreeMap<&str, f64> = r
                    .entry_law
                    .iter()
                    .filter_map(|record| record.selection.as_ref())
                    .flat_map(|parts| &parts.subjects)
                    .map(|s| (s.subject.0.as_str(), s.survival_to_entry))
                    .collect();
                (
                    evaluation
                        .subjects
                        .iter()
                        .map(|s| {
                            let term = match at_entry.get(s.subject.0.as_str()) {
                                Some(survival) => s.laplace_nll - survival,
                                None => s.laplace_nll,
                            };
                            (s.subject.0.clone(), term)
                        })
                        .collect(),
                    evaluation
                        .failures
                        .iter()
                        .map(|f| {
                            (
                                f.subject.0.clone(),
                                (enum_word(&f.stage), enum_word(&f.error_kind)),
                            )
                        })
                        .collect(),
                )
            }
            AnyFitResult::Occasion(r) => {
                use mantra_engine::occasion_population::OccasionSubjectOutcome;
                let mut evaluated = BTreeMap::new();
                let mut failed = BTreeMap::new();
                for outcome in &r.occasion_population_evaluation.subjects {
                    match outcome {
                        OccasionSubjectOutcome::Evaluated(e) => {
                            evaluated.insert(e.subject.0.clone(), e.laplace_nll);
                        }
                        OccasionSubjectOutcome::Failed(f) => {
                            failed.insert(
                                f.subject.0.clone(),
                                (
                                    "occasion_laplace".to_string(),
                                    "evaluation_failed".to_string(),
                                ),
                            );
                        }
                    }
                }
                (evaluated, failed)
            }
            // A group-level fit has no subject terms: each member is evaluated inside its unit's
            // term (issue #316), and `group_terms` carries the terms.
            AnyFitResult::SegmentedOccasion(r) => (
                r.report
                    .subjects
                    .iter()
                    .map(|s| (s.subject.clone(), s.mixture_nll))
                    .collect(),
                BTreeMap::new(),
            ),
            AnyFitResult::Group(_)
            | AnyFitResult::GroupChain(_)
            | AnyFitResult::GroupOccasion(_) => (BTreeMap::new(), BTreeMap::new()),
        };
    let unit_of: BTreeMap<String, String> = group_units(&fit.result)
        .into_iter()
        .flat_map(|(unit, members, _)| members.into_iter().map(move |m| (m, unit.clone())))
        .collect();
    let mut subjects: BTreeSet<String> = counts.subjects.clone();
    subjects.extend(evaluated.keys().map(|s| s.to_string()));
    subjects.extend(failed.keys().map(|s| s.to_string()));
    subjects
        .into_iter()
        .map(|subject| {
            let status = if let Some((stage, error_kind)) = failed.get(subject.as_str()) {
                SubjectStatus::Failed {
                    stage: stage.clone(),
                    error_kind: error_kind.clone(),
                }
            } else if let Some(unit) = unit_of.get(subject.as_str()) {
                SubjectStatus::InGroupTerm { unit: unit.clone() }
            } else if evaluated.contains_key(subject.as_str()) {
                SubjectStatus::Evaluated
            } else if !counts.with_observations.contains(&subject) {
                SubjectStatus::NoObservations
            } else {
                SubjectStatus::NotEvaluated
            };
            SubjectTerm {
                term: evaluated.get(subject.as_str()).copied(),
                subject,
                status,
            }
        })
        .collect()
}

/// The units a group-level objective is summed over, each with its members (sorted) and its term:
/// a group of a group- or group- and occasion-level fit, a root unit of a group chain. Empty for
/// a fit summed over subjects.
fn group_units(result: &AnyFitResult) -> Vec<(String, Vec<String>, f64)> {
    let unit = |label: &str, members: &[mantra_types::SubjectId], term: f64| {
        let mut members: Vec<String> = members.iter().map(|m| m.0.clone()).collect();
        members.sort();
        (label.to_string(), members, term)
    };
    match result {
        AnyFitResult::SingleLevel(_)
        | AnyFitResult::Occasion(_)
        | AnyFitResult::SegmentedOccasion(_) => Vec::new(),
        AnyFitResult::Group(r) => r
            .group_closures
            .iter()
            .map(|g| unit(&g.group_label, &g.member_subjects, g.laplace_nll))
            .collect(),
        AnyFitResult::GroupOccasion(r) => r
            .group_closures
            .iter()
            .map(|g| unit(&g.group_label, &g.member_subjects, g.laplace_nll))
            .collect(),
        AnyFitResult::GroupChain(r) => r
            .unit_closures
            .iter()
            .map(|u| unit(&u.root_label, &u.member_subjects, u.laplace_nll))
            .collect(),
    }
}

/// Every unit's term of a group-level objective in this result (issue #316); empty for a fit
/// summed over subjects.
pub fn group_terms(fit: &LoadedFit) -> Vec<GroupTerm> {
    group_units(&fit.result)
        .into_iter()
        .map(|(unit, subjects, term)| GroupTerm {
            unit,
            subjects,
            term: Some(term),
            status: SubjectStatus::Evaluated,
        })
        .collect()
}

/// The partition of the subjects into the independent units a fit's objective is summed over
/// (issue #316), by label, and the value the factor-partition rule records for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactorPartition {
    pub value: String,
    /// Label to members; a subject-level partition labels each subject by itself.
    pub blocks: BTreeMap<String, BTreeSet<String>>,
    pub per_subject: bool,
}

impl FactorPartition {
    /// Whether every block of `self` lies inside a block of `other`.
    pub fn refines(&self, other: &FactorPartition) -> bool {
        let home: BTreeMap<&str, &str> = other
            .blocks
            .iter()
            .flat_map(|(label, members)| members.iter().map(move |m| (m.as_str(), label.as_str())))
            .collect();
        self.blocks.values().all(|members| {
            let mut labels = members.iter().map(|m| home.get(m.as_str()));
            match labels.next() {
                Some(Some(first)) => labels.all(|l| l == Some(first)),
                Some(None) => false,
                None => true,
            }
        })
    }
}

fn partition_digest(blocks: &BTreeMap<String, BTreeSet<String>>) -> String {
    canonical_sha256(&serde_json::json!(blocks)).unwrap_or_default()
}

/// The covariate a group-level fit's units are drawn by: the group tier's, or a chain's root
/// tier's (the tier with no parent).
fn unit_covariate(model: &mantra_model::ScientificModel) -> Option<String> {
    model
        .random_effects
        .iter()
        .find_map(|block| match &block.level {
            mantra_model::RandomEffectLevel::Group {
                covariate,
                parent: None,
            } => Some(covariate.0.clone()),
            _ => None,
        })
}

/// A fit's factorization partition (issue #316): its subjects, or its groups or root units.
pub fn factor_partition(fit: &LoadedFit, counts: &EventCounts) -> FactorPartition {
    let units = group_units(&fit.result);
    if units.is_empty() {
        let blocks: BTreeMap<String, BTreeSet<String>> = counts
            .subjects
            .iter()
            .map(|s| (s.clone(), BTreeSet::from([s.clone()])))
            .collect();
        return FactorPartition {
            value: format!("subjects ({})", blocks.len()),
            blocks,
            per_subject: true,
        };
    }
    let blocks: BTreeMap<String, BTreeSet<String>> = units
        .into_iter()
        .map(|(label, members, _)| (label, members.into_iter().collect()))
        .collect();
    let what = match fit.result.latent_structure() {
        mantra_fit::LatentStructure::GroupChain => "root units",
        _ => "groups",
    };
    FactorPartition {
        value: format!(
            "{what} by {}: {} blocks, sha256:{}",
            unit_covariate(fit.result.model()).unwrap_or_else(|| "an undeclared covariate".into()),
            blocks.len(),
            partition_digest(&blocks)
        ),
        blocks,
        per_subject: false,
    }
}

/// The analysis requests the fit ran under.
pub fn settings(fit: &LoadedFit, marginal: &str) -> Settings {
    let config = fit.config.as_ref();
    Settings {
        marginal_approximation: marginal.to_string(),
        latent_coordinates: config
            .map(|c| enum_word(&c.latent_coordinates))
            .unwrap_or_else(|| enum_word(&mantra_fit::LatentCoordinates::default())),
        conditional_hessian_flag_below: config.and_then(|c| c.conditional_hessian_flag_below),
        covariance_pivot_floor: config.and_then(|c| c.covariance_pivot_floor),
        allow_fewer_subjects_than_omega_coordinates: config
            .is_some_and(|c| c.allow_fewer_subjects_than_omega_coordinates),
        fixed_effect_metric: config
            .map(|c| enum_word(&c.fixed_effect_metric))
            .unwrap_or_else(|| enum_word(&mantra_fit::FixedEffectMetric::default())),
        max_iterations: config.map(|c| c.max_iterations as u64),
        held: fit
            .result
            .single_level()
            .and_then(|r| r.held.as_ref())
            .is_some_and(|h| !h.held.is_empty()),
        numerical_mode: enum_word(&fit.policy.execution.numerical_mode),
        ode_solver: fit
            .result
            .execution()
            .map(|execution| execution.ode_solver)
            .filter(|solver| !solver.is_declared())
            .map(|solver| solver.name().to_string()),
        latent_treatment: match &fit.result {
            AnyFitResult::SingleLevel(_) => None,
            AnyFitResult::Occasion(r) => Some(format!(
                "joint_laplace over the subject and occasion effects ({})",
                r.optimizer
            )),
            AnyFitResult::Group(r) => Some(format!(
                "joint_laplace over each group's group and subject effects ({})",
                r.optimizer
            )),
            AnyFitResult::GroupChain(r) => Some(format!(
                "joint_laplace over each root unit's group-tier and subject effects ({})",
                r.optimizer
            )),
            AnyFitResult::GroupOccasion(r) => Some(format!(
                "joint_laplace over each group's group, subject and occasion effects ({})",
                r.optimizer
            )),
            AnyFitResult::SegmentedOccasion(r) => Some(format!(
                "{} over each subject's admissible segmentations ({})",
                r.objective_name, r.optimizer
            )),
        },
        saddle_audit: config.and_then(|c| c.saddle_audit.recorded()),
    }
}

/// The values of the seven rules for one fit.
#[derive(Debug, Clone)]
pub struct CheckValues {
    /// The recorded value of every rule.
    pub values: BTreeMap<CheckRule, String>,
    /// Parameter id to chart, for the shared-id rule.
    pub charts: BTreeMap<String, String>,
    /// What the likelihood-treatment rule compares (`likelihood_treatment_class`).
    pub likelihood_class: String,
    pub has_uncertainty: bool,
    /// What the factor-partition rule compares (issue #316).
    pub partition: FactorPartition,
}

/// Whether `rule` holds between a reference and a candidate: equal recorded values, except that
/// the parameter charts need only agree on shared ids, the uncertainty definition needs a report
/// on both sides, and the likelihood treatment compares classes.
pub fn rule_holds(rule: CheckRule, reference: &CheckValues, candidate: &CheckValues) -> bool {
    match rule {
        CheckRule::ParameterCharts => candidate.charts.iter().all(|(id, chart)| {
            reference
                .charts
                .get(id)
                .is_none_or(|reference_chart| reference_chart == chart)
        }),
        CheckRule::UncertaintyDefinition => {
            candidate.has_uncertainty
                && reference.has_uncertainty
                && candidate.values[&rule] == reference.values[&rule]
        }
        CheckRule::LikelihoodTreatment => candidate.likelihood_class == reference.likelihood_class,
        CheckRule::FactorPartition => {
            candidate.partition.refines(&reference.partition)
                || reference.partition.refines(&candidate.partition)
        }
        _ => candidate.values[&rule] == reference.values[&rule],
    }
}

/// The rules that do not hold between a reference and a candidate, each with the two recorded
/// values. The one algorithm behind a comparison's checks and a screening's pairwise
/// commensurability (issue #50).
pub fn commensurability(
    reference: &CheckValues,
    candidate: &CheckValues,
) -> Vec<(CheckRule, String, String)> {
    CheckRule::ALL
        .iter()
        .filter(|rule| !rule_holds(**rule, reference, candidate))
        .map(|rule| {
            (
                *rule,
                reference.values[rule].clone(),
                candidate.values[rule].clone(),
            )
        })
        .collect()
}

pub fn check_values(
    fit: &LoadedFit,
    counts: &EventCounts,
    estimates: &[ParameterEstimate],
) -> CheckValues {
    let mut values = BTreeMap::new();
    values.insert(CheckRule::DataCut, fit.effective_digest.clone());
    values.insert(
        CheckRule::EffectiveObservations,
        format!(
            "observed {}, censored {}, aggregate {}, excluded {}, missing {}; subjects {}, with observations {}",
            counts.observed,
            counts.censored,
            counts.aggregate,
            counts.excluded,
            counts.missing,
            counts.subjects.len(),
            counts.with_observations.len()
        ),
    );
    values.insert(
        CheckRule::ObjectiveDeclaration,
        objective_declaration(fit).0,
    );
    values.insert(
        CheckRule::LikelihoodTreatment,
        likelihood_treatment(&fit.model),
    );
    values.insert(
        CheckRule::NumericalMode,
        enum_word(&fit.policy.execution.numerical_mode),
    );
    let charts: BTreeMap<String, String> = estimates
        .iter()
        .map(|e| (e.id.clone(), e.chart.clone()))
        .collect();
    values.insert(
        CheckRule::ParameterCharts,
        charts
            .iter()
            .map(|(id, chart)| format!("{id}: {chart}"))
            .collect::<Vec<_>>()
            .join("; "),
    );
    values.insert(
        CheckRule::UncertaintyDefinition,
        fit_uncertainty_definition(&fit.result),
    );
    values.insert(
        CheckRule::PopulationPrior,
        fit.result.population_prior().map_or_else(
            || "none".to_string(),
            |record| format!("sha256:{}", record.digest),
        ),
    );
    values.insert(
        CheckRule::GroupLasso,
        fit.result.group_lasso().map_or_else(
            || "none".to_string(),
            |record| {
                let declared = serde_json::json!({
                    "groups": record
                        .groups
                        .iter()
                        .map(|group| serde_json::json!({
                            "id": group.id, "parameters": group.parameters, "weight": group.weight
                        }))
                        .collect::<Vec<_>>(),
                    "units": record.units,
                });
                format!(
                    "{} lambda {} groups sha256:{}",
                    record.objective,
                    record.lambda,
                    mantra_data::canonical_hash(&declared).unwrap_or_default()
                )
            },
        ),
    );
    let partition = factor_partition(fit, counts);
    values.insert(CheckRule::FactorPartition, partition.value.clone());
    CheckValues {
        values,
        charts,
        likelihood_class: likelihood_treatment_class(&fit.model),
        has_uncertainty: fit.result.has_uncertainty(),
        partition,
    }
}

/// One compared fit as the group differences read it.
struct UnitInput<'a> {
    attempt_id: &'a str,
    partition: &'a FactorPartition,
    with_observations: &'a BTreeSet<String>,
    objective_name: &'a str,
    subjects: &'a [SubjectTerm],
    groups: &'a [GroupTerm],
}

/// The finest partition every compared partition refines: the connected components of the
/// subjects under "in one block of some compared partition".
fn join(inputs: &[UnitInput<'_>]) -> Vec<BTreeSet<String>> {
    let mut parent: BTreeMap<String, String> = BTreeMap::new();
    fn find(parent: &mut BTreeMap<String, String>, x: &str) -> String {
        let up = parent
            .entry(x.to_string())
            .or_insert_with(|| x.to_string())
            .clone();
        if up == x {
            return up;
        }
        let root = find(parent, &up);
        parent.insert(x.to_string(), root.clone());
        root
    }
    for input in inputs {
        for members in input.partition.blocks.values() {
            let mut members = members.iter();
            let Some(first) = members.next() else {
                continue;
            };
            let first = find(&mut parent, first);
            for member in members {
                let root = find(&mut parent, member);
                if root != first {
                    parent.insert(root, first.clone());
                }
            }
        }
    }
    let subjects: Vec<String> = parent.keys().cloned().collect();
    let mut components: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for subject in subjects {
        let root = find(&mut parent, &subject);
        components.entry(root).or_default().insert(subject);
    }
    components.into_values().collect()
}

/// One fit's term and status for a unit: its groups' terms inside the unit, or the sum of its
/// member subjects' terms; failed where a member failed, no observations where no member has one.
fn unit_term(input: &UnitInput<'_>, members: &BTreeSet<String>) -> (Option<f64>, SubjectStatus) {
    if !members.iter().any(|m| input.with_observations.contains(m)) {
        return (None, SubjectStatus::NoObservations);
    }
    if !input.groups.is_empty() {
        let inside: Vec<&GroupTerm> = input
            .groups
            .iter()
            .filter(|g| g.subjects.iter().all(|m| members.contains(m)))
            .collect();
        if inside.is_empty() {
            return (None, SubjectStatus::NotEvaluated);
        }
        return (
            inside.iter().map(|g| g.term).sum::<Option<f64>>(),
            SubjectStatus::Evaluated,
        );
    }
    let terms: Vec<&SubjectTerm> = input
        .subjects
        .iter()
        .filter(|t| members.contains(&t.subject))
        .collect();
    if let Some(failed) = terms
        .iter()
        .find(|t| matches!(t.status, SubjectStatus::Failed { .. }))
    {
        return (None, failed.status.clone());
    }
    let observed = |t: &&&SubjectTerm| input.with_observations.contains(&t.subject);
    if terms
        .iter()
        .filter(observed)
        .any(|t| t.status != SubjectStatus::Evaluated)
    {
        return (None, SubjectStatus::NotEvaluated);
    }
    (
        Some(terms.iter().filter_map(|t| t.term).sum()),
        SubjectStatus::Evaluated,
    )
}

/// The per-unit differences of a comparison in which a compared objective is summed over groups
/// (issue #316): one row per block of the join of the compared partitions, every unit counted.
fn group_differences(inputs: &[UnitInput<'_>]) -> GroupDifferences {
    let components = join(inputs);
    let grouped: Vec<&UnitInput<'_>> = inputs
        .iter()
        .filter(|input| !input.partition.per_subject)
        .collect();
    // A unit is named by the block of a group-level fit it equals, or by the blocks it joins.
    let label_of = |members: &BTreeSet<String>| -> String {
        for input in &grouped {
            if let Some((label, _)) = input
                .partition
                .blocks
                .iter()
                .find(|(_, block)| *block == members)
            {
                return label.clone();
            }
        }
        let labels: Vec<&str> = grouped
            .first()
            .map(|input| {
                input
                    .partition
                    .blocks
                    .iter()
                    .filter(|(_, block)| block.iter().all(|m| members.contains(m)))
                    .map(|(label, _)| label.as_str())
                    .collect()
            })
            .unwrap_or_default();
        labels.join("+")
    };
    let units: BTreeMap<String, BTreeSet<String>> = components
        .into_iter()
        .map(|members| (label_of(&members), members))
        .collect();
    let partition = inputs
        .iter()
        .find(|input| input.partition.blocks == units)
        .map(|input| input.partition.value.clone())
        .unwrap_or_else(|| {
            format!(
                "the join of the compared partitions: {} blocks, sha256:{}",
                units.len(),
                partition_digest(&units)
            )
        });
    let mut totals = GroupTotals {
        units: units.len() as u64,
        compared: 0,
        failed_in_any: 0,
        without_observations: 0,
    };
    let (reference, candidates) = inputs.split_first().expect("a reference");
    let rows = units
        .iter()
        .map(|(unit, members)| {
            let (reference_term, reference_status) = unit_term(reference, members);
            let mut all = reference_status == SubjectStatus::Evaluated;
            let mut failed = matches!(reference_status, SubjectStatus::Failed { .. });
            let mut without = reference_status == SubjectStatus::NoObservations;
            let candidates = candidates
                .iter()
                .map(|candidate| {
                    let (term, status) = unit_term(candidate, members);
                    all &= status == SubjectStatus::Evaluated;
                    failed |= matches!(status, SubjectStatus::Failed { .. });
                    without |= status == SubjectStatus::NoObservations;
                    (
                        candidate.attempt_id.to_string(),
                        SubjectCandidateTerm {
                            difference: match (term, reference_term) {
                                (Some(t), Some(r)) => Some(t - r),
                                _ => None,
                            },
                            term,
                            status,
                        },
                    )
                })
                .collect();
            totals.compared += u64::from(all);
            totals.failed_in_any += u64::from(failed);
            totals.without_observations += u64::from(without);
            GroupDifference {
                unit: unit.clone(),
                subjects: members.iter().cloned().collect(),
                reference_term,
                reference_status,
                candidates,
            }
        })
        .collect();
    GroupDifferences {
        objective_name: reference.objective_name.to_string(),
        partition,
        rows,
        totals,
    }
}

/// One independent unit of two fits of the same events: a subject, or the block of the join of
/// the two fits' factor partitions (issue #316), with each fit's term of its objective for it.
#[derive(Debug, Clone, PartialEq)]
pub struct PairedUnit {
    pub unit: String,
    pub subjects: Vec<String>,
    pub reference_term: Option<f64>,
    pub reference_status: SubjectStatus,
    pub candidate_term: Option<f64>,
    pub candidate_status: SubjectStatus,
}

/// The units two fits' objectives are both summed over, each with both terms (issue #238).
#[derive(Debug, Clone, PartialEq)]
pub struct PairedUnits {
    /// The partition the units are the blocks of, as the factor-partition rule words it.
    pub partition: String,
    /// Whether each unit is one subject.
    pub per_subject: bool,
    pub rows: Vec<PairedUnit>,
}

/// Every independent unit of `reference` and `candidate`, two fits of the same events, with each
/// fit's term for it: the subjects where both objectives are summed over subjects, the blocks of
/// the join of the two factor partitions otherwise. Every unit is a row whatever its status; a
/// term is absent where a fit failed a member or did not evaluate the unit. Unlike
/// [`compare_loaded`] this applies no eligibility rule: whether the two terms may be subtracted
/// is the caller's to decide from [`check_values`].
pub fn paired_units(reference: &LoadedFit, candidate: &LoadedFit) -> PairedUnits {
    struct Side {
        counts: EventCounts,
        partition: FactorPartition,
        objective_name: String,
        subjects: Vec<SubjectTerm>,
        groups: Vec<GroupTerm>,
    }
    let side = |fit: &LoadedFit| {
        let counts = event_counts(&fit.events);
        Side {
            partition: factor_partition(fit, &counts),
            objective_name: fit.result.objective_name(),
            subjects: subject_terms(fit, &counts),
            groups: group_terms(fit),
            counts,
        }
    };
    let sides = [side(reference), side(candidate)];
    let inputs: Vec<UnitInput<'_>> = sides
        .iter()
        .zip(["reference", "candidate"])
        .map(|(side, attempt_id)| UnitInput {
            attempt_id,
            partition: &side.partition,
            with_observations: &side.counts.with_observations,
            objective_name: &side.objective_name,
            subjects: &side.subjects,
            groups: &side.groups,
        })
        .collect();
    let per_subject = sides.iter().all(|side| side.partition.per_subject);
    if per_subject {
        let mut subjects: BTreeSet<String> = BTreeSet::new();
        for side in &sides {
            subjects.extend(side.counts.subjects.iter().cloned());
            subjects.extend(side.subjects.iter().map(|term| term.subject.clone()));
        }
        let rows = subjects
            .into_iter()
            .map(|subject| {
                let members = BTreeSet::from([subject.clone()]);
                let (reference_term, reference_status) = unit_term(&inputs[0], &members);
                let (candidate_term, candidate_status) = unit_term(&inputs[1], &members);
                PairedUnit {
                    unit: subject.clone(),
                    subjects: vec![subject],
                    reference_term,
                    reference_status,
                    candidate_term,
                    candidate_status,
                }
            })
            .collect();
        return PairedUnits {
            partition: sides[0].partition.value.clone(),
            per_subject,
            rows,
        };
    }
    let differences = group_differences(&inputs);
    PairedUnits {
        partition: differences.partition,
        per_subject,
        rows: differences
            .rows
            .into_iter()
            .map(|row| {
                let candidate = row.candidates.into_values().next();
                PairedUnit {
                    unit: row.unit,
                    subjects: row.subjects,
                    reference_term: row.reference_term,
                    reference_status: row.reference_status,
                    candidate_term: candidate.as_ref().and_then(|term| term.term),
                    candidate_status: candidate
                        .map(|term| term.status)
                        .unwrap_or(SubjectStatus::NotEvaluated),
                }
            })
            .collect(),
    }
}

/// Compares `candidates` with `reference`, every one an attempt id of the store. The reference
/// must be comparable; a candidate that is not stays listed with its standing. The comparison
/// is returned unrecorded; `Store::record_comparison` writes it.
pub fn compare(
    store: &Store,
    reference: &str,
    candidates: &[String],
    note: Option<String>,
    recorder: &Recorder,
) -> StoreResult<Comparison> {
    // Holds off a collection while the candidates' outputs are read; `record_comparison`
    // refuses a comparison whose outputs were collected after it was computed.
    let _guard = store.publication_guard()?;
    if candidates.is_empty() {
        return Err(invalid("a comparison names at least one candidate"));
    }
    let mut ids: Vec<&str> = vec![reference];
    for candidate in candidates {
        if candidate == reference {
            return Err(invalid(format!(
                "{candidate} is the reference; a candidate is another attempt"
            )));
        }
        if ids.contains(&candidate.as_str()) {
            return Err(invalid(format!("candidate {candidate} is named twice")));
        }
        ids.push(candidate);
    }
    let loaded: Vec<Loaded> = ids
        .iter()
        .map(|id| load(store, id))
        .collect::<StoreResult<_>>()?;
    let body = compare_loaded(reference, &loaded).map_err(StoreError::Invalid)?;
    let comparison = Comparison::from_body(body, recorder, note)
        .with_id()
        .map_err(StoreError::Invalid)?;
    comparison.validate().map_err(StoreError::Invalid)?;
    Ok(comparison)
}

/// Compares in-memory fits: `loaded[0]` is the reference, which must be comparable; a
/// candidate that is not stays listed with its standing. The body is validated; the caller
/// records it, or embeds it.
pub fn compare_loaded(reference: &str, loaded: &[Loaded]) -> Result<ComparisonBody, String> {
    if loaded.first().map(|l| l.candidate.attempt_id.as_str()) != Some(reference) {
        return Err(format!(
            "the reference {reference} is the first of the loaded candidates"
        ));
    }
    if loaded.len() < 2 {
        return Err("a comparison names at least one candidate".into());
    }

    if let Standing::Failed { reason } | Standing::Indeterminate { reason } =
        &loaded[0].candidate.standing
    {
        return Err(format!(
            "reference {reference} cannot be compared: {reason}"
        ));
    }

    // Per compared fit: its counts, estimates, check values and result.
    struct Compared {
        attempt_id: String,
        counts: EventCounts,
        values: CheckValues,
        result: CandidateResult,
    }
    let mut compared: Vec<Compared> = Vec::new();
    for entry in loaded {
        let Some(fit) = &entry.fit else { continue };
        let counts = event_counts(&fit.events);
        let estimates = parameter_estimates(fit);
        let values = check_values(fit, &counts, &estimates);
        let (marginal, quadrature) = objective_declaration(fit);
        let result = CandidateResult {
            attempt_id: entry.candidate.attempt_id.clone(),
            objective: fit.result.objective(),
            objective_name: fit.result.objective_name(),
            quadrature,
            converged: fit.result.converged(),
            stopped_at_noise_floor: fit.result.stopped_at_noise_floor(),
            optimizer: fit.result.optimizer().to_string(),
            settings: settings(fit, &marginal),
            parameters: estimates,
            spectrum: spectrum(fit),
            audit: audit(fit),
            subjects: subject_terms(fit, &counts),
            groups: group_terms(fit),
        };
        compared.push(Compared {
            attempt_id: entry.candidate.attempt_id.clone(),
            counts,
            values,
            result,
        });
    }
    let reference_fit = &compared[0];

    let mut checks = Vec::new();
    let mut ranking_reasons = Vec::new();
    let mut uncertainty_reasons = Vec::new();
    for rule in CheckRule::ALL {
        let reference_value = reference_fit.values.values[&rule].clone();
        let mut holds = true;
        let mut candidate_values = BTreeMap::new();
        for candidate in compared.iter().skip(1) {
            let value = candidate.values.values[&rule].clone();
            let same = rule_holds(rule, &reference_fit.values, &candidate.values);
            if !same {
                holds = false;
                let reason = format!(
                    "{} differs for {}: reference {reference_value}; candidate {value}",
                    rule.word(),
                    candidate.attempt_id
                );
                if rule.gates().contains(&Gate::Ranking) {
                    ranking_reasons.push(reason.clone());
                }
                uncertainty_reasons.push(reason);
            }
            candidate_values.insert(candidate.attempt_id.clone(), value);
        }
        checks.push(Check {
            rule,
            gates: rule.gates(),
            holds,
            reference: reference_value,
            candidates: candidate_values,
        });
    }
    let ranking = if ranking_reasons.is_empty() {
        RankingVerdict::Commensurate
    } else {
        RankingVerdict::Incompatible {
            reasons: ranking_reasons,
        }
    };
    let without_report: Vec<String> = compared
        .iter()
        .filter(|c| !c.values.has_uncertainty)
        .map(|c| c.attempt_id.clone())
        .collect();
    let uncertainty = if !without_report.is_empty() {
        UncertaintyVerdict::Unavailable {
            attempts: without_report,
        }
    } else if uncertainty_reasons.is_empty() {
        UncertaintyVerdict::Commensurate
    } else {
        UncertaintyVerdict::Incompatible {
            reasons: uncertainty_reasons,
        }
    };

    let per_subject = compared.iter().all(|c| c.values.partition.per_subject);
    let group_differences = (ranking == RankingVerdict::Commensurate && !per_subject).then(|| {
        let inputs: Vec<UnitInput<'_>> = compared
            .iter()
            .map(|c| UnitInput {
                attempt_id: &c.attempt_id,
                partition: &c.values.partition,
                with_observations: &c.counts.with_observations,
                objective_name: &c.result.objective_name,
                subjects: &c.result.subjects,
                groups: &c.result.groups,
            })
            .collect();
        group_differences(&inputs)
    });
    let subject_differences = (ranking == RankingVerdict::Commensurate && per_subject).then(|| {
        let mut subjects: BTreeSet<String> = reference_fit.counts.subjects.clone();
        for candidate in &compared {
            subjects.extend(candidate.result.subjects.iter().map(|s| s.subject.clone()));
        }
        let term_of = |result: &CandidateResult, subject: &str| -> SubjectTerm {
            result
                .subjects
                .iter()
                .find(|s| s.subject == subject)
                .cloned()
                .unwrap_or(SubjectTerm {
                    subject: subject.to_string(),
                    term: None,
                    status: SubjectStatus::NotEvaluated,
                })
        };
        let mut totals = SubjectTotals {
            subjects: subjects.len() as u64,
            compared: 0,
            failed_in_any: 0,
            without_observations: 0,
        };
        let rows: Vec<SubjectDifference> = subjects
            .iter()
            .map(|subject| {
                let reference_term = term_of(&reference_fit.result, subject);
                let mut all_evaluated = reference_term.status == SubjectStatus::Evaluated;
                let mut any_failed = matches!(reference_term.status, SubjectStatus::Failed { .. });
                let mut without = reference_term.status == SubjectStatus::NoObservations;
                let candidates = compared
                    .iter()
                    .skip(1)
                    .map(|candidate| {
                        let term = term_of(&candidate.result, subject);
                        all_evaluated &= term.status == SubjectStatus::Evaluated;
                        any_failed |= matches!(term.status, SubjectStatus::Failed { .. });
                        without |= term.status == SubjectStatus::NoObservations;
                        (
                            candidate.attempt_id.clone(),
                            SubjectCandidateTerm {
                                difference: match (term.term, reference_term.term) {
                                    (Some(t), Some(r)) => Some(t - r),
                                    _ => None,
                                },
                                term: term.term,
                                status: term.status,
                            },
                        )
                    })
                    .collect();
                if all_evaluated {
                    totals.compared += 1;
                }
                if any_failed {
                    totals.failed_in_any += 1;
                }
                if without {
                    totals.without_observations += 1;
                }
                SubjectDifference {
                    subject: subject.clone(),
                    reference_term: reference_term.term,
                    reference_status: reference_term.status,
                    candidates,
                }
            })
            .collect();
        SubjectDifferences {
            objective_name: reference_fit.result.objective_name.clone(),
            rows,
            totals,
        }
    });

    let candidates: Vec<Candidate> = loaded.iter().map(|l| l.candidate.clone()).collect();
    let counts = Counts {
        candidates: candidates.len() as u64,
        compared: compared.len() as u64,
        failed: candidates
            .iter()
            .filter(|c| matches!(c.standing, Standing::Failed { .. }))
            .count() as u64,
        indeterminate: candidates
            .iter()
            .filter(|c| matches!(c.standing, Standing::Indeterminate { .. }))
            .count() as u64,
    };
    let body = ComparisonBody {
        reference: reference.to_string(),
        candidates,
        counts,
        checks,
        ranking,
        uncertainty,
        results: compared.into_iter().map(|c| c.result).collect(),
        subject_differences,
        group_differences,
    };
    body.validate()?;
    Ok(body)
}
