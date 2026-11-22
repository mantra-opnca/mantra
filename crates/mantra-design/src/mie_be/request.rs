//! `mantra.mie-bioequivalence-design-request/v1alpha1` (issue #237): a prospective study-design
//! evaluation of the MIE bioequivalence procedure, every candidate judged by one frozen analysis.

use mantra_evidence::mie_be::MieBeRequest;
use mantra_fit::{OptimizerKind, SirRequest};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MIE_BE_DESIGN_REQUEST_SCHEMA: &str = "mantra.mie-bioequivalence-design-request/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MieBeDesignRequest {
    pub schema_version: String,
    /// The frozen analysis every simulated study is judged by.
    pub analysis: AnalysisTemplate,
    /// The uncertainty-provider arms, each run over the whole surface separately and never pooled.
    pub arms: Vec<ProviderArm>,
    /// The data-generating truths, each a model package beside the request.
    pub truths: Vec<TruthSpec>,
    /// The design template: one subject per sequence carrying the sequence covariate, each
    /// period's formulation and period records and its dose; its observations are replaced by
    /// each candidate's schedule. A path beside the request.
    pub design_template: String,
    /// The candidate designs.
    pub candidates: Vec<CandidateSpec>,
    /// Simulated studies per candidate and truth.
    pub replicates: usize,
    pub seed: u64,
    /// The pre-fit identifiability screen of each candidate at each truth, if declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifiability: Option<IdentifiabilityScreen>,
    pub gates: DesignGates,
    pub selection: SelectionRule,
}

/// The analysis: the prespecified analysis package (the command's model), its held request, the
/// fitter and its settings, the MIE request and its counterfactual template.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalysisTemplate {
    /// The analysis package's semantic hash, checked against the command's model where given
    /// (the report records it either way).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    pub optimizer: OptimizerKind,
    pub max_iterations: usize,
    pub mie: MieBeRequest,
    /// The counterfactual template, a path beside the request.
    pub scenario: String,
}

/// One uncertainty provider, with its own request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProviderArm {
    pub id: String,
    pub provider: ArmProvider,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ArmProvider {
    /// The geometry-first provider: the fit structure's uncertainty request (an omitted
    /// `request` is every default) with `draws` draws.
    Geometric {
        draws: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request: Option<serde_json::Value>,
    },
    /// Sampling importance resampling with its request.
    Sir { request: Box<SirRequest> },
}

/// What a truth is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TruthRole {
    /// A truth at the lower equivalence limit: a BE pass is a type-I error.
    NullLower,
    /// A truth at the upper equivalence limit.
    NullUpper,
    /// A bioequivalent truth: a BE pass is power.
    Alternative,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TruthSpec {
    pub id: String,
    /// The data-generating package, a path beside the request.
    pub model: String,
    pub role: TruthRole,
    /// The truth's GMR of every primary metric, as the caller declares it (exact where the
    /// formulations differ in bioavailability alone).
    pub true_gmr: f64,
    /// Its weight in a weighted summary; every scenario is also reported alone.
    #[serde(default = "unit_weight")]
    pub weight: f64,
}

fn unit_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateSpec {
    pub id: String,
    /// Subjects in each sequence, in the template's sequence order.
    pub subjects_per_sequence: [usize; 2],
    /// Sampling times after each dose, ascending and positive.
    pub schedule: Vec<f64>,
}

impl CandidateSpec {
    pub fn total_subjects(&self) -> usize {
        self.subjects_per_sequence[0] + self.subjects_per_sequence[1]
    }

    pub fn samples_per_subject(&self) -> usize {
        2 * self.schedule.len()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IdentifiabilityScreen {
    /// The information operator the screen classifies, named and never chosen silently.
    pub operator: ScreenOperator,
    /// Virtual subjects of the Laplace expected score information's Monte Carlo (read by that
    /// operator only).
    pub virtual_subjects: usize,
    pub seed: u64,
    /// Whether a candidate whose information has a resolved null direction at a truth is
    /// excluded from the simulations (it is reported either way).
    pub prune_null: bool,
}

/// The pre-fit operators a screen may classify (`mantra-identifiability`'s).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScreenOperator {
    /// The Laplace expected score information over every free coordinate (single-level plans).
    LaplaceExpectedScoreInformation,
    /// The fixed-effect expected information at the zero latent vector (occasion- and
    /// group-aware plans): the treatment, period and sequence effects' information, not the
    /// variance components'.
    LatentZeroExpectedFim,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DesignGates {
    /// The nominal type-I error at each null truth (0.05).
    pub nominal_type_one_error: f64,
    /// The level of the binomial prediction region around the nominal rate a candidate's
    /// observed type-I error must lie in (0.95, as Chen et al.'s calibration).
    pub type_one_error_region_level: f64,
    /// The power required at every alternative.
    pub power_target: f64,
    /// The level of the Clopper-Pearson interval that must resolve the power gate.
    pub interval_level: f64,
    /// The largest fraction of studies whose fit failed or did not converge.
    pub max_fit_failure_rate: f64,
    /// The largest fraction of studies whose uncertainty failed or was unqualified.
    pub max_uncertainty_failure_rate: f64,
    /// Which studies a type-I error's or power's denominator holds. Absent when the default.
    #[serde(default, skip_serializing_if = "UnqualifiedStudies::is_counted")]
    pub unqualified_studies: UnqualifiedStudies,
}

/// What a rate makes of studies whose uncertainty was unqualified (issue #237).
///
/// Either way they are counted by status, and `max_uncertainty_failure_rate` reads them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UnqualifiedStudies {
    /// Every simulated study is in the denominator, an unqualified one as not bioequivalent.
    #[default]
    CountedNotBioequivalent,
    /// Studies whose uncertainty was unqualified are left out of the denominator, which is then
    /// every other simulated study: a rate conditional on qualification, recorded as such on
    /// every characteristic (`excluded_from_rate`).
    Excluded,
}

impl UnqualifiedStudies {
    fn is_counted(&self) -> bool {
        *self == Self::CountedNotBioequivalent
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SelectionRule {
    /// The surface only.
    ReportOnly,
    /// The adequate candidate with the fewest subjects (then fewest samples).
    MinimumTotalSubjects,
    /// The adequate candidate with the fewest samples in total (then fewest subjects).
    MinimumTotalSamples,
}

impl MieBeDesignRequest {
    pub fn validate(&self) -> Result<()> {
        let invalid = |message: String| Err(MantraError::Validation(message));
        if self.schema_version != MIE_BE_DESIGN_REQUEST_SCHEMA {
            return invalid(format!(
                "design request schema_version `{}` is not `{MIE_BE_DESIGN_REQUEST_SCHEMA}`",
                self.schema_version
            ));
        }
        self.analysis.mie.validate()?;
        if self.arms.is_empty() || self.truths.is_empty() || self.candidates.is_empty() {
            return invalid("a design request needs an arm, a truth and a candidate".into());
        }
        let unique = |ids: Vec<&String>, what: &str| -> Result<()> {
            let mut seen = std::collections::BTreeSet::new();
            for id in ids {
                if !seen.insert(id) {
                    return Err(MantraError::Validation(format!(
                        "{what} `{id}` is named twice"
                    )));
                }
            }
            Ok(())
        };
        unique(self.arms.iter().map(|a| &a.id).collect(), "arm")?;
        unique(self.truths.iter().map(|t| &t.id).collect(), "truth")?;
        unique(self.candidates.iter().map(|c| &c.id).collect(), "candidate")?;
        for candidate in &self.candidates {
            if candidate.subjects_per_sequence.contains(&0) {
                return invalid(format!(
                    "candidate `{}` has an empty sequence",
                    candidate.id
                ));
            }
            if candidate.schedule.is_empty()
                || candidate
                    .schedule
                    .iter()
                    .any(|t| !(t.is_finite() && *t > 0.0))
                || candidate.schedule.windows(2).any(|w| w[0] >= w[1])
            {
                return invalid(format!(
                    "candidate `{}`: a schedule is ascending positive times after the dose",
                    candidate.id
                ));
            }
        }
        for truth in &self.truths {
            if !(truth.true_gmr > 0.0 && truth.weight >= 0.0) {
                return invalid(format!("truth `{}`: a GMR is positive", truth.id));
            }
        }
        if self.replicates == 0 {
            return invalid("a design evaluation needs at least one replicate".into());
        }
        let g = self.gates;
        for (name, value) in [
            ("nominal_type_one_error", g.nominal_type_one_error),
            ("type_one_error_region_level", g.type_one_error_region_level),
            ("power_target", g.power_target),
            ("interval_level", g.interval_level),
        ] {
            if !(value > 0.0 && value < 1.0) {
                return invalid(format!("gate {name} {value} is not in (0, 1)"));
            }
        }
        for arm in &self.arms {
            if let ArmProvider::Geometric { draws, .. } = &arm.provider {
                if *draws == 0 {
                    return invalid(format!("arm `{}` draws no uncertainty draw", arm.id));
                }
            }
        }
        Ok(())
    }
}
