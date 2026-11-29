//! The covariate screening request (issue #85): which covariate terms to score, against which
//! information, and the gate a candidate passes.

use mantra_authoring::{CovariateChart, EffectEntry};
use mantra_fit::OptimizerKind;
use mantra_information::laplace_expected::{FlaggedDraws, LaplaceDraws, LaplaceInformationForm};
use mantra_information::score_calibration::{WeightBootstrap, WeightedReferenceRequest};
use mantra_information::score_test::ScoreInformationForm;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::request::FitRequest;

pub const COVARIATE_SCREENING_REQUEST_SCHEMA: &str = "mantra.covariate-screening-request/v1alpha1";

/// Virtual subjects per subject of the default information.
pub const DEFAULT_VIRTUAL_SUBJECTS: usize = 20;
/// The seed of the default information's draws.
pub const DEFAULT_SEED: u64 = 85;
/// Issue #271's default flag, the default information's audit of each virtual subject.
pub const DEFAULT_CONDITIONAL_HESSIAN_FLAG_BELOW: f64 = 0.3;
/// The largest share of the default information, in any direction, its flagged virtual subjects
/// may supply while a statistic is qualified (issue #366). A screen does not search over its draws,
/// so on a large population it meets a flagged one by chance alone; a share this small moves no
/// statistic by more than its Monte Carlo error, and one draw near a fold carries far more.
pub const DEFAULT_MAX_FLAGGED_INFORMATION_SHARE: f64 = 0.01;

/// The information a request that names none is read against.
pub fn default_information() -> ScoreInformationForm {
    ScoreInformationForm::LaplaceExpected {
        form: LaplaceInformationForm::ScoreOuterProduct,
        draws: LaplaceDraws {
            virtual_subjects: DEFAULT_VIRTUAL_SUBJECTS,
            seed: DEFAULT_SEED,
            run_id: None,
        },
        conditional_hessian_flag_below: DEFAULT_CONDITIONAL_HESSIAN_FLAG_BELOW,
        flagged_draws: FlaggedDraws::Counted {
            max_information_share: DEFAULT_MAX_FLAGGED_INFORMATION_SHARE,
        },
    }
}

/// A covariate screen: candidate terms scored at a fitted null, with no fit of any candidate
/// unless `confirm` asks for one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateScreeningRequest {
    pub schema_version: String,
    /// The information each statistic is read against; when absent, the Laplace expected
    /// information's score outer product over [`DEFAULT_VIRTUAL_SUBJECTS`] virtual subjects per
    /// subject with seed [`DEFAULT_SEED`] and the conditional-Hessian audit at its fit default
    /// (`validation/covariate_score_screening`: the form whose size was nominal). The report
    /// echoes the request with the default written out.
    #[serde(default = "default_information")]
    pub information: ScoreInformationForm,
    #[serde(default, skip_serializing_if = "Evaluation::is_default")]
    pub evaluation: Evaluation,
    pub gate: GateRule,
    pub candidates: Vec<CandidateSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirm: Option<ConfirmSpec>,
}

/// How the candidates' scores and information are evaluated.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Evaluation {
    /// One package and one evaluation per candidate.
    #[default]
    PerCandidate,
    /// Every candidate's coefficients in one package, at zero, evaluated once; each candidate is
    /// read from its own coordinates with the others excluded. Exact, since a coefficient at zero
    /// leaves the model unchanged.
    Envelope,
}

impl Evaluation {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// The statistic a gate reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GateStatistic {
    /// Against the declared information.
    Information,
    /// The robust statistic, against the variance of the subjects' efficient scores.
    Robust,
}

/// How the p-values of a screen's family are adjusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Multiplicity {
    /// Each candidate alone.
    None,
    /// Holm's step-down over every declared candidate.
    Holm,
    /// Bonferroni over every declared candidate.
    Bonferroni,
}

/// The reference distribution the gate reads the information statistic against (issue #195).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GateReference {
    /// The first-order chi-square with as many degrees of freedom as coefficients.
    #[default]
    ChiSquare,
    /// The weighted chi-square of the statistic's own variability (`mantra_information::
    /// score_calibration`): the eigenvalues of `I_eff^-1/2 V I_eff^-1/2`, `V` the variance of the
    /// subjects' efficient scores. It fixes the scale of the statistic's variability, not a score
    /// bias (`docs/covariate-screening.md`); the robust statistic has no weighted reference (its
    /// weights are one by construction) and is refused with it.
    WeightedChiSquare {
        /// A seeded subject bootstrap of the weights, whose spread the report carries.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bootstrap: Option<WeightBootstrap>,
    },
}

impl GateReference {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// What `evaluate` is asked for; none for the chi-square.
    pub fn weighted_request(&self, alpha: f64) -> Option<WeightedReferenceRequest> {
        match self {
            Self::ChiSquare => None,
            Self::WeightedChiSquare { bootstrap } => Some(WeightedReferenceRequest {
                levels: vec![alpha],
                bootstrap: *bootstrap,
            }),
        }
    }
}

/// The gate: declared, with no default.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GateRule {
    pub statistic: GateStatistic,
    pub alpha: f64,
    pub multiplicity: Multiplicity,
    /// The reference the information statistic's p-value is read from; the chi-square when absent.
    #[serde(default, skip_serializing_if = "GateReference::is_default")]
    pub reference: GateReference,
}

/// Terms of one covariate on one individual parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateSpec {
    pub individual_parameter: String,
    pub covariate: String,
    pub entry: EffectEntry,
    /// The chart of a numeric covariate's linear and spline terms; from its declaration when
    /// absent (the log chart for a declared positive lower bound, else the identity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chart: Option<CovariateChart>,
    pub forms: Vec<FormSpec>,
}

/// One form of a candidate. A reference left out is the median of the subjects' values, and a
/// reference level the most frequent level: data-derived defaults the report records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FormSpec {
    Linear {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reference: Option<f64>,
    },
    FractionalPolynomial {
        powers: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reference: Option<f64>,
    },
    RestrictedCubicSpline {
        knots: KnotSpec,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reference: Option<f64>,
    },
    TreatmentContrasts {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reference_level: Option<String>,
    },
}

/// Where a spline's knots are.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum KnotSpec {
    /// Quantiles of the subjects' chart coordinates (linear interpolation between order
    /// statistics), at least three, increasing, inside `(0, 1)`.
    Quantiles { quantiles: Vec<f64> },
    /// Knots in the covariate's own units.
    Values { values: Vec<f64> },
}

/// Which candidates a confirmation fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ConfirmSelect {
    /// Every candidate the gate passed.
    Passed,
    /// The `count` evaluated candidates with the smallest gate p-values.
    Top { count: usize },
}

/// Fits of selected candidates from the null: a post-selection, exploratory comparison of the
/// score statistic with the objective's own change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConfirmSpec {
    pub select: ConfirmSelect,
    pub optimizer: OptimizerKind,
    pub fit: FitRequest,
}

impl CovariateScreeningRequest {
    pub fn validate(&self) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        if self.schema_version != COVARIATE_SCREENING_REQUEST_SCHEMA {
            return refuse(format!(
                "unsupported covariate screening request schema {}",
                self.schema_version
            ));
        }
        if !(self.gate.alpha > 0.0 && self.gate.alpha < 1.0) {
            return refuse(format!(
                "the gate's alpha must lie in (0, 1), got {}",
                self.gate.alpha
            ));
        }
        if let GateReference::WeightedChiSquare { bootstrap } = self.gate.reference {
            if self.gate.statistic == GateStatistic::Robust {
                return refuse(
                    "the robust statistic has no weighted reference (its weights are one by \
                     construction): use `statistic: information` with a weighted reference"
                        .into(),
                );
            }
            if bootstrap.is_some_and(|b| b.draws == 0) {
                return refuse("a weight bootstrap needs at least one draw".into());
            }
        }
        if self.candidates.is_empty() {
            return refuse("a covariate screen declares no candidate".into());
        }
        for candidate in &self.candidates {
            if candidate.forms.is_empty() {
                return refuse(format!(
                    "the candidate {} on {} declares no form",
                    candidate.covariate, candidate.individual_parameter
                ));
            }
            for form in &candidate.forms {
                if let FormSpec::RestrictedCubicSpline {
                    knots: KnotSpec::Quantiles { quantiles },
                    ..
                } = form
                {
                    if quantiles.len() < 3
                        || quantiles.iter().any(|q| !(*q > 0.0 && *q < 1.0))
                        || quantiles.windows(2).any(|w| w[0] >= w[1])
                    {
                        return refuse(format!(
                            "spline knot quantiles must be at least three, increasing and inside \
                             (0, 1), got {quantiles:?}"
                        ));
                    }
                }
            }
        }
        if let Some(ConfirmSpec {
            select: ConfirmSelect::Top { count: 0 },
            ..
        }) = &self.confirm
        {
            return refuse(
                "a confirmation of the top candidates needs a count of at least one".into(),
            );
        }
        Ok(())
    }
}
