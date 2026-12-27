//! The proposal request (`mantra.effect-proposal-request/v1alpha1`): the library, the solvers, the
//! complexity rule and the resampling. Nothing in it has a default: the library is a scientific
//! prior, and thresholds and penalties are analysis settings, never model semantics.

use crate::samples::{EffectSamples, InputDeclaration, InputKind};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const REQUEST_SCHEMA: &str = "mantra.effect-proposal-request/v1alpha1";

/// The chart a `linear` term reads its input on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InputChart {
    Identity,
    Log,
}

/// One candidate function of one input. Every function is dimensionless and zero at the input's
/// reference: with `x = z / reference` and `u = (z - reference) / scale`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TermSpec {
    /// `u`, or `ln x` on the log chart.
    Linear { chart: InputChart },
    /// `x^p - 1`.
    Power { p: f64 },
    /// `ln x`.
    Log,
    /// `sqrt(x) - 1`.
    Sqrt,
    /// `exp(rate u) - 1`.
    Exp { rate: f64 },
    /// `x / (kappa + x) - 1 / (kappa + 1)`.
    Saturating { kappa: f64 },
    /// `ln(x / (kappa + x)) + ln(kappa + 1)`: on a log chart, the target multiplied by a
    /// saturating factor (a maturation), which no sum of the other terms is.
    LogSaturating { kappa: f64 },
    /// One indicator per level other than the reference level (a categorical input).
    Contrasts,
}

impl TermSpec {
    /// The term's name after its input's, as an interaction and a report spell it.
    pub fn word(&self) -> String {
        match self {
            TermSpec::Linear {
                chart: InputChart::Identity,
            } => "linear".into(),
            TermSpec::Linear {
                chart: InputChart::Log,
            } => "linear_log".into(),
            TermSpec::Power { p } => format!("power({p})"),
            TermSpec::Log => "log".into(),
            TermSpec::Sqrt => "sqrt".into(),
            TermSpec::Exp { rate } => format!("exp({rate})"),
            TermSpec::Saturating { kappa } => format!("saturating({kappa})"),
            TermSpec::LogSaturating { kappa } => format!("log_saturating({kappa})"),
            TermSpec::Contrasts => "contrasts".into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LibraryInput {
    /// A declared input of the samples.
    pub input: String,
    /// The value every term of a numeric input is zero at, in the input's unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<f64>,
    /// The identity chart's scale, in the input's unit: needed by `linear` on the identity chart
    /// and by `exp`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// A categorical input's reference level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_level: Option<String>,
    pub terms: Vec<TermSpec>,
}

/// The product of two declared terms, each named `<input>:<term>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InteractionSpec {
    pub left: String,
    pub right: String,
}

/// Which parents an interaction needs in a support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Heredity {
    Strong,
    Weak,
    None,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Library {
    pub inputs: Vec<LibraryInput>,
    /// Second-order interactions; none is an empty list.
    pub interactions: Vec<InteractionSpec>,
    /// Required where an interaction is declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heredity: Option<Heredity>,
    /// Columns whose absolute correlation over the rows in use is at or above this are one
    /// equivalence class.
    pub collinearity: f64,
}

/// Which rows the regression reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RowSelection {
    /// Subject and event rows; design points are evaluated, never fitted.
    Observed,
    DesignPoints,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ColumnScale {
    /// Each column divided by its standard deviation over the rows in use.
    PerColumnSd,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Weights {
    None,
    /// Each row's declared `weight`.
    Declared,
    /// `1 / teacher_sd^2`.
    TeacherPrecision,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SolverSpec {
    /// Sequentially thresholded least squares: one support per threshold, the thresholds on the
    /// scaled coefficients. `ridge` is added to the diagonal of the scaled columns' correlation
    /// matrix in the thresholding iterations only, never in the reported fit.
    Stlsq {
        thresholds: Vec<f64>,
        ridge: f64,
        max_iterations: usize,
    },
    /// The LASSO path: `lambdas` penalties, log-spaced from the smallest that empties the support
    /// down to `min_ratio` of it.
    Lasso {
        lambdas: usize,
        min_ratio: f64,
        max_iterations: usize,
    },
}

impl SolverSpec {
    pub fn word(&self) -> &'static str {
        match self {
            SolverSpec::Stlsq { .. } => "stlsq",
            SolverSpec::Lasso { .. } => "lasso",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ComplexityRule {
    /// The smallest support whose held-out squared error over folds of the resampling units is
    /// within one standard error (of the paired difference) of the path's minimum.
    OneSe { folds: usize, seed: u64 },
    /// The minimum of `n ln(RSS / n) + ln(n) k` on the unpenalized fit.
    Bic,
    /// The smallest support the teacher cannot be told apart from: its weighted mean squared
    /// residual is at most `factor` times the rows' mean teacher variance (`teacher_sd^2`), the
    /// discrepancy principle. Every fitted row needs a `teacher_sd`. Where no support of the path
    /// is that close, the closest is chosen and the report says the rule was not met.
    TeacherDiscrepancy { factor: f64 },
    /// `teacher_discrepancy`, and close to the teacher where the inputs vary apart (issue #378):
    /// the support, fitted on the subjects' rows, must also have a mean squared residual at the
    /// samples' design points of at most `design_factor` times their mean teacher variance. Only
    /// design points inside every numeric input's fitted range are read; one outside is counted
    /// and never scored. The two scores are reported apart and no design point is fitted, so the
    /// request's `rows` must be `observed`. Where no support meets both, the one whose worse
    /// score, as a multiple of its limit, is smallest is chosen and the rule was not met.
    TeacherDiscrepancyAtDesign { factor: f64, design_factor: f64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Resampling {
    /// Bootstrap resamples of the units; zero runs none.
    pub resamples: usize,
    pub seed: u64,
    /// A support at or above this frequency is retained as a proposal.
    pub retain_min_frequency: f64,
    pub max_proposals: usize,
}

/// A discovery and confirmation split of the units: the proposal reads the discovery units only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Split {
    pub discovery_fraction: f64,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProposalRequest {
    pub schema_version: String,
    pub library: Library,
    pub rows: RowSelection,
    pub column_scale: ColumnScale,
    pub weights: Weights,
    pub solvers: Vec<SolverSpec>,
    pub complexity: ComplexityRule,
    pub resampling: Resampling,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<Split>,
    /// The prefix of the lowered parameters' ids: `<prefix>_0` the constant, `<prefix>_<k>` the
    /// coefficients.
    pub coefficient_prefix: String,
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

impl Library {
    /// The library against the declared inputs it reads: every refusal names what it found.
    pub fn validate(&self, inputs: &[InputDeclaration]) -> Result<()> {
        if self.inputs.is_empty() {
            return Err(invalid(
                "the library declares no input; it has no default".into(),
            ));
        }
        if !(self.collinearity > 0.0 && self.collinearity <= 1.0) {
            return Err(invalid(format!(
                "library.collinearity must lie in (0, 1], not {}",
                self.collinearity
            )));
        }
        for (k, entry) in self.inputs.iter().enumerate() {
            if self.inputs[..k].iter().any(|o| o.input == entry.input) {
                return Err(invalid(format!(
                    "the library lists input {:?} twice",
                    entry.input
                )));
            }
            let Some(declared) = inputs.iter().find(|i| i.id == entry.input) else {
                return Err(invalid(format!(
                    "the library names input {:?}, which the samples do not declare",
                    entry.input
                )));
            };
            if entry.terms.is_empty() {
                return Err(invalid(format!(
                    "the library declares no term for input {:?}",
                    entry.input
                )));
            }
            for (t, term) in entry.terms.iter().enumerate() {
                if entry.terms[..t].contains(term) {
                    return Err(invalid(format!(
                        "the library lists {}:{} twice",
                        entry.input,
                        term.word()
                    )));
                }
            }
            match &declared.domain {
                InputKind::Categorical { levels } => {
                    if entry.terms != [TermSpec::Contrasts] {
                        return Err(invalid(format!(
                            "categorical input {:?} takes the `contrasts` term alone",
                            entry.input
                        )));
                    }
                    match &entry.reference_level {
                        Some(level) if levels.contains(level) => {}
                        Some(level) => {
                            return Err(invalid(format!(
                                "input {:?} has no level {level:?} to take as its reference",
                                entry.input
                            )))
                        }
                        None => {
                            return Err(invalid(format!(
                                "categorical input {:?} needs a reference_level",
                                entry.input
                            )))
                        }
                    }
                }
                InputKind::Numeric { .. } => {
                    let Some(reference) = entry.reference else {
                        return Err(invalid(format!(
                            "numeric input {:?} needs a reference",
                            entry.input
                        )));
                    };
                    if !reference.is_finite() {
                        return Err(invalid(format!(
                            "input {:?}: the reference is not finite",
                            entry.input
                        )));
                    }
                    for term in &entry.terms {
                        let needs_scale = matches!(
                            term,
                            TermSpec::Linear {
                                chart: InputChart::Identity
                            } | TermSpec::Exp { .. }
                        );
                        if needs_scale && !entry.scale.is_some_and(|s| s.is_finite() && s > 0.0) {
                            return Err(invalid(format!(
                                "{}:{} needs a positive scale",
                                entry.input,
                                term.word()
                            )));
                        }
                        let needs_positive_reference = !needs_scale;
                        if needs_positive_reference
                            && !matches!(term, TermSpec::Contrasts)
                            && reference <= 0.0
                        {
                            return Err(invalid(format!(
                                "{}:{} reads the input as a ratio to its reference, which must be positive",
                                entry.input,
                                term.word()
                            )));
                        }
                        match term {
                            TermSpec::Contrasts => {
                                return Err(invalid(format!(
                                    "numeric input {:?} cannot take `contrasts`",
                                    entry.input
                                )))
                            }
                            TermSpec::Power { p } if !(p.is_finite() && *p != 0.0) => {
                                return Err(invalid(format!(
                                    "{}: a power must be finite and not zero (zero is `log`)",
                                    entry.input
                                )))
                            }
                            TermSpec::Exp { rate } if !(rate.is_finite() && *rate != 0.0) => {
                                return Err(invalid(format!(
                                    "{}: an exp rate must be finite and not zero",
                                    entry.input
                                )))
                            }
                            TermSpec::Saturating { kappa } | TermSpec::LogSaturating { kappa }
                                if !(kappa.is_finite() && *kappa > 0.0) =>
                            {
                                return Err(invalid(format!(
                                    "{}: a saturating kappa must be positive",
                                    entry.input
                                )))
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        if !self.interactions.is_empty() && self.heredity.is_none() {
            return Err(invalid(
                "the library declares interactions and no heredity rule".into(),
            ));
        }
        Ok(())
    }
}

impl ProposalRequest {
    /// The request against the samples it is to read: every refusal names what it found.
    pub fn validate(&self, samples: &EffectSamples) -> Result<()> {
        if self.schema_version != REQUEST_SCHEMA {
            return Err(invalid(format!(
                "the proposal request declares schema {:?}, not {REQUEST_SCHEMA:?}",
                self.schema_version
            )));
        }
        self.library.validate(&samples.inputs)?;
        if self.solvers.is_empty() {
            return Err(invalid("the request declares no solver".into()));
        }
        for solver in &self.solvers {
            match solver {
                SolverSpec::Stlsq {
                    thresholds,
                    ridge,
                    max_iterations,
                } => {
                    if thresholds.is_empty()
                        || thresholds.iter().any(|t| !(t.is_finite() && *t >= 0.0))
                    {
                        return Err(invalid(
                            "stlsq needs at least one finite threshold that is not negative".into(),
                        ));
                    }
                    if !(ridge.is_finite() && *ridge >= 0.0) || *max_iterations == 0 {
                        return Err(invalid(
                            "stlsq needs a ridge that is not negative and at least one iteration"
                                .into(),
                        ));
                    }
                }
                SolverSpec::Lasso {
                    lambdas,
                    min_ratio,
                    max_iterations,
                } => {
                    if *lambdas < 2
                        || !(*min_ratio > 0.0 && *min_ratio < 1.0)
                        || *max_iterations == 0
                    {
                        return Err(invalid(
                            "lasso needs at least two penalties, a min_ratio inside (0, 1) and at least one iteration".into(),
                        ));
                    }
                }
            }
        }
        match self.complexity {
            ComplexityRule::OneSe { folds, .. } if folds < 2 => {
                return Err(invalid("the one_se rule needs at least two folds".into()))
            }
            ComplexityRule::TeacherDiscrepancy { factor }
                if !(factor.is_finite() && factor > 0.0) =>
            {
                return Err(invalid(
                    "the teacher_discrepancy rule needs a positive factor".into(),
                ))
            }
            ComplexityRule::TeacherDiscrepancyAtDesign {
                factor,
                design_factor,
            } => {
                if !(factor.is_finite()
                    && factor > 0.0
                    && design_factor.is_finite()
                    && design_factor > 0.0)
                {
                    return Err(invalid(
                        "the teacher_discrepancy_at_design rule needs a positive factor and a positive design_factor"
                            .into(),
                    ));
                }
                if self.rows != RowSelection::Observed {
                    return Err(invalid(
                        "the teacher_discrepancy_at_design rule scores design points a support was not fitted on; declare rows: observed"
                            .into(),
                    ));
                }
            }
            _ => {}
        }
        let r = &self.resampling;
        if !(r.retain_min_frequency > 0.0 && r.retain_min_frequency <= 1.0) || r.max_proposals == 0
        {
            return Err(invalid(
                "resampling needs retain_min_frequency in (0, 1] and max_proposals of at least one"
                    .into(),
            ));
        }
        if let Some(split) = &self.split {
            if !(split.discovery_fraction > 0.0 && split.discovery_fraction < 1.0) {
                return Err(invalid(
                    "split.discovery_fraction must lie strictly between 0 and 1".into(),
                ));
            }
        }
        if self.coefficient_prefix.is_empty()
            || !self
                .coefficient_prefix
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(invalid(
                "coefficient_prefix must be a non-empty identifier".into(),
            ));
        }
        Ok(())
    }
}
