//! Saddle audits and curvature-guided resets for single-level population fits (issue #286,
//! `docs/saddle-audit.md`).
//!
//! An optimizer's convergence test reads the gradient: at an exactly stationary saddle it stops at
//! once (`validation/uncertainty_failure` S3). Under a declared [`SaddleAuditRequest`] every exit a
//! fit reports as converged is audited before it is accepted: the observed Hessian `K` of the
//! declared objective, in the fit's chart (the pullback Hessian under its additive retraction, the
//! Laplace log-determinant included), is read against a declared positive-definite search metric
//! `G = L L^T` through `A = L^-1 K L^-T`. Under `escape`, reliable negative curvature at a
//! stationary point is followed by a bounded eigenstep accepted only on an actual decrease the
//! objective resolves, and the optimizer resumes from it with fresh state, within the fit's one
//! iteration budget. Every audit, trial and reset is reported (`FitResult::saddle_audit`); a
//! clear audit is never a certificate of a minimum.

pub mod analytic;
mod controller;
mod population;

#[cfg(test)]
pub(crate) use population::require_supported;
#[cfg(test)]
mod tests;

use crate::episode::{EpisodeDriver, EpisodeEnd, EpisodeStop};
use crate::metric_spectrum::MetricSpectrum;
use crate::run_context::FitRunContext;
use crate::FitResult;
use mantra_engine::eval_counts::EvalCounts;
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub(crate) use controller::run_controller;

/// The default number of resets an `escape` audit may attempt over a fit.
pub const DEFAULT_SADDLE_MAX_RESETS: usize = 1;
/// The default radius of an escape step's first trial, in the declared metric's units.
pub const DEFAULT_SADDLE_INITIAL_RADIUS: f64 = 1.0;
/// The default radius below which an escape step is not tried.
pub const DEFAULT_SADDLE_MIN_RADIUS: f64 = 1e-6;
/// The default number of trial radii of one escape attempt.
pub const DEFAULT_SADDLE_MAX_TRIALS: usize = 8;
/// What a refused escape trial's radius is multiplied by.
pub const SADDLE_RADIUS_SHRINK: f64 = 0.25;

/// Whether a fit audits its convergence for negative curvature, and whether it acts on it.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SaddlePolicy {
    /// No audit: the fit reports what its optimizer's convergence test says, as it always did.
    #[default]
    Off,
    /// Audit every converged exit and report it; never move the point.
    Audit,
    /// Audit, and at a stationary point with reliable negative curvature take a bounded eigenstep
    /// and resume the optimizer, up to `max_resets` times.
    Escape,
}

impl SaddlePolicy {
    pub fn is_off(&self) -> bool {
        *self == Self::Off
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Audit => "audit",
            Self::Escape => "escape",
        }
    }
}

impl std::str::FromStr for SaddlePolicy {
    type Err = String;
    fn from_str(text: &str) -> std::result::Result<Self, String> {
        match text {
            "off" => Ok(Self::Off),
            "audit" => Ok(Self::Audit),
            "escape" => Ok(Self::Escape),
            other => Err(format!(
                "unknown saddle policy `{other}` (expected off, audit or escape)"
            )),
        }
    }
}

/// The positive-definite metric that measures an audit's curvature and the length of an escape
/// step. Unit-reference unless declared otherwise (issue #286, second decision gate): an
/// information metric is singular exactly where an exchange symmetry puts a saddle
/// (`validation/saddle_reset`), and the unit-reference metric carries no information.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SaddleMetric {
    /// `G = D^-2`, `D` the chart's own coordinate units (`chart_units.rs`): one for a logged or
    /// logit coordinate, the row effect's prior standard deviation for a strict-lower
    /// log-Cholesky coordinate. A `real`-domain fixed effect on the identity chart and a
    /// `nonnegative` one on the square chart have no unit of their own; each needs a declared
    /// scale in `scales` (by parameter id), or the audit is refused by name. A length, not
    /// information.
    UnitReference {
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        scales: BTreeMap<String, f64>,
    },
    /// The fit's Fisher-type search metric at the audited point (`rbfgs::assemble_metric`'s
    /// blocks, cross blocks dropped), with no ridge: a metric that is not numerically positive
    /// definite makes the audit inconclusive by name.
    Information,
}

impl SaddleMetric {
    pub fn label(&self) -> &'static str {
        match self {
            Self::UnitReference { .. } => "unit_reference",
            Self::Information => "information",
        }
    }
}

/// An opt-in analysis request (issue #286): audit a fit's convergence for negative observed
/// curvature, and optionally escape it. Default `off` adds no evaluation and no serialized field.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaddleAuditRequest {
    #[serde(default, skip_serializing_if = "SaddlePolicy::is_off")]
    pub policy: SaddlePolicy,
    /// The metric; unit-reference with no declared scales when absent ([`Self::resolved_metric`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<SaddleMetric>,
    /// How many resets an `escape` audit may attempt over the whole fit (default
    /// [`DEFAULT_SADDLE_MAX_RESETS`]). An attempt whose every trial is refused counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_resets: Option<usize>,
    /// The stationarity gate `sqrt(g' G^-1 g)`, in the metric's units; default the plateau bound
    /// `gradient_tolerance * plateau_gradient_multiplier` the fitters already accept. Outside it
    /// an exit is reported as not stationary and is never escaped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_tolerance: Option<f64>,
    /// The curvature, in the metric's units, below which a negative eigenvalue is not acted on;
    /// default `4 delta_f / r^2`, the curvature whose step of the initial radius cannot change the
    /// objective by more than twice what it resolves (`delta_f`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curvature_tolerance: Option<f64>,
    /// The first trial radius of an escape step, in the metric's units (default
    /// [`DEFAULT_SADDLE_INITIAL_RADIUS`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_radius: Option<f64>,
    /// The radius below which no trial is made (default [`DEFAULT_SADDLE_MIN_RADIUS`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_radius: Option<f64>,
    /// Trial radii per escape attempt (default [`DEFAULT_SADDLE_MAX_TRIALS`]); each refused trial
    /// quarters the radius.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_trials: Option<usize>,
}

impl SaddleAuditRequest {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The request as a fit records it: `None` when off.
    pub fn recorded(&self) -> Option<Self> {
        (!self.is_default()).then(|| self.clone())
    }

    /// The values the request names, checked; and that an `off` or `audit` request names nothing
    /// it cannot use.
    pub fn validate(&self) -> Result<()> {
        let invalid = |message: String| Err(MantraError::Validation(message));
        if self.policy.is_off() {
            if !self.is_default() {
                return invalid(
                    "saddle_audit settings are declared but its policy is off: declare policy \
                     audit or escape (issue #286)"
                        .into(),
                );
            }
            return Ok(());
        }
        if let SaddleMetric::UnitReference { scales } = &self.resolved_metric() {
            for (name, scale) in scales {
                if !(scale.is_finite() && *scale > 0.0) {
                    return invalid(format!(
                        "saddle_audit unit-reference scale for {name} must be finite and \
                         positive, got {scale}"
                    ));
                }
            }
        }
        if self.policy == SaddlePolicy::Audit {
            for (knob, declared) in [
                ("max_resets", self.max_resets.is_some()),
                ("initial_radius", self.initial_radius.is_some()),
                ("min_radius", self.min_radius.is_some()),
                ("max_trials", self.max_trials.is_some()),
            ] {
                if declared {
                    return invalid(format!(
                        "saddle_audit {knob} has no effect under policy audit, which never moves \
                         the point: declare policy escape (issue #286)"
                    ));
                }
            }
        }
        for (knob, value) in [
            ("gradient_tolerance", self.gradient_tolerance),
            ("curvature_tolerance", self.curvature_tolerance),
        ] {
            if let Some(value) = value {
                if !(value.is_finite() && value >= 0.0) {
                    return invalid(format!(
                        "saddle_audit {knob} must be finite and nonnegative, got {value}"
                    ));
                }
            }
        }
        for (knob, value) in [
            ("initial_radius", self.initial_radius),
            ("min_radius", self.min_radius),
        ] {
            if let Some(value) = value {
                if !(value.is_finite() && value > 0.0) {
                    return invalid(format!(
                        "saddle_audit {knob} must be finite and positive, got {value}"
                    ));
                }
            }
        }
        let resolved_initial = self.initial_radius.unwrap_or(DEFAULT_SADDLE_INITIAL_RADIUS);
        let resolved_min = self.min_radius.unwrap_or(DEFAULT_SADDLE_MIN_RADIUS);
        if resolved_min > resolved_initial {
            return invalid(format!(
                "saddle_audit min_radius {resolved_min} exceeds initial_radius {resolved_initial}"
            ));
        }
        if self.max_trials == Some(0) {
            return invalid("saddle_audit max_trials must be at least one".into());
        }
        Ok(())
    }

    /// The metric the audit uses: the declared one, or unit-reference with no declared scales.
    pub fn resolved_metric(&self) -> SaddleMetric {
        self.metric.clone().unwrap_or(SaddleMetric::UnitReference {
            scales: BTreeMap::new(),
        })
    }

    /// Every rule with its default filled in, for `config`.
    pub(crate) fn resolved(&self, config: &crate::FitConfig) -> ResolvedSaddleAudit {
        ResolvedSaddleAudit {
            metric: self.resolved_metric(),
            max_resets: self.max_resets.unwrap_or(match self.policy {
                SaddlePolicy::Escape => DEFAULT_SADDLE_MAX_RESETS,
                _ => 0,
            }),
            gradient_tolerance: self
                .gradient_tolerance
                .unwrap_or(config.gradient_tolerance * config.plateau_gradient_multiplier),
            curvature_tolerance: self.curvature_tolerance,
            initial_radius: self.initial_radius.unwrap_or(DEFAULT_SADDLE_INITIAL_RADIUS),
            min_radius: self.min_radius.unwrap_or(DEFAULT_SADDLE_MIN_RADIUS),
            max_trials: self.max_trials.unwrap_or(DEFAULT_SADDLE_MAX_TRIALS),
            acceptance_ratio: config.stopping.acceptance_ratio(),
            max_iterations: config.max_iterations,
        }
    }
}

/// A request with every default filled in, as the report records it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedSaddleAudit {
    pub metric: SaddleMetric,
    pub max_resets: usize,
    pub gradient_tolerance: f64,
    /// `None`: `4 delta_f / initial_radius^2` at each audit, recorded there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curvature_tolerance: Option<f64>,
    pub initial_radius: f64,
    pub min_radius: f64,
    pub max_trials: usize,
    /// The agreement-ratio threshold an escape step is held to: the fit's own trust-region rule
    /// (`StoppingPolicy::acceptance_ratio`).
    pub acceptance_ratio: f64,
    /// The one iteration budget every episode of the fit shares.
    pub max_iterations: usize,
}

/// What an audit concluded about the curvature at its anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurvatureClassification {
    /// The smallest eigenvalue of `A` is below `-(curvature_tolerance + allowance)`. Negative
    /// curvature near stationarity supports an escape; it does not tell a saddle from a maximum.
    NegativeCurvatureDetected,
    /// The smallest eigenvalue is within `curvature_tolerance + allowance` of zero.
    NearFlat,
    /// Every eigenvalue is above `curvature_tolerance + allowance`: a necessary condition for a
    /// local minimum, not a proof of one (a higher-order saddle remains possible).
    NoNegativeCurvatureToTolerance,
    /// The curvature could not be assessed; `detail` says why.
    Inconclusive,
}

impl CurvatureClassification {
    pub fn name(self) -> &'static str {
        match self {
            Self::NegativeCurvatureDetected => "negative_curvature_detected",
            Self::NearFlat => "near_flat",
            Self::NoNegativeCurvatureToTolerance => "no_negative_curvature_to_tolerance",
            Self::Inconclusive => "inconclusive",
        }
    }
}

/// The audit's verdict on the point the fit reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SaddleOutcome {
    /// The final point was audited stationary with no negative curvature to tolerance.
    NoNegativeCurvatureToTolerance,
    /// The final point was audited stationary and near flat along its weakest direction.
    NearFlat,
    /// The final point is stationary with reliable negative curvature the fit did not escape:
    /// its resets ran out, or no step along it could be evaluated.
    NegativeCurvatureRemains,
    /// The observed Hessian has reliable negative curvature at the final point, but no step
    /// along it, at any trial radius, decreased the objective by more than it resolves: the
    /// objective does not confirm the quadratic model. No second-order assessment.
    NegativeCurvatureUnconfirmed,
    /// The final point's curvature could not be assessed.
    Inconclusive,
    /// The final point is outside the stationarity gate: a first-order exit with no
    /// stationarity certificate.
    NotStationary,
    /// The fit did not end on an exit the audit reads (not converged, budget, a stop).
    NotAudited,
}

impl SaddleOutcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::NoNegativeCurvatureToTolerance => "no_negative_curvature_to_tolerance",
            Self::NearFlat => "near_flat",
            Self::NegativeCurvatureRemains => "negative_curvature_remains",
            Self::NegativeCurvatureUnconfirmed => "negative_curvature_unconfirmed",
            Self::Inconclusive => "inconclusive",
            Self::NotStationary => "not_stationary",
            Self::NotAudited => "not_audited",
        }
    }
}

/// One coordinate's component of a direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectionComponent {
    pub coordinate: String,
    pub value: f64,
}

/// What the objective cannot resolve at an anchor, `delta_f`: the largest of its terms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveAllowance {
    /// `generic_ode` solver error (`population_objective_noise_floor`); zero elsewhere.
    pub solver: f64,
    /// The objective at nominal modes against the objective with modes solved
    /// `REFERENCE_ETA_TOLERANCE_FACTOR` tighter.
    pub mode_tolerance: f64,
    /// Rounding of the population sum, `8 eps sum_i max(1, |f_i|)`.
    pub rounding: f64,
    pub total: f64,
}

/// What the witness's curvature is held to beyond the curvature tolerance: the sum of the
/// eigenpair residual and the null convention. The reference's shift is recorded, and decides
/// which eigenvalues form a cluster; the classification reads the reference itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurvatureAllowance {
    /// `||A - A_ref||_2`, Weyl's bound on every eigenvalue's shift between the Hessian and its
    /// reference.
    pub reference_shift: f64,
    /// The eigenpair residual `||A u - lambda u||` of the witness.
    pub eigen_residual: f64,
    /// `NULL_EIGENVALUE_RELATIVE_TOLERANCE * max |lambda|`, the repository's null convention.
    pub relative_null: f64,
    pub total: f64,
}

/// The curvature an audit read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurvatureEvidence {
    /// The eigenvalues of `A = L^-1 K L^-T`, descending.
    pub eigenvalues: Vec<f64>,
    /// `u' A_ref u` of the witness in the reference the curvature is classified by (issue #297:
    /// the observed Hessian with modes solved `REFERENCE_ETA_TOLERANCE_FACTOR` tighter, at the
    /// stationary point unresolvable Newton corrections reach), when the problem has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_curvature: Option<f64>,
    /// How that reference was reached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<crate::metric_spectrum::MetricAccuracy>,
    pub allowance: CurvatureAllowance,
    pub curvature_tolerance: f64,
    pub curvature_tolerance_basis: String,
    /// Eigenvalues of `A` within the allowance of the smallest one.
    pub cluster_size: usize,
    /// `v' K v` of the witness direction (with `v' G v = 1`).
    pub witness_curvature: f64,
    /// The witness `v = L^-T u` in chart coordinates, signed for descent (`g' v <= 0`).
    pub direction: Vec<DirectionComponent>,
    /// `g' v`.
    pub gradient_along_direction: f64,
    /// The witness was evaluated in both signs because the objective cannot tell their
    /// predicted decreases apart.
    pub tied_sign: bool,
}

/// One coordinate of a unit-reference metric: its scale and where it came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricCoordinate {
    pub coordinate: String,
    pub scale: f64,
    pub source: String,
}

/// The metric an audit used, and where every part of it came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricProvenance {
    pub kind: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coordinates: Vec<MetricCoordinate>,
    /// The information metric's spectrum with no ridge (`metric_spectrum::spectrum_without_ridge`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectrum: Option<MetricSpectrum>,
    /// Per-block notes of the information metric's assembly (Auto switches, replaced blocks).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assembly: Vec<String>,
    /// `false`: the metric could not be used; the audit is inconclusive.
    pub usable: bool,
}

/// One trial of an escape attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EscapeTrial {
    /// The step's length in the metric's units.
    pub radius: f64,
    /// `+1` or `-1`: the witness direction or its opposite.
    pub sign: i8,
    /// `-(g' s + s' K s / 2)`.
    pub predicted_decrease: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_decrease: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agreement_ratio: Option<f64>,
    pub accepted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection: Option<String>,
}

/// The optimizer episode that followed an accepted reset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResumedEpisode {
    pub first_iteration: usize,
    pub iterations: usize,
    pub stop: EpisodeStop,
    pub converged: bool,
}

/// One audit of a converged exit, and the escape attempt that followed it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SaddleAudit {
    /// The number of iterations the fit had recorded at the anchor.
    pub anchor_iteration: usize,
    /// The exit audited.
    pub trigger: EpisodeStop,
    pub objective: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_metric_norm: Option<f64>,
    /// Whether `gradient_metric_norm` is inside the stationarity gate.
    pub stationary: bool,
    pub classification: CurvatureClassification,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curvature: Option<CurvatureEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_allowance: Option<ObjectiveAllowance>,
    pub metric: MetricProvenance,
    /// Whether an escape was attempted at this anchor (a reset, counted against `max_resets`).
    pub escape_attempted: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trials: Vec<EscapeTrial>,
    pub reset_accepted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resumed: Option<ResumedEpisode>,
    /// The evaluations the audit and its trials spent (the resumed episode's are in its trace).
    #[serde(
        default,
        skip_serializing_if = "mantra_engine::eval_counts::EvalCounts::is_zero"
    )]
    pub work: EvalCounts,
}

/// Everything a fit's saddle audit did (issue #286).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SaddleAuditReport {
    pub request: SaddleAuditRequest,
    pub resolved: ResolvedSaddleAudit,
    /// The objective, its normalization and the curvature read.
    pub objective: String,
    pub hessian: String,
    /// How the first episode ended, and the last.
    pub first_stop: EpisodeStop,
    pub final_stop: EpisodeStop,
    pub resets_attempted: usize,
    pub resets_accepted: usize,
    pub audits: Vec<SaddleAudit>,
    pub outcome: SaddleOutcome,
}

/// The objective an audit reads, in the report's words: total negative log-likelihood, which is
/// not NONMEM's `-2 log L` objective function value.
pub(crate) const OBJECTIVE_NORMALIZATION: &str =
    "LaplaceContinuous total negative log-likelihood (one unit here is two OFV units of a \
     -2 log L objective)";
/// The curvature an audit reads.
pub(crate) const HESSIAN_DESCRIPTION: &str =
    "observed pullback Hessian of the objective under the fit's additive chart retraction (the \
     exact coordinate Hessian, Laplace log-determinant derivatives included; not the intrinsic \
     Riemannian Hessian away from a stationary point)";

/// What [`drive`] did: how the last episode ended, and the audit's report when one ran.
pub(crate) struct Driven {
    pub(crate) end: EpisodeEnd,
    pub(crate) report: Option<SaddleAuditReport>,
    /// The episodes resumed from lower modes the closing evaluation found (issue #385).
    pub(crate) lower_mode_resumes: Vec<crate::episode::LowerModeResume>,
}

/// Runs a fitter's episodes: one over the whole iteration budget, then, under a declared saddle
/// audit, the audits and the episodes its resets resume, then the closing evaluation and the
/// episodes resumed from the lower modes it finds (`crate::episode::resume_from_lower_modes`).
pub(crate) fn drive<'a, D: EpisodeDriver<'a>>(driver: &mut D) -> Result<Driven> {
    let config = driver.run().config;
    let request = &config.saddle_audit;
    let (end, report) = if request.policy.is_off() {
        request.validate()?;
        (driver.episode(config.max_iterations)?, None)
    } else {
        request.validate()?;
        population::require_supported(&driver.run().model, config)?;
        let first = driver.episode(config.max_iterations)?;
        let mut problem = population::PopulationSaddleProblem::new(driver);
        let (end, report) = run_controller(&mut problem, request, config, first)?;
        (end, Some(report))
    };
    let (end, lower_mode_resumes) = crate::episode::resume_from_lower_modes(driver, end)?;
    Ok(Driven {
        end,
        report,
        lower_mode_resumes,
    })
}

/// Finishes the run at the point [`drive`] left it, with the audit's report and what it changes
/// about the fit's verdict.
pub(crate) fn finish(
    run: FitRunContext<'_>,
    method: (&str, &str),
    driven: Driven,
) -> Result<FitResult> {
    let Driven {
        end,
        report,
        lower_mode_resumes,
    } = driven;
    let converged = end.converged
        && !report.as_ref().is_some_and(|report| {
            report.request.policy == SaddlePolicy::Escape
                && report.outcome == SaddleOutcome::NegativeCurvatureRemains
        });
    let mut result = run.finish(method, converged, end.resolution_stop)?;
    if end.stop == EpisodeStop::NoStep {
        result
            .boundary_diagnostics
            .push(no_step_diagnostic(&result));
    }
    if let Some(report) = &report {
        result.boundary_diagnostics.extend(diagnostics(report));
    }
    result
        .boundary_diagnostics
        .extend(crate::episode::lower_mode_resume_diagnostic(
            &lower_mode_resumes,
        ));
    result.saddle_audit = report;
    Ok(result)
}

/// The stop a line search ends on when it accepts no step with the gradient above the plateau
/// bound (`EpisodeStop::NoStep`), named (issue #103: a fit of an over-parameterized network ended
/// so with `converged: false` and nothing in the report saying why).
fn no_step_diagnostic(result: &FitResult) -> String {
    let norm = result
        .iterations
        .last()
        .map_or(f64::NAN, |iteration| iteration.gradient_norm);
    format!(
        "the line search accepted no step at the last iteration, with the gradient norm \
         ({norm:.3e}) above the plateau bound the noise-floor stop is held to (stop `no_step`); \
         the fit is not converged"
    )
}

/// The boundary diagnostics a saddle audit adds to a fit.
fn diagnostics(report: &SaddleAuditReport) -> Vec<String> {
    let mut lines = Vec::new();
    let last = report.audits.last();
    let curvature = |audit: &SaddleAudit| {
        audit
            .curvature
            .as_ref()
            .map(|evidence| {
                format!(
                    " (smallest eigenvalue {:.6e} in the {} metric's units)",
                    evidence.eigenvalues.last().copied().unwrap_or(f64::NAN),
                    report.resolved.metric.label()
                )
            })
            .unwrap_or_default()
    };
    if report.resets_accepted > 0 {
        lines.push(format!(
            "saddle_audit: {} of {} escape attempts were accepted and the fit resumed from each \
             (issue #286); the reported point is the last episode's",
            report.resets_accepted, report.resets_attempted
        ));
    }
    match report.outcome {
        SaddleOutcome::NegativeCurvatureRemains => {
            let audit = last.expect("an outcome read from an audit");
            lines.push(match report.request.policy {
                SaddlePolicy::Escape => format!(
                    "saddle_audit_negative_curvature: the fit stopped at a stationary point with \
                     reliable negative observed curvature{} that it did not escape within its \
                     resets and budget; it is not converged (issue #286)",
                    curvature(audit)
                ),
                _ => format!(
                    "saddle_audit_negative_curvature: the fit's convergence test was met at a \
                     stationary point with reliable negative observed curvature{}: a saddle or a \
                     maximum, not a minimum (policy audit does not move the point; issue #286)",
                    curvature(audit)
                ),
            });
        }
        SaddleOutcome::NegativeCurvatureUnconfirmed => {
            let audit = last.expect("an outcome read from an audit");
            lines.push(format!(
                "saddle_audit_negative_curvature_unconfirmed: the observed Hessian has negative                  curvature at the reported point{}, but no step along it decreased the objective                  by more than it resolves (largest decrease {:.3e} over {} trials): the fit keeps                  its first-order verdict and has no second-order assessment (issue #286)",
                curvature(audit),
                audit
                    .trials
                    .iter()
                    .filter_map(|trial| trial.actual_decrease)
                    .fold(f64::NEG_INFINITY, f64::max),
                audit.trials.len()
            ));
        }
        SaddleOutcome::Inconclusive => {
            let audit = last.expect("an outcome read from an audit");
            lines.push(format!(
                "saddle_audit_inconclusive: the curvature at the reported point could not be \
                 assessed ({}); the fit has no second-order assessment (issue #286)",
                audit.detail.as_deref().unwrap_or("no detail")
            ));
        }
        SaddleOutcome::NotStationary => {
            let audit = last.expect("an outcome read from an audit");
            lines.push(format!(
                "saddle_audit_not_stationary: the fit's exit ({}) is outside the stationarity \
                 gate (metric gradient norm {:.3e} > {:.3e}): a first-order exit with no \
                 stationarity certificate, not escaped (issue #286)",
                audit.trigger.name(),
                audit.gradient_metric_norm.unwrap_or(f64::NAN),
                report.resolved.gradient_tolerance
            ));
        }
        SaddleOutcome::NearFlat
        | SaddleOutcome::NoNegativeCurvatureToTolerance
        | SaddleOutcome::NotAudited => {}
    }
    lines
}

/// Refuses a non-default saddle audit at a fitter that has none (issue #286): the occasion,
/// group, group-chain and group-occasion fitters, the joint simultaneous step and the intrinsic
/// RTR comparator.
pub(crate) fn reject_for_entry_point(config: &crate::FitConfig, entry_point: &str) -> Result<()> {
    if config.saddle_audit.is_default() {
        return Ok(());
    }
    Err(MantraError::Unsupported(format!(
        "saddle_audit has no implementation under {entry_point}: the audit and its resets run on \
         the single-level LaplaceContinuous fitters (rtr, rbfgs, bfgs, lbfgs, natural_gradient, \
         fisher, euclidean) only (issue #286)"
    )))
}
