//! Engine-independent identifiers, statuses, and provenance.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

mod c_runtime_math;
pub mod equilibration;
pub mod math;
pub mod quantile;
pub mod steady_state;
pub mod unit_definitions;
pub mod units;

/// The scientific administration route of a canonical dose. Whether an IV dose is
/// instantaneous or finite-duration is determined by its common amount/rate/duration
/// fields, not by a different event kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DoseAdministration {
    Iv,
    Extravascular,
}

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(transparent)]
pub struct SubjectId(pub String);

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(transparent)]
pub struct SemanticId(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Unit {
    pub symbol: String,
}

impl Unit {
    /// A unit from its authored UCUM code. The code must parse as a multiplicative UCUM unit;
    /// the authored spelling is kept verbatim.
    pub fn new(symbol: impl Into<String>) -> Result<Self> {
        let unit = Self {
            symbol: symbol.into(),
        };
        unit.signature()?;
        Ok(unit)
    }

    /// The dimension and scale of this unit under the default engine.
    pub fn signature(&self) -> Result<units::UnitSignature> {
        units::engine()
            .signature(&self.symbol)
            .map_err(|e| MantraError::Validation(e.to_string()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    Warning,
    Failed,
    Unsupported,
    NotIdentifiable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Diagnostic {
    pub code: String,
    pub status: Status,
    pub message: String,
    #[serde(default)]
    pub context: BTreeMap<String, String>,
}

/// What the floating-point result of a computation is allowed to depend on (issue #17).
///
/// This is runtime policy: it never enters the model package or its hashes. Neither mode lets a
/// result depend on the thread count or on how the work was scheduled.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NumericalMode {
    /// Every reduction is a left fold in canonical index order, with no fused multiply-add and no
    /// reassociation. Two strict results of the same request are the same bits.
    #[default]
    Strict,
    /// The sums over subjects that make up the population objective and its exact derivatives
    /// are a [`ReductionOrder::PairwiseTree`] over the terms the strict fold adds, in the same
    /// order. `docs/execution-contract.md` lists those sums, and the ones that are a left fold in
    /// both modes. Everything inside one subject is computed as in [`NumericalMode::Strict`]. A
    /// relaxed result is not the bits of the strict one: it agrees with it to a tolerance, which
    /// `validation/execution` measures and that document states. Opt-in, and named in the result
    /// of a fit run under it.
    Relaxed,
}

/// The order in which per-task results are combined.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReductionOrder {
    /// Tasks are mapped in parallel into an index-ordered list and folded serially from the left.
    #[default]
    OrderedLeftFold,
    /// The index-ordered list is summed in adjacent pairs, level by level, an unpaired last term
    /// carried up unchanged: the shape a reduction takes when it is itself run in parallel. The
    /// shape depends on the number of terms and on nothing else.
    PairwiseTree,
}

/// How a subject's joint conditional derivative of third or fourth order is taken (issue #434):
/// the same derivative, computed two ways, or the choice between them left to the plan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JointPassRealization {
    /// The kernel carries the joint `[fixed_log; eta]` coordinate through every amount.
    #[default]
    Direct,
    /// The kernel carries its individual values as coordinates of their own, the records are
    /// scored over them and the residual parameters, and the sum is taken into the joint
    /// coordinate once per subject by Faà di Bruno's formula (`mantra_engine::factored_joint`).
    /// Exact, but not the direct pass's bits: it agrees with it to rounding, held by a declared
    /// tolerance in `docs/execution-contract.md`. Named in the result of a fit run under it, and
    /// refused by name for a plan whose records read the parameters other than through the
    /// kernel's individual values.
    Factored,
    /// The factored pass where the fit reads a joint pass and the plan is covered, and the direct
    /// pass everywhere else (issue #476; `mantra_fit::resolve_joint_pass`). Decided once from the
    /// plan, the data and the request, before any evaluation, never from a numerical failure. A
    /// request only: a result names the pass that ran, never this. Whatever resolves no choice
    /// takes the direct pass.
    Auto,
}

impl JointPassRealization {
    pub const NAMES: &'static [&'static str] = &["auto", "direct", "factored"];

    /// Whether the direct pass runs: every value but [`Self::Factored`], an `auto` that nothing
    /// resolved included.
    pub fn is_direct(&self) -> bool {
        *self != Self::Factored
    }

    /// The pass that runs under this value as it stands: `auto` unresolved is the direct pass.
    pub fn taken(self) -> Self {
        match self {
            Self::Direct | Self::Auto => Self::Direct,
            Self::Factored => Self::Factored,
        }
    }

    fn is_unstated(&self) -> bool {
        *self == Self::Direct
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "direct" => Some(Self::Direct),
            "factored" => Some(Self::Factored),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

/// How the gradient of a plan's records is taken through a numerically integrated `generic_ode`
/// (issue #329, slice 5): the same derivative, computed two ways.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OdeGradientRealization {
    /// Forward sensitivities: the state carries one tangent per coordinate.
    #[default]
    Forward,
    /// One backward solve of the adjoint system per subject, over the checkpoints of a forward
    /// solve (`mantra_engine::conditional_nll_adjoint_gradient`), whatever the number of
    /// coordinates. A gradient only, so read by a fit of a plan with no random effect under a
    /// gradient-only optimizer (`bfgs`, `lbfgs`, or a population search polished by one) and by the
    /// variational stage, and refused by name by every other fit. The first-order method is `bdf`,
    /// or `tsit45_jet` or `vern7_jet`, whose accepted steps are transposed instead
    /// (`mantra_engine::contracted_adjoint::ExplicitAdjoint`). It is exact, but
    /// not the forward pass's bits: it agrees with it to the solver's tolerance, and a fit run
    /// under it says so in its result's `execution` entry.
    CheckpointedAdjoint,
    /// The `LaplaceContinuous` gradient of a plan with random effects (issue #455): one forward
    /// solve on the random effects' second-order jets and one backward sweep of its accepted steps
    /// that carries the log-determinant's third derivatives only as contracted with the held inverse
    /// Hessian. Read only by `bfgs`, `lbfgs`, `rbfgs` and `rtr` (or a search polished by one), on a `generic_ode`
    /// under `tsit45_jet` or `vern7_jet`, and refused by name outside its envelope
    /// (`mantra_engine::contracted_adjoint::refusal`). It is the forward gradient on the same
    /// stepper to rounding, not its bits.
    ContractedAdjoint,
}

impl OdeGradientRealization {
    pub const NAMES: &'static [&'static str] =
        &["forward", "checkpointed_adjoint", "contracted_adjoint"];

    pub fn is_forward(&self) -> bool {
        *self == Self::Forward
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "forward" => Some(Self::Forward),
            "checkpointed_adjoint" => Some(Self::CheckpointedAdjoint),
            "contracted_adjoint" => Some(Self::ContractedAdjoint),
            _ => None,
        }
    }
}

/// Who chose the ODE solver a fit integrates a `generic_ode` with, and what was chosen (issue
/// #476). The solver itself is the runtime policy's solver policy; this says whether that policy is
/// a declaration or a fit's own choice.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OdeSolverChoice {
    /// The runtime policy's solver, as it is declared.
    #[default]
    Declared,
    /// Left to the fit, which chooses one solver before its first evaluation and keeps it
    /// throughout, or starts again on the declared one (`mantra_fit::ode_solver`). A request only: a
    /// result names the solver that ran, never this. Whatever chooses none runs the declared
    /// solver, and work that reads a fit takes the solver the fit names.
    PerFit,
    /// What a fit chose: `tsit45_jet` at every derivative order.
    Tsit45Jet,
    /// What a fit chose: `vern7_jet` at every derivative order.
    Vern7Jet,
}

impl OdeSolverChoice {
    /// What a request may ask for; the solvers themselves are named by the solver policy's flags.
    pub const NAMES: &'static [&'static str] = &["declared", "per_fit"];

    /// Whether the declared solver runs: every value but a chosen pair, a `per_fit` that nothing
    /// resolved included.
    pub fn is_declared(&self) -> bool {
        self.taken() == Self::Declared
    }

    /// The choice that runs under this value as it stands.
    pub fn taken(self) -> Self {
        match self {
            Self::Declared | Self::PerFit => Self::Declared,
            Self::Tsit45Jet => Self::Tsit45Jet,
            Self::Vern7Jet => Self::Vern7Jet,
        }
    }

    fn is_unstated(&self) -> bool {
        *self == Self::Declared
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Declared => "declared",
            Self::PerFit => "per_fit",
            Self::Tsit45Jet => "tsit45_jet",
            Self::Vern7Jet => "vern7_jet",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "declared" => Some(Self::Declared),
            "per_fit" => Some(Self::PerFit),
            _ => None,
        }
    }
}

/// How a result may be computed, as opposed to what is computed (issue #17). The number of
/// threads is not here on purpose: it never changes a result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExecutionPolicy {
    #[serde(default)]
    pub numerical_mode: NumericalMode,
    /// How a joint conditional derivative of third or fourth order is taken (issue #434).
    #[serde(default, skip_serializing_if = "JointPassRealization::is_unstated")]
    pub joint_pass: JointPassRealization,
    /// How a fixed-effects fit's gradient is taken through an integrated `generic_ode` (issue
    /// #329, slice 5).
    #[serde(default, skip_serializing_if = "OdeGradientRealization::is_forward")]
    pub ode_gradient: OdeGradientRealization,
    /// Whether the ODE solver is the declared one or left to the fit (issue #476).
    #[serde(default, skip_serializing_if = "OdeSolverChoice::is_unstated")]
    pub ode_solver: OdeSolverChoice,
}

impl ExecutionPolicy {
    /// Whether what runs under this policy is what the default runs, so that a result has nothing
    /// to name: a joint pass left to `auto` that nothing resolved is the direct pass, and an ODE
    /// solver left to the fit that nothing resolved the declared one.
    pub fn is_default(&self) -> bool {
        Self {
            joint_pass: self.joint_pass.taken(),
            ode_solver: self.ode_solver.taken(),
            ..*self
        } == Self::default()
    }

    /// The order in which this policy combines the contributions of a population's units.
    pub fn reduction(&self) -> ReductionOrder {
        match self.numerical_mode {
            NumericalMode::Strict => ReductionOrder::OrderedLeftFold,
            NumericalMode::Relaxed => ReductionOrder::PairwiseTree,
        }
    }

    /// What a report records about how its numbers were computed under this policy.
    pub fn provenance(&self) -> ExecutionProvenance {
        ExecutionProvenance {
            numerical_mode: self.numerical_mode,
            reduction: self.reduction(),
            joint_pass: self.joint_pass.taken(),
            ode_gradient: self.ode_gradient,
            ode_solver: self.ode_solver.taken(),
        }
    }
}

/// How a report's numbers were computed: enough to say what they may be compared with bit for
/// bit. Two reports with the same `ExecutionProvenance`, model, data and request agree exactly,
/// whatever thread counts produced them. Reports with different ones agree to a tolerance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExecutionProvenance {
    pub numerical_mode: NumericalMode,
    pub reduction: ReductionOrder,
    #[serde(default, skip_serializing_if = "JointPassRealization::is_direct")]
    pub joint_pass: JointPassRealization,
    #[serde(default, skip_serializing_if = "OdeGradientRealization::is_forward")]
    pub ode_gradient: OdeGradientRealization,
    /// The explicit pair a fit chose for itself at every derivative order (issue #476); absent
    /// where the declared solver ran.
    #[serde(default, skip_serializing_if = "OdeSolverChoice::is_declared")]
    pub ode_solver: OdeSolverChoice,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub engine: String,
    pub engine_version: String,
    pub model_hash: String,
    pub objective: Option<String>,
    pub information_kind: Option<String>,
    pub coordinate_chart: String,
    pub execution: ExecutionProvenance,
}

/// Distinguishes the family of ODE-solver-level failure behind a [`MantraError::OdeSolverFailure`]
/// (issue #137 phase 3), sourced from the underlying diffsol error's own type rather than by
/// substring-matching a stringified message. `SingularStageMatrix` and `MinimumStepSizeReached`
/// are the two the issue calls out explicitly (diffsol's `LinearSolverError::LuSolveFailed`/
/// `LuNotInitialized`/`KluFailedToAnalyze`/`KluFailedToFactorize` and
/// `OdeSolverError::StepSizeTooSmall` respectively); `StepBudgetExceeded` is MANTRA's own
/// deterministic step-count safety valve (`GENERIC_ODE_STEP_BUDGET`, not a diffsol error at all);
/// `NonlinearSolverDiverged` covers diffsol's own Newton/error-test failure-count exhaustion;
/// `Other` is any further diffsol failure that doesn't fit the above but is still known to
/// originate from the ODE solver layer specifically, distinct from every other kind of numerical
/// failure `MantraError::Numerical` still covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OdeSolverFailureKind {
    SingularStageMatrix,
    MinimumStepSizeReached,
    StepBudgetExceeded,
    NonlinearSolverDiverged,
    /// The stepper accepted a step whose state is not finite (issue #14). diffsol's Runge-Kutta
    /// error norm is a `max` that drops a NaN, so an explicit step whose stage left the
    /// right-hand side's domain (evaluated as NaN) passes its error test with a NaN state; an
    /// implicit corrector rejects the same step.
    NonFiniteState,
    Other,
}

#[derive(Debug, Clone, Error)]
pub enum MantraError {
    #[error("validation error: {0}")]
    Validation(String),
    #[error("unsupported feature: {0}")]
    Unsupported(String),
    #[error("numerical failure: {0}")]
    Numerical(String),
    #[error("ode solver failure ({kind:?}): {message}")]
    OdeSolverFailure {
        kind: OdeSolverFailureKind,
        message: String,
    },
    #[error("serialization failure: {0}")]
    Serialization(String),
    #[error("I/O failure: {0}")]
    Io(String),
}

pub type Result<T> = std::result::Result<T, MantraError>;

/// Which side of the observed value a censored record bounds (issue #82).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CensoringDirection {
    /// `y < lloq` (below the limit of quantification).
    #[default]
    Left,
    /// `y > uloq` (the event has not happened by `uloq`).
    Right,
    /// `lloq < y < uloq`.
    Interval,
}

impl CensoringDirection {
    pub fn is_left(&self) -> bool {
        matches!(self, Self::Left)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
            Self::Interval => "interval",
        }
    }

    /// Enforces the invariant that exactly the limits this direction names are present, finite,
    /// positive, and (for `interval`) ordered.
    pub fn validate_limits(self, lloq: Option<f64>, uloq: Option<f64>) -> Result<()> {
        let (need_lloq, need_uloq) = match self {
            Self::Left => (true, false),
            Self::Right => (false, true),
            Self::Interval => (true, true),
        };
        for (name, needed, value) in [("lloq", need_lloq, lloq), ("uloq", need_uloq, uloq)] {
            match (needed, value) {
                (true, None) => {
                    return Err(MantraError::Validation(format!(
                        "{} censoring requires {name}",
                        self.as_str()
                    )))
                }
                (false, Some(_)) => {
                    return Err(MantraError::Validation(format!(
                        "{} censoring must not carry {name}",
                        self.as_str()
                    )))
                }
                (true, Some(value)) if !value.is_finite() || value <= 0.0 => {
                    return Err(MantraError::Validation(format!(
                        "{} must be positive and finite",
                        name.to_uppercase()
                    )))
                }
                _ => {}
            }
        }
        if let (Some(lower), Some(upper)) = (lloq, uloq) {
            if lower >= upper {
                return Err(MantraError::Validation(
                    "interval censoring requires lloq < uloq".into(),
                ));
            }
        }
        Ok(())
    }
}

/// The lower and upper censoring limits a censored record carries. Which of them are present
/// fixes the direction (see [`CensoringLimits::direction`]), so no consumer re-derives it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CensoringLimits {
    pub lloq: Option<f64>,
    pub uloq: Option<f64>,
}

/// The previous observed value of a record's subject and endpoint, and the time elapsed since it
/// (issue #82, stage 6). Present only when the immediately preceding record of that subject and
/// endpoint is an observation; a first record, or one preceded by a missing, excluded or censored
/// record, has no lag and takes the likelihood's explicit initial branch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservedLag {
    pub value: f64,
    pub dt: f64,
}

impl CensoringLimits {
    pub const NONE: Self = Self {
        lloq: None,
        uloq: None,
    };

    pub fn new(lloq: Option<f64>, uloq: Option<f64>) -> Self {
        Self { lloq, uloq }
    }

    /// `None` when the record carries no limit (an uncensored record).
    pub fn direction(&self) -> Option<CensoringDirection> {
        match (self.lloq, self.uloq) {
            (None, None) => None,
            (Some(_), None) => Some(CensoringDirection::Left),
            (None, Some(_)) => Some(CensoringDirection::Right),
            (Some(_), Some(_)) => Some(CensoringDirection::Interval),
        }
    }
}

/// Serde `skip_serializing_if` predicates for a field that is written only where it says
/// something: a damping that was applied, a count that is not zero. Paired with
/// `#[serde(default)]`, a result that has nothing to report keeps the bytes it had before the
/// field existed.
pub mod omit {
    pub fn zero(value: &f64) -> bool {
        *value == 0.0
    }

    pub fn none(count: &usize) -> bool {
        *count == 0
    }
}

#[cfg(test)]
mod ode_solver_choice_tests {
    use super::{ExecutionPolicy, OdeSolverChoice};

    /// Issue #476: a policy keeps the `per_fit` it was asked for and no report repeats it, a chosen
    /// pair is named, and only the two requests parse, so that a pair is never asked for here.
    #[test]
    fn a_request_is_kept_and_only_a_choice_is_reported() {
        let policy = |ode_solver| ExecutionPolicy {
            ode_solver,
            ..ExecutionPolicy::default()
        };
        let asked = policy(OdeSolverChoice::PerFit);
        assert!(asked.is_default());
        assert_eq!(
            serde_json::to_value(asked).unwrap()["ode_solver"],
            "per_fit"
        );
        assert_eq!(asked.provenance(), ExecutionPolicy::default().provenance());
        let chosen = policy(OdeSolverChoice::Vern7Jet);
        assert!(!chosen.is_default());
        assert_eq!(chosen.provenance().ode_solver, OdeSolverChoice::Vern7Jet);
        for name in OdeSolverChoice::NAMES {
            assert_eq!(OdeSolverChoice::parse(name).unwrap().name(), *name);
        }
        assert_eq!(OdeSolverChoice::parse("vern7_jet"), None);
    }
}

#[cfg(test)]
mod joint_pass_tests {
    use super::{ExecutionPolicy, JointPassRealization, NumericalMode};

    /// Every name the CLI offers parses to its realization and only `direct` is the default an
    /// execution entry leaves out; a name not offered is refused, never read as the default.
    #[test]
    fn every_offered_joint_pass_name_parses_and_no_other_does() {
        let parsed: Vec<_> = JointPassRealization::NAMES
            .iter()
            .map(|name| JointPassRealization::parse(name))
            .collect();
        assert_eq!(
            parsed,
            [
                Some(JointPassRealization::Auto),
                Some(JointPassRealization::Direct),
                Some(JointPassRealization::Factored)
            ]
        );
        assert!(JointPassRealization::default().is_direct());
        assert!(!JointPassRealization::Factored.is_direct());
        assert_eq!(JointPassRealization::parse("reverse"), None);
        assert_eq!(JointPassRealization::parse("Direct"), None);
    }

    /// Issue #476: a policy keeps the `auto` it was asked for, and a report never repeats it: what
    /// nothing resolved ran the direct pass, so it is the default and its provenance says so.
    #[test]
    fn an_unresolved_auto_is_kept_by_the_policy_and_never_reported() {
        let policy = |joint_pass| ExecutionPolicy {
            joint_pass,
            ..ExecutionPolicy::default()
        };
        let auto = policy(JointPassRealization::Auto);
        assert!(auto.is_default() && auto.joint_pass.is_direct());
        assert_eq!(serde_json::to_value(auto).unwrap()["joint_pass"], "auto");
        assert_eq!(auto.provenance(), ExecutionPolicy::default().provenance());
        assert!(!policy(JointPassRealization::Factored).is_default());
        assert!(!ExecutionPolicy {
            numerical_mode: NumericalMode::Relaxed,
            ..auto
        }
        .is_default());
    }
}
