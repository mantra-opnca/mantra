//! A mechanistic ODE with one uncertain correction shared by the whole population (issue #337,
//! research, `docs/gp-flow-geometry.md`): the field's coefficients `w ~ N(0, I)`, every subject's
//! effects `xi_i ~ N(0, I)`, and a structured Gaussian posterior `q(w) prod_i q_i(xi_i | w)`.
//!
//! The dynamics are deterministic given the field and the effects ([`DYNAMICS`]): one draw is one
//! function, fixed through every solve, and there is no process noise. The bound is of the
//! finite-feature model's evidence at the conventional parameters given; it is never a marginal
//! likelihood, never ranked against one, and its intervals are conditional on those parameters
//! and on the kernel's fixed numbers. This is library code for a research study: no command runs
//! it, and no reader of a fit takes its result.

mod feature;
mod fit;
mod geometry;
mod objective;

pub use feature::{CoefficientMap, FeatureMap, FieldKernel, FieldPrior, FiniteFeatureGp};
pub use fit::{fit_global_field, FieldEvidence, FieldFit, FieldStep, FieldStop, FreshBound};
pub use geometry::{correction_information, CorrectionInformation, CorrectionSpectrum};
pub use objective::{FieldBound, FieldDraw, FieldObjective, FieldPosterior, SubjectFieldPosterior};

use mantra_types::SemanticId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The bound where the shared field is a finite-feature Gaussian process.
pub const FINITE_FEATURE_GP_ODE_ELBO: &str = "FiniteFeatureGpOdeELBO";
/// The same bound where the coefficients are independent Gaussian ones of another function: a
/// network's weights or a spline's, never a Gaussian process.
pub const GAUSSIAN_COEFFICIENT_ODE_ELBO: &str = "GaussianCoefficientOdeELBO";
/// The estimator's name.
pub const STRUCTURED_GAUSSIAN_VI: &str = "structured_gaussian_vi";
/// Its ablation, `C_i = 0`: the field and the effects independent under `q`.
pub const MEAN_FIELD_GAUSSIAN_VI: &str = "mean_field_gaussian_vi";
/// What is random and what is not.
pub const DYNAMICS: &str = "deterministic_given_global_field_and_subject_effects";
/// The nested importance estimate of the model's evidence at a fit's last point.
pub const FIELD_IMPORTANCE_EVIDENCE: &str = "GlobalFieldImportanceEvidence";

/// How the posterior's parameters are stepped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FieldUpdate {
    /// Natural-gradient steps of every Gaussian block in its natural parameters.
    Natural,
    /// A limited-memory quasi-Newton state over the same numbers, by their ordinary gradient.
    Ordinary,
}

/// What a fit of a shared field is asked for. The model stays in its package, the prior and the
/// posterior family are here, and the solver and the threads are the runtime policy's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GlobalFieldRequest {
    /// The plan's coefficients, in the prior's order.
    pub coefficients: Vec<SemanticId>,
    pub prior: FieldPrior,
    /// The whitened mean `q(w)` is started from; the prior's, zero, where none is given. A
    /// network's bound is stationary at zero by its sign symmetry, so it needs one.
    #[serde(default)]
    pub field_start: Option<Vec<f64>>,
    /// `false` holds `C_i` at zero: the mean-field ablation.
    pub structured: bool,
    pub update: FieldUpdate,
    /// Whether the conventional parameters move (empirical Bayes) or stay at the package's.
    pub estimate_population: bool,
    /// Draws of the field behind every step; at least twice the coefficients and effects.
    pub draws: usize,
    pub seed: u64,
    /// Steps of the posterior at one point of the conventional parameters.
    pub posterior_iterations: usize,
    /// The Fisher norm of the posterior's natural gradient a search stops at.
    pub posterior_tolerance: f64,
    pub population_iterations: usize,
    /// The norm of the conventional parameters' gradient a fit stops at.
    pub population_tolerance: f64,
    /// Fresh draws behind the reported bound.
    pub evaluation_draws: usize,
    /// Field draws of the importance estimate of the evidence, and effect draws within each;
    /// zero for none.
    pub evidence_draws: usize,
    pub evidence_effect_draws: usize,
}
