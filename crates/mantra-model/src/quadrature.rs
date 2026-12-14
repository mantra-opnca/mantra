//! Marginal-approximation request and adaptive tensor-product quadrature primitives (issue #252).
//!
//! The population objective's subject marginal `int exp(-Q_i(eta; theta)) d eta` is approximated by
//! either the existing one-node Laplace term (`LaplaceContinuous`, the default) or an adaptive
//! Gauss-Hermite tensor grid (`AdaptiveGaussHermiteContinuous`). The node count is an *analysis
//! choice*: it changes the approximated objective, so it lives on the analysis request (`FitConfig`
//! and the fit result), never in the `ModelPackage` and never in `RuntimePolicy`. Only the resource
//! guard `RuntimePolicy::max_quadrature_points_per_subject` is runtime policy, because it can only
//! accept or refuse a requested analysis; it never reduces `n`.
//!
//! **Subject term.** With the conditional mode `eta_hat`, the exact undamped conditional Hessian
//! `H`, `L L^T = H^-1`, physicists' nodes `x_k` and probability weights `p_k = w_k / sqrt(pi)`:
//!
//! ```text
//! z_k   = sqrt(2) x_k                       (probabilists' abscissa, per dimension)
//! eta_k = eta_hat + L z_k
//! g_k   = ln p_k + |z_k|^2 / 2 - Q(eta_k)   (tensor weights multiply, so ln p_k adds)
//! NLL_i = 1/2 ln|H| - q/2 ln(2 pi) - logsumexp_k g_k
//! ```
//!
//! `|z|^2 / 2 = |x|^2` here: the correction `exp(|x|^2)` undoes the Gauss-Hermite weight
//! `exp(-|x|^2)`. At `n = 1`, `x = 0` and `p = 1`, so `NLL_i = Q(eta_hat) + 1/2 ln|H| - q/2 ln(2 pi)`,
//! the `LaplaceContinuous` subject term, term for term.

use crate::gauss_hermite::nodes_and_weights;
use mantra_types::math;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, OnceLock};

/// Objective name of the default one-node approximation.
pub const LAPLACE_CONTINUOUS_NAME: &str = "LaplaceContinuous";
/// Objective name of the adaptive Gauss-Hermite approximation. It is never reported as "Laplace".
pub const ADAPTIVE_GAUSS_HERMITE_NAME: &str = "AdaptiveGaussHermiteContinuous";
/// Objective name of a plan with no random effect (issue #389): the likelihood of the records
/// itself, with no integral. Every marginal approximation resolves to it on such a plan, as an
/// adaptive grid of one node resolves to `LaplaceContinuous`; it is never called either.
pub const FIXED_EFFECTS_LIKELIHOOD_NAME: &str = "FixedEffectsLikelihood";

/// The name of the objective a plan with `random_effect_dimension` effects is evaluated under,
/// where its approximation is named `approximation_name`.
pub fn population_objective_name(
    random_effect_dimension: usize,
    approximation_name: &str,
) -> String {
    match random_effect_dimension {
        0 => FIXED_EFFECTS_LIKELIHOOD_NAME.to_string(),
        _ => approximation_name.to_string(),
    }
}

/// Objective name of the one-node Laplace term whose curvature is the expected information
/// (issue #222). It is never reported as `LaplaceContinuous`, nor as any other tool's FOCE-I.
pub const LAPLACE_EXPECTED_CURVATURE_NAME: &str = "LaplaceExpectedCurvatureContinuous";

/// Documented default for [`MarginalApproximation`]'s resource guard: the largest tensor grid a
/// single subject may request before the analysis is refused.
pub const DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT: usize = 100_000;

/// Largest per-dimension node count the implementation accepts. `nodes_and_weights` is a dense
/// Golub-Welsch eigenproblem, tested here through this order; a request above it is an explicit
/// error rather than an unvalidated rule.
pub const MAX_NODES_PER_DIMENSION: usize = 101;

/// Which factor `A` with `A A^T = H^-1` scales the adaptive grid, `eta_k = eta_hat + sqrt(2) A x_k`.
///
/// A tensor Gauss-Hermite grid is not rotation-invariant, so two factors of the same `H^-1` give
/// different finite-`n` objectives (they agree at `n = 1` and in the limit). Both depend on the
/// order of the random effects. The choice is part of the analysis request and of every number's
/// declaration: compare values, likelihood-ratio statistics and differences of objective values only
/// at the same `(n, grid factor, eta order)`.
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum GridFactor {
    /// `A` is the lower Cholesky factor of `H^-1` (MANTRA's default; lower triangular).
    #[default]
    LowerCholeskyOfInverse,
    /// `A = L_H^-T` with `H = L_H L_H^T` the lower Cholesky factor of `H` (upper triangular): the
    /// convention of FeRx's `ferx-core`.
    InverseTransposeCholesky,
}

impl GridFactor {
    pub fn is_default(&self) -> bool {
        matches!(self, Self::LowerCholeskyOfInverse)
    }

    /// The wire and CLI name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::LowerCholeskyOfInverse => "lower_cholesky_of_inverse",
            Self::InverseTransposeCholesky => "inverse_transpose_cholesky",
        }
    }

    /// What `A` is, for a declaration.
    pub fn description(&self) -> &'static str {
        match self {
            Self::LowerCholeskyOfInverse => "A A^T = H^-1, A the lower Cholesky factor of H^-1",
            Self::InverseTransposeCholesky => {
                "A A^T = H^-1, A = L_H^-T with L_H the lower Cholesky factor of H"
            }
        }
    }
}

/// Which matrix the adaptive grid is scaled by: the conditional Hessian `H` itself (the default),
/// or `H` with the prior-whitened eigenvalues below one raised to one (`docs/agq.md`, "The grid
/// anchor").
///
/// In the basis `eta = L z` where the random-effect prior `Omega = L L^T` is the identity, the
/// conditional Hessian is `W = I + L^T A L`, `A` the observation term's curvature, so `W`'s
/// eigenvalues are all at least one wherever the observation term is convex at the mode. An
/// eigenvalue below one says the Gaussian the grid is scaled by is wider than the prior along that
/// direction, because the observation term curves down there: a posterior with a second reading
/// of the records (a hidden chain's state sequence, two modes about to merge). Near such a fold
/// the eigenvalue tends to zero, `1/2 ln|H|` to minus infinity, the Laplace term and a
/// Hessian-scaled grid overstate the subject's likelihood without bound, and a fit can follow
/// them. `PriorFloored` scales the grid by `W_f = V max(Lambda, 1) V^T` (`W = V Lambda V^T`):
/// never wider than the prior along any direction, and exactly the conditional-Hessian grid,
/// bit for bit, wherever no eigenvalue is below one. The floor is a property of the generalized
/// eigenproblem `H v = lambda Omega^-1 v`, so it depends on neither the whitening factor nor the
/// order of the random effects. It is part of the analysis request and of every number's
/// declaration; a one-node grid under it is not the Laplace term and is never resolved to one
/// (issue #403, `docs/agq.md` "The grid anchor").
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum GridAnchor {
    /// The exact, undamped conditional Hessian at the mode (MANTRA's default; Liu and Pierce).
    #[default]
    ConditionalHessian,
    /// The conditional Hessian with every prior-whitened eigenvalue below one raised to one.
    PriorFloored,
}

impl GridAnchor {
    pub fn is_default(&self) -> bool {
        matches!(self, Self::ConditionalHessian)
    }

    /// The wire and CLI name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::ConditionalHessian => "conditional_hessian",
            Self::PriorFloored => "prior_floored",
        }
    }

    /// What the grid is scaled by, for a declaration.
    pub fn description(&self) -> &'static str {
        match self {
            Self::ConditionalHessian => {
                "exact undamped observed conditional Hessian H = d2Q/d eta2 at eta_hat"
            }
            Self::PriorFloored => {
                "the exact undamped observed conditional Hessian H = d2Q/d eta2 at eta_hat with \
                 every eigenvalue of the prior-whitened W = L^T H L (Omega = L L^T) below one \
                 raised to one: H_f = L^-T V max(Lambda, 1) V^T L^-1; H itself where none is"
            }
        }
    }
}

/// The resolved request of a multi-node grid: the node count, the factor that scales it and the
/// matrix that factor is taken of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AgqSpec {
    pub nodes_per_dimension: usize,
    pub grid_factor: GridFactor,
    pub anchor: GridAnchor,
}

impl AgqSpec {
    /// The request with the default anchor, the conditional Hessian.
    pub fn new(nodes_per_dimension: usize, grid_factor: GridFactor) -> Self {
        Self {
            nodes_per_dimension,
            grid_factor,
            anchor: GridAnchor::default(),
        }
    }

    /// This request with the grid scaled by `anchor`.
    pub fn anchored(self, anchor: GridAnchor) -> Self {
        Self { anchor, ..self }
    }
}

/// Displays the node count alone (the messages that interpolate it say "N nodes per dimension");
/// use [`AgqSpec::label`] where the factor must be named.
impl std::fmt::Display for AgqSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.nodes_per_dimension)
    }
}

impl AgqSpec {
    /// `"5 nodes per dimension"`, with the grid factor and the anchor named when they are not the
    /// defaults.
    pub fn label(&self) -> String {
        let mut label = format!("{} nodes per dimension", self.nodes_per_dimension);
        if !self.grid_factor.is_default() {
            label.push_str(&format!(", grid factor {}", self.grid_factor.name()));
        }
        if !self.anchor.is_default() {
            label.push_str(&format!(", anchor {}", self.anchor.name()));
        }
        label
    }
}

/// A bare node count is the default factor. Entry points take `impl Into<AgqSpec>` so callers that
/// hold only a node count (tests, examples) stay terse; a caller that holds a
/// [`MarginalApproximation`] must pass [`MarginalApproximation::kind`], and there is no
/// accessor that returns the node count alone for that purpose.
impl From<usize> for AgqSpec {
    fn from(nodes_per_dimension: usize) -> Self {
        Self::new(nodes_per_dimension, GridFactor::default())
    }
}

/// `L^-1` for the lower triangular `L` (lower triangular itself), by forward substitution on its
/// columns.
#[allow(clippy::needless_range_loop)]
pub fn inverse_of_lower(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let q = lower.len();
    let mut inverse = vec![vec![0.0; q]; q];
    for col in 0..q {
        for row in col..q {
            let rhs = if row == col { 1.0 } else { 0.0 };
            let s: f64 = (col..row).map(|k| lower[row][k] * inverse[k][col]).sum();
            inverse[row][col] = (rhs - s) / lower[row][row];
        }
    }
    inverse
}

/// `L_H^-T` for the lower triangular `L_H` (so `L_H^-T` is upper triangular): the transpose of
/// [`inverse_of_lower`].
pub fn inverse_transpose_of_lower(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let q = lower.len();
    let inverse = inverse_of_lower(lower);
    (0..q)
        .map(|i| (0..q).map(|j| inverse[j][i]).collect())
        .collect()
}

/// The upper triangular `A` with `A A^T = sigma`, by a Cholesky factorization in reversed index
/// order. For `sigma = H^-1` it is [`inverse_transpose_of_lower`] of `H`'s Cholesky factor,
/// `L_H^-T`, without factoring `H`: a caller that holds `H^-1` in a well-scaled form (issue #280:
/// `L W^-1 L^T` from the basis where the eta prior is the identity) gets the factor from it.
pub fn upper_triangular_factor(sigma: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let q = sigma.len();
    let reversed: Vec<Vec<f64>> = (0..q)
        .map(|i| (0..q).map(|j| sigma[q - 1 - i][q - 1 - j]).collect())
        .collect();
    let lower = crate::cholesky(&reversed)?;
    Ok((0..q)
        .map(|i| (0..q).map(|j| lower[q - 1 - i][q - 1 - j]).collect())
        .collect())
}

/// How the subject-level marginal integral of the population objective is approximated.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MarginalApproximation {
    /// The one-node Laplace term `Q(eta_hat) + 1/2 ln|H| - q/2 ln 2 pi` (default).
    #[default]
    LaplaceContinuous,
    /// The adaptive tensor-product Gauss-Hermite rule centred at the conditional mode and scaled
    /// by the exact observed conditional Hessian, with `nodes_per_dimension` nodes per random
    /// effect (`n^q` nodes per subject).
    AdaptiveGaussHermiteContinuous {
        nodes_per_dimension: NonZeroUsize,
        /// Absent (the default) is the lower Cholesky factor of `H^-1`; see [`GridFactor`].
        #[serde(default, skip_serializing_if = "GridFactor::is_default")]
        grid_factor: GridFactor,
        /// Absent (the default) is the conditional Hessian itself; see [`GridAnchor`].
        #[serde(default, skip_serializing_if = "GridAnchor::is_default")]
        anchor: GridAnchor,
    },
    /// The one-node Laplace term at the exact conditional mode with the conditional Hessian
    /// replaced by the expected information of the observations there plus the prior's,
    /// `Q(eta_hat) + 1/2 ln|Omega^-1 + sum_j w_j g_j g_j^T| - q/2 ln 2 pi`, `g_j` the record's
    /// prediction gradient in eta and `w_j` its Fisher weight (issue #222, `docs/lower-laplace.md`).
    LaplaceExpectedCurvatureContinuous,
}

impl MarginalApproximation {
    pub fn is_default(&self) -> bool {
        matches!(self, Self::LaplaceContinuous)
    }

    /// Builds the request for `nodes` nodes per dimension with the default grid factor. `1`
    /// resolves to `LaplaceContinuous`, so there is exactly one one-node implementation.
    pub fn from_nodes(nodes: usize) -> Result<Self> {
        Self::from_spec(AgqSpec::new(nodes, GridFactor::default()))
    }

    /// Builds the request for `spec`. A one-node grid under the conditional-Hessian anchor is
    /// `LaplaceContinuous` whatever the factor (every node is the mode), so the factor is dropped
    /// there; under another anchor its log-determinant is not the Laplace term's, so it stays a grid.
    pub fn from_spec(spec: AgqSpec) -> Result<Self> {
        let nodes = NonZeroUsize::new(spec.nodes_per_dimension).ok_or_else(|| {
            MantraError::Validation(
                "nodes_per_dimension must be at least 1 (AdaptiveGaussHermiteContinuous)".into(),
            )
        })?;
        if nodes.get() > MAX_NODES_PER_DIMENSION {
            return Err(MantraError::Validation(format!(
                "nodes_per_dimension {} exceeds the implementation-tested maximum {MAX_NODES_PER_DIMENSION}",
                nodes.get()
            )));
        }
        Ok(Self::AdaptiveGaussHermiteContinuous {
            nodes_per_dimension: nodes,
            grid_factor: spec.grid_factor,
            anchor: spec.anchor,
        }
        .resolve())
    }

    /// Collapses `AdaptiveGaussHermiteContinuous { 1 }` under the conditional-Hessian anchor to
    /// `LaplaceContinuous`.
    pub fn resolve(self) -> Self {
        match self {
            Self::AdaptiveGaussHermiteContinuous {
                nodes_per_dimension,
                anchor: GridAnchor::ConditionalHessian,
                ..
            } if nodes_per_dimension.get() == 1 => Self::LaplaceContinuous,
            other => other,
        }
    }

    pub fn nodes_per_dimension(&self) -> usize {
        match self {
            Self::LaplaceContinuous | Self::LaplaceExpectedCurvatureContinuous => 1,
            Self::AdaptiveGaussHermiteContinuous {
                nodes_per_dimension,
                ..
            } => nodes_per_dimension.get(),
        }
    }

    /// The grid factor (the default for `LaplaceContinuous`, where it has no effect).
    pub fn grid_factor(&self) -> GridFactor {
        match self {
            Self::LaplaceContinuous | Self::LaplaceExpectedCurvatureContinuous => {
                GridFactor::default()
            }
            Self::AdaptiveGaussHermiteContinuous { grid_factor, .. } => *grid_factor,
        }
    }

    /// The grid anchor (the default for the one-node objectives, where it has no grid to scale).
    pub fn grid_anchor(&self) -> GridAnchor {
        match self {
            Self::LaplaceContinuous | Self::LaplaceExpectedCurvatureContinuous => {
                GridAnchor::default()
            }
            Self::AdaptiveGaussHermiteContinuous { anchor, .. } => *anchor,
        }
    }

    /// The objective name every report carries for this approximation.
    pub fn objective_name(&self) -> &'static str {
        match self {
            Self::LaplaceContinuous => LAPLACE_CONTINUOUS_NAME,
            Self::AdaptiveGaussHermiteContinuous { .. } => ADAPTIVE_GAUSS_HERMITE_NAME,
            Self::LaplaceExpectedCurvatureContinuous => LAPLACE_EXPECTED_CURVATURE_NAME,
        }
    }

    /// [`ApproximationKind::declared_objective_name`] of the resolved approximation.
    pub fn declared_objective_name(&self) -> String {
        self.kind().declared_objective_name()
    }

    /// The resolved approximation as one exhaustive kind (issue #222). Every caller that routes a
    /// value, gradient, curvature or report by the approximation matches on this, so a new
    /// approximation is a compile error at each such site and never silently takes the Laplace
    /// branch. It is the only way a caller holding a request obtains the node count for a
    /// closure, so the factor cannot be dropped on the way.
    pub fn kind(&self) -> ApproximationKind {
        match self.resolve() {
            Self::LaplaceContinuous => ApproximationKind::Laplace,
            Self::LaplaceExpectedCurvatureContinuous => ApproximationKind::ExpectedCurvature,
            Self::AdaptiveGaussHermiteContinuous {
                nodes_per_dimension,
                grid_factor,
                anchor,
            } => ApproximationKind::AdaptiveGaussHermite(
                AgqSpec::new(nodes_per_dimension.get(), grid_factor).anchored(anchor),
            ),
        }
    }
}

/// The resolved marginal approximation, for routing (see [`MarginalApproximation::kind`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApproximationKind {
    /// The one-node Laplace term with the exact conditional Hessian.
    Laplace,
    /// A genuine multi-node adaptive Gauss-Hermite grid.
    AdaptiveGaussHermite(AgqSpec),
    /// The one-node Laplace term with the expected-information curvature (issue #222).
    ExpectedCurvature,
}

impl ApproximationKind {
    /// The objective's name with its declaration, as every report and gate states it (issue #339):
    /// `LaplaceContinuous`, `LaplaceExpectedCurvatureContinuous`, or
    /// `AdaptiveGaussHermiteContinuous (5 nodes per dimension)` with the grid factor named when it
    /// is not the default. The one place the declared name is spelled.
    pub fn declared_objective_name(self) -> String {
        match self {
            Self::Laplace => LAPLACE_CONTINUOUS_NAME.to_string(),
            Self::AdaptiveGaussHermite(spec) => {
                format!("{ADAPTIVE_GAUSS_HERMITE_NAME} ({})", spec.label())
            }
            Self::ExpectedCurvature => LAPLACE_EXPECTED_CURVATURE_NAME.to_string(),
        }
    }

    /// The grid of an adaptive Gauss-Hermite request, for a caller that *requires* one and refuses
    /// everything else. `None` means "not an adaptive grid", never "Laplace": a caller that routes
    /// by the approximation matches on the kind instead.
    pub fn adaptive_grid(self) -> Option<AgqSpec> {
        match self {
            Self::AdaptiveGaussHermite(spec) => Some(spec),
            Self::Laplace | Self::ExpectedCurvature => None,
        }
    }
}

/// Typed record of the approximation a population objective, gradient, Hessian or fit used. It is
/// attached to every evaluation and fit result for `n > 1`, so a number can never be reported
/// under the generic label "Laplace".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MarginalApproximationDeclaration {
    pub objective_name: String,
    pub nodes_per_dimension: usize,
    pub random_effect_dimension: usize,
    pub nodes_per_subject: usize,
    pub max_quadrature_points_per_subject: usize,
    pub centering_rule: String,
    pub scale: String,
    /// The grid factor `A` the nodes were scaled by (absent in a declaration written before the
    /// factor was selectable: the default).
    #[serde(default, skip_serializing_if = "GridFactor::is_default")]
    pub grid_factor: GridFactor,
    /// The matrix the grid factor was taken of (absent in a declaration written before the anchor
    /// was selectable: the conditional Hessian).
    #[serde(default, skip_serializing_if = "GridAnchor::is_default")]
    pub anchor: GridAnchor,
    pub chart: String,
    pub likelihood_normalization: String,
    /// Subjects whose quadrature failed, in canonical subject order. They stay in the denominator
    /// of every report.
    #[serde(default)]
    pub failed_subjects: Vec<String>,
}

impl MarginalApproximationDeclaration {
    /// The declaration of `LaplaceExpectedCurvatureContinuous` (issue #222) for `q` random effects.
    pub fn for_expected_curvature(random_effect_dimension: usize) -> Self {
        Self {
            objective_name: LAPLACE_EXPECTED_CURVATURE_NAME.to_string(),
            nodes_per_dimension: 1,
            random_effect_dimension,
            nodes_per_subject: 1,
            max_quadrature_points_per_subject: 1,
            centering_rule: "conditional mode eta_hat (the LaplaceContinuous search; its exact \
                             conditional Hessian must factor, it defines d eta_hat / d theta)"
                .to_string(),
            scale: "expected information H_E = Omega^-1 + sum_j w_j g_j g_j^T at eta_hat, g_j the \
                    record's prediction gradient in eta and w_j its Fisher weight (the residual \
                    variance's own information included); not the observed conditional Hessian"
                .to_string(),
            grid_factor: GridFactor::default(),
            anchor: GridAnchor::default(),
            chart: "eta (untransformed Gaussian random effects), one node at the mode".to_string(),
            likelihood_normalization: "Q is the fully normalized conditional negative log density \
                                       including the Gaussian random-effect prior; NLL = \
                                       Q(eta_hat) + 1/2 ln|H_E| - q/2 ln(2 pi)"
                .to_string(),
            failed_subjects: Vec::new(),
        }
    }

    /// The approximation this declaration states, read back from its objective name and grid.
    pub fn approximation(&self) -> Result<MarginalApproximation> {
        match self.objective_name.as_str() {
            LAPLACE_EXPECTED_CURVATURE_NAME => {
                Ok(MarginalApproximation::LaplaceExpectedCurvatureContinuous)
            }
            LAPLACE_CONTINUOUS_NAME => Ok(MarginalApproximation::LaplaceContinuous),
            ADAPTIVE_GAUSS_HERMITE_NAME => MarginalApproximation::from_spec(
                AgqSpec::new(self.nodes_per_dimension, self.grid_factor).anchored(self.anchor),
            ),
            other => Err(MantraError::Validation(format!(
                "a marginal-approximation declaration names an unknown objective {other:?}"
            ))),
        }
    }

    pub fn for_grid(grid: &QuadratureGrid, spec: AgqSpec, max_points: usize) -> Self {
        let (grid_factor, anchor) = (spec.grid_factor, spec.anchor);
        let half_log_det = match anchor {
            GridAnchor::ConditionalHessian => "1/2 ln|H|",
            GridAnchor::PriorFloored => "1/2 ln|H_f|",
        };
        Self {
            objective_name: ADAPTIVE_GAUSS_HERMITE_NAME.to_string(),
            nodes_per_dimension: grid.nodes_per_dimension(),
            random_effect_dimension: grid.dimension(),
            nodes_per_subject: grid.total_points(),
            max_quadrature_points_per_subject: max_points,
            centering_rule: "conditional mode eta_hat (shared with LaplaceContinuous)".to_string(),
            scale: match anchor {
                GridAnchor::ConditionalHessian => {
                    format!("{}; {}", anchor.description(), grid_factor.description())
                }
                GridAnchor::PriorFloored => format!(
                    "{}; {}",
                    anchor.description(),
                    grid_factor.description().replace('H', "H_f")
                ),
            },
            grid_factor,
            anchor,
            chart: "eta (untransformed Gaussian random effects), tensor product of physicists' \
                    Gauss-Hermite nodes, lexicographic with the last dimension fastest"
                .to_string(),
            likelihood_normalization:
                "Q is the fully normalized conditional negative log density including the \
                 Gaussian random-effect prior; NLL = {half_log_det} - q/2 ln(2 pi) - logsumexp_k \
                 (ln p_k + |x_k|^2 - Q(eta_k))"
                    .replace("{half_log_det}", half_log_det),
            failed_subjects: Vec::new(),
        }
    }
}

/// The prior-floored anchor `W_f = V max(Lambda, 1) V^T` of a prior-whitened conditional Hessian
/// `W = V Lambda V^T` ([`GridAnchor::PriorFloored`]), with the exact first and second differentials
/// of the map `W -> W_f`: the Daleckii-Krein formulas for the scalar function
/// `phi(lambda) = max(lambda, 1)` applied to the eigenvalues,
///
/// ```text
/// dW_f      = V (Phi1 o V^T dW V) V^T
/// d2W_f[ab] = V (Phi1 o V^T d2W_ab V + T) V^T,
///             T_ik = sum_j phi[l_i, l_j, l_k] (E_a,ij E_b,jk + E_b,ij E_a,jk),  E = V^T dW V
/// ```
///
/// (Bhatia, *Matrix Analysis*, V.3), `Phi1_ij = phi[l_i, l_j]` the first divided difference.
/// `phi` is linear on each side of one, so its divided differences have closed forms that never
/// divide by the gap between two eigenvalues on the same side: with `u` an eigenvalue at or above
/// one and `l` one below, `phi[u, u'] = 1`, `phi[l, l'] = 0`, `phi[u, l] = (u - 1)/(u - l)`, and
/// the second divided difference is zero unless the three straddle one, where it is
/// `(1 - l)/((u - l)(u' - l))` or `(u - 1)/((u - l)(u - l'))`. The map is continuous with a kink
/// where an eigenvalue crosses one; [`PriorFlooredAnchor::of`] returns `None` wherever no eigenvalue
/// is below one, so the caller keeps `W`, its factor and its differentials, bit for bit.
#[derive(Debug, Clone)]
pub struct PriorFlooredAnchor {
    values: Vec<f64>,
    /// `vectors[k]` is the eigenvector of `values[k]`.
    vectors: Vec<Vec<f64>>,
    anchor: Vec<Vec<f64>>,
}

// Dense index arithmetic over small symmetric matrices, as in `eigen.rs`.
#[allow(clippy::needless_range_loop)]
impl PriorFlooredAnchor {
    /// The floored anchor of `w`, or `None` when every eigenvalue is at least one.
    pub fn of(w: &[Vec<f64>]) -> Result<Option<Self>> {
        let system = crate::eigen::symmetric_eigen(w)?;
        if system.values.iter().all(|value| *value >= 1.0) {
            return Ok(None);
        }
        let q = w.len();
        let mut anchor = vec![vec![0.0; q]; q];
        for (value, vector) in system.values.iter().zip(&system.vectors) {
            let floored = value.max(1.0);
            for i in 0..q {
                for j in 0..q {
                    anchor[i][j] += floored * vector[i] * vector[j];
                }
            }
        }
        for i in 0..q {
            for j in 0..i {
                let mean = 0.5 * (anchor[i][j] + anchor[j][i]);
                anchor[i][j] = mean;
                anchor[j][i] = mean;
            }
        }
        Ok(Some(Self {
            values: system.values,
            vectors: system.vectors,
            anchor,
        }))
    }

    /// `W_f`.
    pub fn matrix(&self) -> &[Vec<f64>] {
        &self.anchor
    }

    /// The eigenvalues of `W`, descending.
    pub fn eigenvalues(&self) -> &[f64] {
        &self.values
    }

    /// `V^T M V` for a symmetric `M`.
    fn to_eigenbasis(&self, matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let q = self.values.len();
        let mut out = vec![vec![0.0; q]; q];
        for a in 0..q {
            for b in 0..q {
                let mut sum = 0.0;
                for i in 0..q {
                    let row: f64 = (0..q).map(|j| matrix[i][j] * self.vectors[b][j]).sum();
                    sum += self.vectors[a][i] * row;
                }
                out[a][b] = sum;
            }
        }
        out
    }

    /// `V M V^T`, symmetrized.
    fn back_from_eigenbasis(&self, matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let q = self.values.len();
        let mut out = vec![vec![0.0; q]; q];
        for i in 0..q {
            for j in 0..q {
                let mut sum = 0.0;
                for a in 0..q {
                    for b in 0..q {
                        sum += self.vectors[a][i] * matrix[a][b] * self.vectors[b][j];
                    }
                }
                out[i][j] = sum;
            }
        }
        for i in 0..q {
            for j in 0..i {
                let mean = 0.5 * (out[i][j] + out[j][i]);
                out[i][j] = mean;
                out[j][i] = mean;
            }
        }
        out
    }

    /// `dW_f` for the differential `dW` of `W`.
    pub fn first(&self, d_w: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let e = self.to_eigenbasis(d_w);
        let q = self.values.len();
        let inner: Vec<Vec<f64>> = (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| floor_divided_first(self.values[i], self.values[j]) * e[i][j])
                    .collect()
            })
            .collect();
        self.back_from_eigenbasis(&inner)
    }

    /// `d2W_f` in directions `a, b`, from `dW_a`, `dW_b` and `d2W_ab`.
    pub fn second(
        &self,
        d_w_a: &[Vec<f64>],
        d_w_b: &[Vec<f64>],
        d2_w_ab: &[Vec<f64>],
    ) -> Vec<Vec<f64>> {
        let (e_a, e_b, g) = (
            self.to_eigenbasis(d_w_a),
            self.to_eigenbasis(d_w_b),
            self.to_eigenbasis(d2_w_ab),
        );
        let q = self.values.len();
        let l = &self.values;
        let inner: Vec<Vec<f64>> = (0..q)
            .map(|i| {
                (0..q)
                    .map(|k| {
                        let cross: f64 = (0..q)
                            .map(|j| {
                                floor_divided_second(l[i], l[j], l[k])
                                    * (e_a[i][j] * e_b[j][k] + e_b[i][j] * e_a[j][k])
                            })
                            .sum();
                        floor_divided_first(l[i], l[k]) * g[i][k] + cross
                    })
                    .collect()
            })
            .collect();
        self.back_from_eigenbasis(&inner)
    }
}

/// `phi[a, b]` for `phi(x) = max(x, 1)`.
fn floor_divided_first(a: f64, b: f64) -> f64 {
    match (a >= 1.0, b >= 1.0) {
        (true, true) => 1.0,
        (false, false) => 0.0,
        (true, false) => (a - 1.0) / (a - b),
        (false, true) => (b - 1.0) / (b - a),
    }
}

/// `phi[a, b, c]` for `phi(x) = max(x, 1)`: symmetric in its arguments, zero unless they straddle
/// one.
fn floor_divided_second(a: f64, b: f64, c: f64) -> f64 {
    let (upper, lower): (Vec<f64>, Vec<f64>) = [a, b, c].iter().partition(|x| **x >= 1.0);
    match (upper.as_slice(), lower.as_slice()) {
        ([u, v], [l]) => (1.0 - l) / ((u - l) * (v - l)),
        ([u], [l, m]) => (u - 1.0) / ((u - l) * (u - m)),
        _ => 0.0,
    }
}

/// The one-dimensional rule in the abscissa the tensor grid uses.
#[derive(Debug, Clone, PartialEq)]
pub struct AgqRule {
    /// Probabilists' abscissae `z = sqrt(2) x`, ascending.
    pub z: Vec<f64>,
    /// `ln p` for the probability weights (sum to 1).
    pub ln_weight: Vec<f64>,
}

impl AgqRule {
    /// The cached rule for `n` nodes, built once from `nodes_and_weights`.
    pub fn cached(n: usize) -> Result<Arc<Self>> {
        static CACHE: OnceLock<Mutex<HashMap<usize, Arc<AgqRule>>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(rule) = cache.lock().expect("agq rule cache poisoned").get(&n) {
            return Ok(Arc::clone(rule));
        }
        let rule = Arc::new(Self::build(n)?);
        cache
            .lock()
            .expect("agq rule cache poisoned")
            .insert(n, Arc::clone(&rule));
        Ok(rule)
    }

    fn build(n: usize) -> Result<Self> {
        if n > MAX_NODES_PER_DIMENSION {
            return Err(MantraError::Validation(format!(
                "nodes_per_dimension {n} exceeds the implementation-tested maximum {MAX_NODES_PER_DIMENSION}"
            )));
        }
        let nodes = nodes_and_weights(n)?;
        let mut z = Vec::with_capacity(n);
        let mut ln_weight = Vec::with_capacity(n);
        for node in nodes {
            if node.weight.is_nan() || node.weight <= 0.0 || !node.node.is_finite() {
                return Err(MantraError::Numerical(format!(
                    "Gauss-Hermite rule of order {n} produced a non-positive weight or non-finite node"
                )));
            }
            z.push(std::f64::consts::SQRT_2 * node.node);
            ln_weight.push(math::ln(node.weight));
        }
        Ok(Self { z, ln_weight })
    }
}

/// A planned `n^q` tensor grid. Planning is checked: an overflowing or over-budget grid is an
/// explicit error that reports the requested and permitted sizes; `n` is never silently reduced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuadratureGrid {
    nodes_per_dimension: usize,
    dimension: usize,
    total_points: usize,
}

impl QuadratureGrid {
    /// Plans the grid. `dimension == 0` is the ordinary conditional likelihood and has exactly one
    /// effective grid point for every requested `n`.
    pub fn plan(nodes_per_dimension: usize, dimension: usize, max_points: usize) -> Result<Self> {
        if nodes_per_dimension == 0 {
            return Err(MantraError::Validation(
                "nodes_per_dimension must be at least 1".into(),
            ));
        }
        let total = if dimension == 0 {
            Some(1usize)
        } else {
            u32::try_from(dimension)
                .ok()
                .and_then(|d| nodes_per_dimension.checked_pow(d))
        };
        match total {
            Some(total) if total <= max_points => Ok(Self {
                nodes_per_dimension,
                dimension,
                total_points: total,
            }),
            Some(total) => Err(MantraError::Validation(format!(
                "adaptive Gauss-Hermite grid of {nodes_per_dimension}^{dimension} = {total} nodes per subject exceeds the declared maximum_quadrature_points_per_subject = {max_points}"
            ))),
            None => Err(MantraError::Validation(format!(
                "adaptive Gauss-Hermite grid of {nodes_per_dimension}^{dimension} nodes per subject overflows usize; the declared maximum_quadrature_points_per_subject is {max_points}"
            ))),
        }
    }

    pub fn nodes_per_dimension(&self) -> usize {
        self.nodes_per_dimension
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn total_points(&self) -> usize {
        self.total_points
    }

    /// Lazily enumerates the grid in lexicographic order (last dimension fastest).
    pub fn points(&self, rule: Arc<AgqRule>) -> GridPoints {
        GridPoints {
            rule,
            dimension: self.dimension,
            index: vec![0; self.dimension],
            next: 0,
            total: self.total_points,
        }
    }
}

/// One grid point: the index tuple, abscissa and tensor log-weight.
#[derive(Debug, Clone, PartialEq)]
pub struct GridPoint {
    pub ordinal: usize,
    pub index: Vec<usize>,
    pub z: Vec<f64>,
    pub ln_weight: f64,
    /// `|x|^2 = |z|^2 / 2`, the exponent of the Gauss-Hermite weight correction.
    pub x_norm_sq: f64,
}

/// Streaming grid iterator; allocates one small point per step and never the whole grid.
pub struct GridPoints {
    rule: Arc<AgqRule>,
    dimension: usize,
    index: Vec<usize>,
    next: usize,
    total: usize,
}

impl Iterator for GridPoints {
    type Item = GridPoint;

    fn next(&mut self) -> Option<GridPoint> {
        if self.next >= self.total {
            return None;
        }
        let mut z = Vec::with_capacity(self.dimension);
        let mut ln_weight = 0.0;
        let mut z_norm_sq = 0.0;
        for &i in &self.index {
            let zi = self.rule.z[i];
            z.push(zi);
            ln_weight += self.rule.ln_weight[i];
            z_norm_sq += zi * zi;
        }
        let point = GridPoint {
            ordinal: self.next,
            index: self.index.clone(),
            z,
            ln_weight,
            x_norm_sq: 0.5 * z_norm_sq,
        };
        self.next += 1;
        let n = self.rule.z.len();
        for slot in self.index.iter_mut().rev() {
            *slot += 1;
            if *slot < n {
                break;
            }
            *slot = 0;
        }
        Some(point)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.total - self.next;
        (left, Some(left))
    }
}

/// Streaming `ln sum_k exp(g_k)` together with the softmax-weighted sum of per-node vectors
/// `sum_k softmax_k(g) v_k`. Both are rescaled whenever the running maximum grows, so direct
/// exponentiation of a raw `g_k` never occurs and the result is order-stable.
///
/// A term whose weight underflows to zero adds exactly nothing, whatever its vector holds: the
/// derivatives at a node far in a tail can overflow where its density has not, and the first node
/// folded holds all the weight until a larger one arrives. A vector that is not finite and keeps
/// some weight makes the sum not finite, which the caller reports.
#[derive(Debug, Clone)]
pub struct OnlineLogSumExp {
    max: f64,
    sum: f64,
    acc: Vec<f64>,
    count: usize,
}

impl OnlineLogSumExp {
    /// `payload_len` is the length of the per-node vector accumulated beside the scalar (0 for the
    /// value-only path).
    pub fn new(payload_len: usize) -> Self {
        Self {
            max: f64::NEG_INFINITY,
            sum: 0.0,
            acc: vec![0.0; payload_len],
            count: 0,
        }
    }

    pub fn push(&mut self, g: f64, payload: &[f64]) {
        debug_assert_eq!(payload.len(), self.acc.len());
        self.count += 1;
        if g == f64::NEG_INFINITY {
            return;
        }
        if g > self.max {
            let scale = if self.max == f64::NEG_INFINITY {
                0.0
            } else {
                math::exp(self.max - g)
            };
            self.sum *= scale;
            for a in &mut self.acc {
                if scale == 0.0 && !a.is_finite() {
                    *a = 0.0;
                } else {
                    *a *= scale;
                }
            }
            self.max = g;
        }
        let w = math::exp(g - self.max);
        self.sum += w;
        for (a, p) in self.acc.iter_mut().zip(payload) {
            if w != 0.0 || p.is_finite() {
                *a += w * p;
            }
        }
    }

    pub fn count(&self) -> usize {
        self.count
    }

    /// `ln sum_k exp(g_k)`; `-inf` when every term was `-inf`.
    pub fn log_sum_exp(&self) -> f64 {
        if self.sum == 0.0 {
            f64::NEG_INFINITY
        } else {
            self.max + math::ln(self.sum)
        }
    }

    /// `sum_k softmax_k(g) payload_k`.
    pub fn weighted_mean(&self) -> Vec<f64> {
        self.acc.iter().map(|a| a / self.sum).collect()
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::cholesky;

    /// Issue #419: the outermost node of a wide rule is folded first, and its derivatives can
    /// overflow where its density is still a number.
    #[test]
    fn a_term_without_weight_adds_nothing_whatever_its_vector_holds() {
        let ordinary = [(-3.0, [1.0, 2.0]), (-1.0, [0.5, -4.0]), (-2.0, [7.0, 0.25])];
        let overflowed = (-1e300, [f64::INFINITY, f64::NAN]);
        let fold = |terms: &[(f64, [f64; 2])]| {
            let mut sum = OnlineLogSumExp::new(2);
            terms.iter().for_each(|(g, v)| sum.push(*g, v));
            (sum.log_sum_exp(), sum.weighted_mean())
        };
        let expected = fold(&ordinary);
        for place in 0..=ordinary.len() {
            let mut terms = ordinary.to_vec();
            terms.insert(place, overflowed);
            assert_eq!(fold(&terms), expected, "folded at {place}");
        }
        // One that keeps some weight is not hidden.
        let (_, mean) = fold(&[ordinary[0], (-40.0, [f64::INFINITY, 1.0])]);
        assert!(!mean[0].is_finite() && mean[1].is_finite());
    }

    #[test]
    fn one_node_resolves_to_laplace() {
        assert_eq!(
            MarginalApproximation::from_nodes(1).unwrap(),
            MarginalApproximation::LaplaceContinuous
        );
        assert!(MarginalApproximation::from_nodes(0).is_err());
        let agq = MarginalApproximation::from_nodes(5).unwrap();
        assert_eq!(
            agq.kind(),
            ApproximationKind::AdaptiveGaussHermite(AgqSpec::from(5))
        );
        assert_eq!(agq.objective_name(), ADAPTIVE_GAUSS_HERMITE_NAME);
        assert_ne!(agq.objective_name(), LAPLACE_CONTINUOUS_NAME);
        assert!(MarginalApproximation::from_nodes(MAX_NODES_PER_DIMENSION + 1).is_err());
    }

    #[test]
    fn default_is_omitted_from_serialization_kind() {
        assert!(MarginalApproximation::default().is_default());
        let json = serde_json::to_string(&MarginalApproximation::from_nodes(3).unwrap()).unwrap();
        assert!(json.contains("adaptive_gauss_hermite_continuous"), "{json}");
        let back: MarginalApproximation = serde_json::from_str(&json).unwrap();
        assert_eq!(
            back.kind(),
            ApproximationKind::AdaptiveGaussHermite(AgqSpec::from(3))
        );
    }

    /// The factor travels with the node count everywhere a request is read: it is on the wire
    /// only when it is not the default (so every document written before it existed is unchanged),
    /// it survives the round trip and `resolve`, and it never survives a one-node request.
    #[test]
    fn the_grid_factor_is_on_the_wire_only_when_not_the_default_and_never_at_one_node() {
        let default = serde_json::to_value(MarginalApproximation::from_nodes(5).unwrap()).unwrap();
        assert!(default.get("grid_factor").is_none(), "{default}");
        let ferx =
            MarginalApproximation::from_spec(AgqSpec::new(5, GridFactor::InverseTransposeCholesky))
                .unwrap();
        let json = serde_json::to_value(ferx).unwrap();
        assert_eq!(json["grid_factor"], "inverse_transpose_cholesky");
        let back: MarginalApproximation = serde_json::from_value(json).unwrap();
        assert_eq!(back, ferx);
        assert_eq!(back.grid_factor(), GridFactor::InverseTransposeCholesky);
        assert_ne!(ferx, MarginalApproximation::from_nodes(5).unwrap());
        assert_eq!(
            ferx.kind(),
            ApproximationKind::AdaptiveGaussHermite(AgqSpec::new(
                5,
                GridFactor::InverseTransposeCholesky
            ))
        );
        assert_eq!(
            MarginalApproximation::from_spec(AgqSpec::new(1, GridFactor::InverseTransposeCholesky))
                .unwrap(),
            MarginalApproximation::LaplaceContinuous
        );
    }

    /// `L_H^-T` is upper triangular, `A A^T = H^-1`, and it is not the lower Cholesky factor of
    /// `H^-1` (the two coincide only for a diagonal `H`).
    #[test]
    fn the_inverse_transpose_factor_is_an_upper_triangular_square_root_of_the_inverse() {
        let l_h = vec![
            vec![2.0, 0.0, 0.0],
            vec![0.7, 1.5, 0.0],
            vec![-0.4, 0.3, 1.1],
        ];
        let a = inverse_transpose_of_lower(&l_h);
        for i in 0..3 {
            for j in 0..i {
                assert_eq!(a[i][j], 0.0, "strictly lower entries are zero");
            }
        }
        // The same factor from `H^-1 = A A^T` alone.
        let sigma: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| (0..3).map(|k| a[i][k] * a[j][k]).sum())
                    .collect()
            })
            .collect();
        let from_inverse = upper_triangular_factor(&sigma).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!((from_inverse[i][j] - a[i][j]).abs() < 1e-13);
            }
        }
        // H = L_H L_H^T, A A^T = H^-1 means H (A A^T) = I.
        let h: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| (0..3).map(|k| l_h[i][k] * l_h[j][k]).sum())
                    .collect()
            })
            .collect();
        let aat: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| (0..3).map(|k| a[i][k] * a[j][k]).sum())
                    .collect()
            })
            .collect();
        for i in 0..3 {
            for j in 0..3 {
                let product: f64 = (0..3).map(|k| h[i][k] * aat[k][j]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((product - expected).abs() < 1e-12, "[{i}][{j}] = {product}");
            }
        }
        let lower_of_inverse = cholesky(&{
            // H^-1 = A A^T
            aat.clone()
        })
        .unwrap();
        assert!(
            (0..3).any(|i| (0..i).any(|j| (lower_of_inverse[i][j] - a[i][j]).abs() > 1e-6))
                || (0..3).any(|i| (i + 1..3).any(|j| a[i][j].abs() > 1e-6)),
            "the two factors differ"
        );
    }

    #[test]
    fn one_node_rule_is_exactly_zero_and_unit_weight() {
        let rule = AgqRule::cached(1).unwrap();
        assert_eq!(rule.z, vec![0.0]);
        assert_eq!(rule.ln_weight, vec![0.0]);
    }

    /// The normalized rule integrates standard-normal moments exactly through degree `2n - 1`
    /// (and the degree-`2n` moment is *not* exact, which would pass under an over-wide rule).
    #[test]
    fn rule_integrates_standard_normal_moments_through_degree_2n_minus_1() {
        for n in 1..=12usize {
            let rule = AgqRule::cached(n).unwrap();
            let mut double_factorial = 1.0_f64;
            for degree in 0..=(2 * n) {
                let exact = if degree % 2 == 1 {
                    0.0
                } else {
                    if degree >= 2 {
                        double_factorial *= (degree - 1) as f64;
                    }
                    double_factorial
                };
                let terms: Vec<f64> = rule
                    .z
                    .iter()
                    .zip(&rule.ln_weight)
                    .map(|(z, lw)| math::exp(*lw) * z.powi(degree as i32))
                    .collect();
                let quad: f64 = terms.iter().sum();
                // Rounding of a monomial is relative to the magnitude of its terms, not to the
                // (possibly zero) exact moment.
                let abs_sum: f64 = terms.iter().map(|t| t.abs()).sum();
                let scale = abs_sum.max(exact.abs()).max(1.0);
                if degree < 2 * n {
                    assert!(
                        (quad - exact).abs() <= 1e-9 * scale,
                        "n={n} degree={degree}: {quad} vs {exact}"
                    );
                } else {
                    assert!(
                        (quad - exact).abs() > 1e-6 * scale,
                        "n={n} degree 2n unexpectedly exact"
                    );
                }
            }
        }
    }

    #[test]
    fn grid_enumerates_n_pow_q_unique_lexicographic_points() {
        let grid = QuadratureGrid::plan(3, 3, 100).unwrap();
        assert_eq!(grid.total_points(), 27);
        let rule = AgqRule::cached(3).unwrap();
        let points: Vec<GridPoint> = grid.points(rule).collect();
        assert_eq!(points.len(), 27);
        for (ordinal, point) in points.iter().enumerate() {
            assert_eq!(point.ordinal, ordinal);
            let decoded = point.index[0] * 9 + point.index[1] * 3 + point.index[2];
            assert_eq!(decoded, ordinal, "last dimension must vary fastest");
        }
        let mut seen: Vec<_> = points.iter().map(|p| p.index.clone()).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 27);
        let weight_sum: f64 = points.iter().map(|p| math::exp(p.ln_weight)).sum();
        assert!((weight_sum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn grid_rejects_overflow_and_resource_excess_with_both_sizes() {
        let err = QuadratureGrid::plan(10, 6, 100_000)
            .unwrap_err()
            .to_string();
        assert!(err.contains("1000000") && err.contains("100000"), "{err}");
        let err = QuadratureGrid::plan(101, 64, usize::MAX)
            .unwrap_err()
            .to_string();
        assert!(err.contains("overflows"), "{err}");
        assert!(QuadratureGrid::plan(0, 2, 10).is_err());
    }

    #[test]
    fn zero_dimension_has_one_effective_point_for_every_n() {
        for n in [1usize, 2, 9, 101] {
            let grid = QuadratureGrid::plan(n, 0, 1).unwrap();
            assert_eq!(grid.total_points(), 1);
            let points: Vec<_> = grid.points(AgqRule::cached(n).unwrap()).collect();
            assert_eq!(points.len(), 1);
            assert_eq!(points[0].ln_weight, 0.0);
            assert_eq!(points[0].x_norm_sq, 0.0);
        }
    }

    /// Reference two-pass log-sum-exp and softmax-weighted mean, with the max subtracted once.
    fn batch(gs: &[f64], payloads: &[[f64; 2]]) -> (f64, [f64; 2]) {
        let max = gs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = gs.iter().map(|g| math::exp(g - max)).collect();
        let total: f64 = weights.iter().sum();
        let mut mean = [0.0; 2];
        for (w, p) in weights.iter().zip(payloads) {
            mean[0] += w * p[0] / total;
            mean[1] += w * p[1] / total;
        }
        (max + math::ln(total), mean)
    }

    #[test]
    fn online_log_sum_exp_matches_batch_over_adversarial_dynamic_range() {
        // 1e5 nats of dynamic range, ascending/descending/shuffled, shifted so the *whole* range
        // sits where direct exponentiation overflows (+800) or underflows (-800): the control
        // below must break, or the test would not discriminate a naive implementation.
        for offset in [800.0_f64, 0.0, -800.0] {
            let base: Vec<f64> = (0..64)
                .map(|k| offset - 1500.0 * (k as f64) + 3.0 * ((k * 7) % 5) as f64)
                .collect();
            let payloads: Vec<[f64; 2]> =
                (0..64).map(|k| [k as f64, math::sin(k as f64)]).collect();
            let (ref_lse, ref_mean) = batch(&base, &payloads);
            for order in 0..3 {
                let mut idx: Vec<usize> = (0..64).collect();
                match order {
                    0 => {}
                    1 => idx.reverse(),
                    _ => idx.sort_by_key(|k| (k * 37) % 64),
                }
                let mut acc = OnlineLogSumExp::new(2);
                for &k in &idx {
                    acc.push(base[k], &payloads[k]);
                }
                assert!(
                    (acc.log_sum_exp() - ref_lse).abs() < 1e-9,
                    "offset {offset} order {order}"
                );
                let mean = acc.weighted_mean();
                assert!(
                    (mean[0] - ref_mean[0]).abs() < 1e-9 && (mean[1] - ref_mean[1]).abs() < 1e-9,
                    "offset {offset} order {order}"
                );
            }
            if offset != 0.0 {
                let naive: f64 = math::ln(base.iter().map(|g| math::exp(*g)).sum::<f64>());
                assert!(
                    !naive.is_finite(),
                    "offset {offset}: the control must break direct exponentiation"
                );
            }
        }
    }

    #[test]
    fn online_log_sum_exp_keeps_neg_infinity_terms_in_the_count() {
        let mut acc = OnlineLogSumExp::new(0);
        acc.push(f64::NEG_INFINITY, &[]);
        assert_eq!(acc.log_sum_exp(), f64::NEG_INFINITY);
        acc.push(-2.0, &[]);
        assert_eq!(acc.count(), 2);
        assert!((acc.log_sum_exp() + 2.0).abs() < 1e-15);
    }

    fn curve(t: f64, s: f64) -> Vec<Vec<f64>> {
        // A whitened Hessian with eigenvalues near 6.84, 0.474 and 0.338 (two below one)
        // and smooth directions `E`, `F`, `G` in `W(t, s) = W0 + t E + s F + t s G`.
        let w0 = [[3.1, 1.2, -2.9], [1.2, 0.95, -1.4], [-2.9, -1.4, 3.6]];
        let e = [[0.3, -0.1, 0.2], [-0.1, 0.5, 0.05], [0.2, 0.05, -0.4]];
        let f = [[-0.2, 0.25, 0.1], [0.25, 0.1, -0.3], [0.1, -0.3, 0.6]];
        let g = [[0.4, 0.1, -0.2], [0.1, -0.3, 0.2], [-0.2, 0.2, 0.1]];
        (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| w0[i][j] + t * e[i][j] + s * f[i][j] + t * s * g[i][j])
                    .collect()
            })
            .collect()
    }

    fn floored(w: &[Vec<f64>]) -> Vec<Vec<f64>> {
        PriorFlooredAnchor::of(w)
            .unwrap()
            .map_or_else(|| w.to_vec(), |anchor| anchor.matrix().to_vec())
    }

    /// Fails under a floor that differentiates only the floored eigenvalues and not the rotation
    /// of the eigenvectors, under a first divided difference of one across the kink, and under a
    /// second-order formula without the straddling terms.
    #[test]
    fn the_prior_floored_anchor_differentials_match_finite_differences() {
        let w = curve(0.0, 0.0);
        let anchor = PriorFlooredAnchor::of(&w)
            .unwrap()
            .expect("two eigenvalues are below one");
        let values = anchor.eigenvalues();
        assert!(
            values[0] > 1.0 && values[1] < 1.0 && values[2] < 1.0,
            "{values:?}"
        );
        let h = 1e-5;
        let column = |t: f64, s: f64| floored(&curve(t, s));
        let d_t: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| (column(h, 0.0)[i][j] - column(-h, 0.0)[i][j]) / (2.0 * h))
                    .collect()
            })
            .collect();
        let (e, f, g) = {
            let at = |t: f64, s: f64| curve(t, s);
            let diff = |a: Vec<Vec<f64>>, b: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
                (0..3)
                    .map(|i| (0..3).map(|j| a[i][j] - b[i][j]).collect())
                    .collect()
            };
            let e = diff(at(1.0, 0.0), at(0.0, 0.0));
            let f = diff(at(0.0, 1.0), at(0.0, 0.0));
            let g = diff(
                diff(at(1.0, 1.0), at(1.0, 0.0)),
                diff(at(0.0, 1.0), at(0.0, 0.0)),
            );
            (e, f, g)
        };
        let first = anchor.first(&e);
        let hh = 1e-4;
        let d_ts: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| {
                        (column(hh, hh)[i][j] - column(hh, -hh)[i][j] - column(-hh, hh)[i][j]
                            + column(-hh, -hh)[i][j])
                            / (4.0 * hh * hh)
                    })
                    .collect()
            })
            .collect();
        let second = anchor.second(&e, &f, &g);
        for i in 0..3 {
            for j in 0..3 {
                assert!((first[i][j] - d_t[i][j]).abs() < 1e-7, "first [{i}][{j}]");
                assert!(
                    (second[i][j] - d_ts[i][j]).abs() < 1e-5,
                    "second [{i}][{j}]: {} against {}",
                    second[i][j],
                    d_ts[i][j]
                );
            }
        }
    }

    /// The floor is a property of `H` and the prior, not of the whitening factor: rotating the
    /// whitened basis rotates the floored anchor. A matrix with no eigenvalue below one is its own
    /// anchor (`None`).
    #[test]
    fn the_prior_floored_anchor_is_rotation_equivariant_and_absent_above_one() {
        let w = curve(0.0, 0.0);
        let (c, s) = (0.6_f64, 0.8_f64);
        let r = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let rotate = |m: &[Vec<f64>]| -> Vec<Vec<f64>> {
            (0..3)
                .map(|i| {
                    (0..3)
                        .map(|j| {
                            (0..3)
                                .map(|a| (0..3).map(|b| r[a][i] * m[a][b] * r[b][j]).sum::<f64>())
                                .sum()
                        })
                        .collect()
                })
                .collect()
        };
        let (left, right) = (floored(&rotate(&w)), rotate(&floored(&w)));
        for i in 0..3 {
            for j in 0..3 {
                assert!((left[i][j] - right[i][j]).abs() < 1e-12);
            }
        }
        let convex = vec![vec![2.0, 0.3], vec![0.3, 1.5]];
        assert!(PriorFlooredAnchor::of(&convex).unwrap().is_none());
    }
}
