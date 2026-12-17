//! `PriorMomentGaussianContinuous` (issue #222, research pilot; `docs/lower-laplace.md`).
//!
//! A Gaussian projection of each subject's marginal observation law. With `eta = B(c) w`,
//! `B B^T = Omega` (the basis that moves with Omega's chart, `moving_basis`) and `w ~ N(0, I)`,
//! the conditional mean of the observed records is `mu(w) = f(theta, B w)` and, under the
//! constant additive residual this pilot is declared for, their conditional covariance is
//! `R = diag(sigma_e^2)`. The law is
//!
//! ```text
//! m = sum_k omega_k mu(w_k),   V = sum_k omega_k (mu(w_k) - m)(mu(w_k) - m)^T + R,
//! y ~ N(m, V)
//! ```
//!
//! over a fixed product Gauss-Hermite rule `(w_k, omega_k)` in the prior's whitened coordinates
//! (three or five points per dimension, closed-form nodes and positive weights). With exact
//! moments `N(m, V)` is the Gaussian closest to the marginal law in `KL(p || q)`; the finite rule
//! defines the objective, and the rule never changes as the parameters move. It is a separately
//! named law, not an approximation of the Laplace term or of the marginal likelihood: matching two
//! moments says nothing of the tails.
//!
//! Its derivatives are those of the same finite-rule moments. The nodes are fixed in `w`, so a
//! fixed effect moves `mu(w_k)` through its own sensitivity, an Omega chart coordinate through
//! `d eta_k / d c_a = (dB/dc_a) w_k` and a residual scale only `R`:
//!
//! ```text
//! d_a m = sum_k omega_k d_a mu_k,
//! d_a V = sum_k omega_k [(d_a mu_k - d_a m) delta_k^T + delta_k (d_a mu_k - d_a m)^T] + d_a R,
//! delta_k = mu_k - m.
//! ```
//!
//! The score and the full expected Fisher information of `N(m, V)` are read from that one
//! assembly by the first-order laws' own `law_value_and_score` and `law_information`.
//!
//! Scope (the pilot's, refused by name otherwise): single-level subject random effects, at most
//! three of them, an Omega with no `same` replica or held group, every endpoint an
//! `additive_normal`, observed continuous records. A mean-dependent residual variance would have to
//! enter as `E_w[R(w)]`, never `R(0)` or a working variance, and is not built.

use mantra_data::SubjectEvents;
use mantra_model::{ExecutableModelPlan, ResidualError, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::first_order_marginal::{cholesky_of, solve, Layout, SubjectLaw};
use crate::MovingBasis;

/// The objective's name.
pub const PRIOR_MOMENT_GAUSSIAN_OBJECTIVE: &str = "PriorMomentGaussianContinuous";

/// The largest random-effect dimension the pilot is declared for (`3^3 = 27` nodes, `5^3 = 125`).
pub const PRIOR_MOMENT_MAX_DIMENSION: usize = 3;

/// The fixed product Gauss-Hermite rule the moments are taken with: three or five points per
/// dimension, in the prior's whitened coordinates, nodes and weights in closed form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorMomentRule {
    pub points_per_dimension: u8,
}

impl Default for PriorMomentRule {
    fn default() -> Self {
        Self {
            points_per_dimension: 3,
        }
    }
}

impl PriorMomentRule {
    /// The rule with `points_per_dimension` points; only 3 and 5 are declared.
    pub fn new(points_per_dimension: u8) -> Result<Self> {
        match points_per_dimension {
            3 | 5 => Ok(Self {
                points_per_dimension,
            }),
            other => Err(MantraError::Validation(format!(
                "{PRIOR_MOMENT_GAUSSIAN_OBJECTIVE}: the moment rule has 3 or 5 points per \
                 dimension, not {other} (issue #222)"
            ))),
        }
    }

    /// The one-dimensional rule for a standard normal: nodes and probability weights (summing to
    /// one). Three points are `{-sqrt 3, 0, sqrt 3}` with `{1/6, 2/3, 1/6}`; five are
    /// `{0, +-sqrt(5 - sqrt 10), +-sqrt(5 + sqrt 10)}` with `{8/15, (7 + 2 sqrt 10)/60,
    /// (7 - 2 sqrt 10)/60}`. Both integrate every polynomial of degree `2n - 1` exactly.
    pub fn one_dimensional(self) -> (Vec<f64>, Vec<f64>) {
        match self.points_per_dimension {
            3 => {
                let s = 3.0_f64.sqrt();
                (vec![-s, 0.0, s], vec![1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
            }
            _ => {
                let r = 10.0_f64.sqrt();
                let inner = (5.0 - r).sqrt();
                let outer = (5.0 + r).sqrt();
                let w_inner = (7.0 + 2.0 * r) / 60.0;
                let w_outer = (7.0 - 2.0 * r) / 60.0;
                (
                    vec![-outer, -inner, 0.0, inner, outer],
                    vec![w_outer, w_inner, 8.0 / 15.0, w_inner, w_outer],
                )
            }
        }
    }

    /// The product rule over `q` dimensions, in lexicographic order with the last dimension
    /// fastest: each node's whitened coordinates and weight.
    pub fn nodes(self, q: usize) -> Vec<(Vec<f64>, f64)> {
        let (z, w) = self.one_dimensional();
        let n = z.len();
        let count = n.pow(q as u32);
        (0..count)
            .map(|ordinal| {
                let mut index = ordinal;
                let mut point = vec![0.0; q];
                let mut weight = 1.0;
                for k in (0..q).rev() {
                    let i = index % n;
                    index /= n;
                    point[k] = z[i];
                    weight *= w[i];
                }
                (point, weight)
            })
            .collect()
    }
}

/// Refuses a plan outside the pilot's declared scope, by name. The hierarchy, mixture, FREM, lag
/// and custom-likelihood refusals are the first-order laws' own (`require_first_order_information`),
/// made before this.
pub fn require_prior_moment_scope(model: &ExecutableModelPlan) -> Result<()> {
    let q = model.eta_dimension();
    if q > PRIOR_MOMENT_MAX_DIMENSION {
        return Err(MantraError::Unsupported(format!(
            "{PRIOR_MOMENT_GAUSSIAN_OBJECTIVE}: the plan has {q} random effects; the pilot's fixed \
             product rule is declared for at most {PRIOR_MOMENT_MAX_DIMENSION} (issue #222)"
        )));
    }
    if !model.omega_replicas.is_empty() || !model.omega_held.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{PRIOR_MOMENT_GAUSSIAN_OBJECTIVE}: an Omega with a `same` replica or a held group is \
             not supported by the pilot (issue #222)"
        )));
    }
    for endpoint in 0..model.endpoint_count() {
        if !matches!(
            model.endpoint_residual(endpoint),
            ResidualError::Additive { .. }
        ) {
            return Err(MantraError::Unsupported(format!(
                "{PRIOR_MOMENT_GAUSSIAN_OBJECTIVE}: endpoint {} does not have an additive_normal \
                 residual; the pilot is declared for a constant additive residual only, and a \
                 mean-dependent variance would have to enter as E_w[R(w)], which is not built \
                 (issue #222)",
                model.model.endpoints[endpoint].id.0
            )));
        }
    }
    Ok(())
}

/// One observed record of a subject: its row, endpoint and value.
pub(crate) struct ObservedRecord {
    pub(crate) source_row: usize,
    pub(crate) endpoint: usize,
    pub(crate) observation: f64,
}

/// Why a subject's law could not be formed.
pub(crate) enum PriorMomentFailure {
    /// A node's predictions could not be computed: the node's ordinal, its whitened coordinates
    /// and the error.
    Node {
        ordinal: usize,
        w: Vec<f64>,
        error: MantraError,
    },
    /// A node's observed records are not the subject's.
    Records(String),
    /// `V` is not positive definite.
    Covariance,
}

/// One subject's law over its observed `records` and the residuals `y - m`, with its derivatives
/// over `layout` when `derivatives`. `plan` has the subject's covariates bound.
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
pub(crate) fn prior_moment_law(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    layout: &Layout,
    basis: &MovingBasis,
    rule: PriorMomentRule,
    records: &[ObservedRecord],
    derivatives: bool,
    policy: &RuntimePolicy,
) -> std::result::Result<(SubjectLaw<f64>, Vec<f64>), PriorMomentFailure> {
    let n = records.len();
    let d = layout.dimension;
    let p = layout.p();
    let q = plan.eta_dimension();
    let free_residual_offset = p;
    let omega_offset = p + layout.free_residual.len();
    let nodes = rule.nodes(q);
    // Each node's mean over the observed records and, with derivatives, `d mu / d theta_a`.
    let mut means: Vec<Vec<f64>> = Vec::with_capacity(nodes.len());
    let mut mean_derivatives: Vec<Vec<Vec<f64>>> = Vec::with_capacity(nodes.len());
    let zero_latent = vec![vec![0.0; d]; basis.latent_dimension()];
    for (ordinal, (w, _)) in nodes.iter().enumerate() {
        let eta = basis.eta(w);
        let sensitivities = mantra_engine::kernel_program::simulate_subject_with_sensitivities(
            plan,
            subject,
            &eta,
            policy.generic_ode_solver,
        )
        .map_err(|error| PriorMomentFailure::Node {
            ordinal,
            w: w.clone(),
            error,
        })?;
        let observed: Vec<_> = sensitivities
            .iter()
            .filter(|s| s.prediction.record_state == mantra_engine::PredictionRecordState::Observed)
            .collect();
        if observed.len() != n
            || observed.iter().zip(records).any(|(s, r)| {
                s.prediction.source_row != r.source_row || s.prediction.endpoint != r.endpoint
            })
        {
            return Err(PriorMomentFailure::Records(format!(
                "{PRIOR_MOMENT_GAUSSIAN_OBJECTIVE}: the observed records of {} at node {ordinal} \
                 are not those at the prior mean",
                subject.subject.0
            )));
        }
        means.push(observed.iter().map(|s| s.prediction.prediction).collect());
        if derivatives {
            // d eta / d c_a = (dB/dc_a) w for an Omega coordinate; zero for the others.
            let eta_by_theta = basis.eta_sensitivity(w, &zero_latent, omega_offset);
            let mut columns = vec![vec![0.0; n]; d];
            for (i, s) in observed.iter().enumerate() {
                for (a, &fixed) in layout.free_fixed.iter().enumerate() {
                    columns[a][i] = s.fixed_log_derivatives[fixed];
                }
                for a in omega_offset..d {
                    columns[a][i] = (0..q)
                        .map(|m| s.eta_derivatives[m] * eta_by_theta[m][a])
                        .sum();
                }
            }
            mean_derivatives.push(columns);
        }
    }
    // The moments, reduced in node order.
    let mut m = vec![0.0; n];
    for ((_, weight), mean) in nodes.iter().zip(&means) {
        for i in 0..n {
            m[i] += weight * mean[i];
        }
    }
    let deltas: Vec<Vec<f64>> = means
        .iter()
        .map(|mean| (0..n).map(|i| mean[i] - m[i]).collect())
        .collect();
    let variances: Vec<f64> = records
        .iter()
        .map(|r| plan.endpoint_residual(r.endpoint).variance(0.0, None))
        .collect();
    let mut covariance = vec![vec![0.0; n]; n];
    for ((_, weight), delta) in nodes.iter().zip(&deltas) {
        for i in 0..n {
            for k in 0..=i {
                covariance[i][k] += weight * delta[i] * delta[k];
            }
        }
    }
    for i in 0..n {
        for k in 0..i {
            covariance[k][i] = covariance[i][k];
        }
        covariance[i][i] += variances[i];
    }
    let lower = cholesky_of(&covariance).ok_or(PriorMomentFailure::Covariance)?;
    let residuals: Vec<f64> = records
        .iter()
        .zip(&m)
        .map(|(r, mean)| r.observation - mean)
        .collect();
    if !derivatives {
        return Ok((
            SubjectLaw {
                n,
                lower,
                derivatives: Vec::new(),
                scored: Vec::new(),
                dmu_columns: Vec::new(),
                solved_dmu: Vec::new(),
            },
            residuals,
        ));
    }
    // d m and d delta_k.
    let mut dmu_columns = vec![vec![0.0; n]; d];
    for ((_, weight), columns) in nodes.iter().zip(&mean_derivatives) {
        for a in 0..d {
            for i in 0..n {
                dmu_columns[a][i] += weight * columns[a][i];
            }
        }
    }
    // d R / d theta_a: an additive scale's own variance `sigma^2`, through its chart.
    let chart = plan.residual_chart_derivatives();
    let mut dvar = vec![vec![0.0; n]; d];
    for (i, r) in records.iter().enumerate() {
        let endpoint = &plan.endpoints[r.endpoint];
        let full = endpoint.residual_range.start;
        if layout.slot_rows.is_empty() {
            if let Some(ordinal) = layout.free_residual.iter().position(|&f| f == full) {
                let sigma = endpoint.residual.scale_value(0);
                dvar[free_residual_offset + ordinal][i] = 2.0 * sigma * chart[full].0;
            }
        } else {
            // A residual relation (issue #98): the scale's row over the free coordinates.
            let sigma = endpoint.residual.scale_value(0);
            for &(ordinal, derivative) in &layout.slot_rows[full] {
                dvar[free_residual_offset + ordinal][i] += 2.0 * sigma * derivative;
            }
        }
    }
    let mut dv = vec![vec![vec![0.0; n]; n]; d];
    for a in 0..d {
        for ((_, weight), (delta, columns)) in
            nodes.iter().zip(deltas.iter().zip(&mean_derivatives))
        {
            let ddelta: Vec<f64> = (0..n).map(|i| columns[a][i] - dmu_columns[a][i]).collect();
            for i in 0..n {
                for k in 0..=i {
                    dv[a][i][k] += weight * (ddelta[i] * delta[k] + delta[i] * ddelta[k]);
                }
            }
        }
        for i in 0..n {
            for k in 0..i {
                dv[a][k][i] = dv[a][i][k];
            }
            dv[a][i][i] += dvar[a][i];
        }
    }
    let scored: Vec<Vec<Vec<f64>>> = dv
        .iter()
        .map(|derivative| {
            let mut scored = vec![vec![0.0; n]; n];
            for column in 0..n {
                let rhs: Vec<f64> = (0..n).map(|row| derivative[row][column]).collect();
                let solved = solve(&lower, &rhs);
                for row in 0..n {
                    scored[row][column] = solved[row];
                }
            }
            scored
        })
        .collect();
    let solved_dmu: Vec<Vec<f64>> = dmu_columns.iter().map(|c| solve(&lower, c)).collect();
    Ok((
        SubjectLaw {
            n,
            lower,
            derivatives: dv,
            scored,
            dmu_columns,
            solved_dmu,
        },
        residuals,
    ))
}
