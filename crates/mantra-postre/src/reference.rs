//! The simultaneous reference fits on the recycled objective (`docs/postre.md` section 7), two
//! arms whose default Gate 1 chooses:
//!
//! - **Arm G**, `recycled_map(gaussian_group)`: every coefficient `beta_k ~ N(0, s_g^2)` with its
//!   group's declared scale, minimized by the shared trust-region core from keyed multistarts;
//!   every distinct qualified mode and every failed start is kept. Its draws are the Gaussian at
//!   the best mode under the objective's own Hessian (Laplace draws, named as such).
//! - **Arm H**, `recycled_posterior(grouped_regularized_horseshoe)`: non-centred,
//!   `beta_k = beta~_k tau lambda~_g`, `lambda~_g^2 = c^2 lambda_g^2 / (c^2 + tau^2 lambda_g^2)`
//!   (Piironen and Vehtari 2017), `tau ~ C+(0, tau_0)`, `lambda_g ~ C+(0, 1)`, every coefficient of
//!   a group (a nonlinear form's included) shrunk through the group's one local scale; sampled by
//!   MANTRA's NUTS on keyed chains. Its point summary is the posterior mean, never a MAP.
//!
//! Each reports its surrogate part and its prior part apart. A draw or trial whose subject
//! locations leave support has no density: the reference is the posterior truncated to support.
//! Arm G refuses such a trial and drops such a draw. Arm H, under `support: draws` (the default),
//! moves on the surfaces' own continuation (their quadratic trend plus decaying kernel terms, a
//! smooth potential with no wall) and rejects each retained draw outside support, which is exact
//! rejection sampling of the truncated posterior; the continuation is refused by name unless its
//! curvature in the coefficients is positive definite. Under `support: trajectory` every leapfrog
//! point outside support is an infinite potential (a NUTS divergence).

use mantra_engine::chain_diagnostics::{ess_bulk, ess_tail, rank_normalized_r_hat};
use mantra_engine::KeyedRng;
use mantra_fit::posterior_sampling::nuts::{run_chains, ChainSchedule, NutsSettings, Potential};
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, MetricFrame, ObjectiveEvaluation, RtrCoreConfig,
};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::objective::Recycled;

pub const RECYCLED_MAP_GAUSSIAN: &str = "recycled_map(gaussian_group)";
pub const RECYCLED_POSTERIOR_HORSESHOE: &str = "recycled_posterior(grouped_regularized_horseshoe)";

/// The reference section of a PostRe request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReferenceRequest {
    pub arm: ReferenceArm,
    pub seed: u64,
    /// How many reference draws the projection reads.
    #[serde(default = "default_draws")]
    pub draws: usize,
    /// The unit each coefficient's prior scale is declared in.
    #[serde(default)]
    pub coefficient_scale: CoefficientScale,
}

/// The unit a reference arm's prior scales are declared in: per unit of each coefficient's function
/// (the default), or per standard deviation of its column over the bank's subjects, so that a prior
/// means the same for a covariate recorded in mL/min as for one in mg/dL. The columns are covariate
/// values only, never an outcome.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CoefficientScale {
    #[default]
    PerUnit,
    PerColumnSd,
}

impl CoefficientScale {
    fn is_per_unit(&self) -> bool {
        *self == CoefficientScale::PerUnit
    }

    /// Each coefficient's unit `u_k`: its prior applies to `beta_k u_k`. One, or the standard
    /// deviation of its column over every subject of the dictionary, in bank order.
    pub fn units(&self, recycled: &Recycled<'_>) -> Result<Vec<f64>> {
        self.units_of(recycled.dictionary, &recycled.columns)
    }

    /// [`Self::units`] of `columns` of `dictionary`.
    pub fn units_of(
        &self,
        dictionary: &crate::candidates::Dictionary,
        columns: &[crate::candidates::Column],
    ) -> Result<Vec<f64>> {
        columns
            .iter()
            .map(|c| {
                if self.is_per_unit() {
                    return Ok(1.0);
                }
                // Over the subjects that have the covariate (not imputed, not marginalized).
                let values: Vec<f64> = dictionary.groups[c.group].forms[c.form]
                    .columns
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| dictionary.observed(c.group, *i))
                    .map(|(_, subject)| subject[c.function])
                    .collect();
                let n = values.len() as f64;
                let mean = values.iter().sum::<f64>() / n;
                let sd = (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>()
                    / (n - 1.0).max(1.0))
                .sqrt();
                if sd.is_finite() && sd > 0.0 {
                    Ok(sd)
                } else {
                    let group = &dictionary.groups[c.group];
                    Err(MantraError::Validation(format!(
                        "{}: the column {} has no spread over the subjects, so a prior per its \
                         standard deviation has no unit",
                        group.id, group.forms[c.form].coefficients[c.function]
                    )))
                }
            })
            .collect()
    }
}

fn default_draws() -> usize {
    400
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReferenceArm {
    GaussianMap {
        /// Each coefficient's prior standard deviation, in its axis's chart units per unit of its
        /// function.
        scale: f64,
        /// Keyed random starts beside the zero start.
        #[serde(default = "default_starts")]
        starts: usize,
        #[serde(default = "default_iterations")]
        max_iterations: usize,
    },
    Horseshoe {
        /// The global scale's half-Cauchy scale `tau_0`.
        global_scale: f64,
        /// The slab scale `c`.
        slab_scale: f64,
        #[serde(default = "default_chains")]
        chains: usize,
        #[serde(default = "default_warmup")]
        warmup: usize,
        /// Draws each chain keeps after warm-up; every one is read by the diagnostics, and the
        /// projection reads `draws` of them, thinned evenly.
        #[serde(default = "default_samples_per_chain")]
        samples_per_chain: usize,
        /// The sampler's settings. Undeclared, the sampler's defaults with a target acceptance of
        /// 0.99, the usual setting for a horseshoe; a declared block is read as written, its
        /// omitted fields from the sampler's defaults.
        #[serde(default = "horseshoe_nuts")]
        nuts: NutsSettings,
        /// Where support is certified.
        #[serde(default)]
        support: SupportCertification,
    },
}

/// Where arm H certifies support.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SupportCertification {
    /// On the retained draws: the chains move on the surfaces' continuation and a retained draw
    /// outside support is rejected (exact rejection sampling of the posterior truncated to support).
    #[default]
    Draws,
    /// On every leapfrog point: outside support the potential is infinite (a divergence).
    Trajectory,
}

fn horseshoe_nuts() -> NutsSettings {
    NutsSettings {
        target_acceptance: 0.99,
        ..NutsSettings::default()
    }
}

fn default_starts() -> usize {
    4
}
fn default_iterations() -> usize {
    200
}
fn default_chains() -> usize {
    4
}
fn default_warmup() -> usize {
    1000
}
fn default_samples_per_chain() -> usize {
    1000
}

/// One start of arm G.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MapStart {
    pub start: usize,
    pub coefficients: Vec<f64>,
    pub converged: bool,
    pub reason: String,
    pub iterations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// The index of the distinct mode it reached, among `modes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<usize>,
}

/// What a reference fit reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub objective: String,
    pub labels: Vec<String>,
    /// The point summary: the best mode (arm G) or the posterior mean (arm H).
    pub point: Vec<f64>,
    pub point_kind: String,
    /// `SurfaceRecycledLaplaceContinuous` at the point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_part: Option<f64>,
    /// The prior's negative log-density at the point (arm G), up to its constant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_part: Option<f64>,
    /// Reference draws the projection reads, in order.
    pub draws: Vec<Vec<f64>>,
    /// Draws that left support and were dropped (arm G's Laplace draws; arm H's retained draws
    /// under draw certification).
    pub draws_out_of_support: usize,
    /// Up to 500 of the dropped draws' coefficients, sorted: where the reference's mass leaves the
    /// bank, which the augmentation loop covers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub draws_outside: Vec<Vec<f64>>,
    /// Arm H under draw certification: leapfrog evaluations outside support, taken on the
    /// surfaces' continuation (a diagnostic; they enter no draw).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_exits: Option<usize>,
    /// What left support: arm G's refused trials and dropped draws; arm H's dropped draws under
    /// draw certification, its infinite-potential evaluations (each a NUTS divergence) under
    /// trajectory certification.
    #[serde(default)]
    pub support_exits: usize,
    /// Up to 500 of the exits' coefficients, sorted: where an augmentation should cover.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exit_coefficients: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub starts: Vec<MapStart>,
    /// Arm G's distinct modes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modes: Vec<Vec<f64>>,
    /// Arm H's chain diagnostics per coefficient.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<CoefficientDiagnostics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divergences: Option<usize>,
    pub qualified: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unqualified_because: Vec<String>,
    /// Local to its own objective: never NLME uncertainty.
    pub note: String,
    /// The unit the prior scales were declared in; the folds' refits read the same.
    #[serde(default, skip_serializing_if = "CoefficientScale::is_per_unit")]
    pub coefficient_scale: CoefficientScale,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoefficientDiagnostics {
    pub label: String,
    pub mean: f64,
    pub sd: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r_hat: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ess_bulk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ess_tail: Option<f64>,
}

const NOTE: &str =
    "A reference is local to its own recycled objective, with Omega and Sigma held at \
the base fit: its curvature and draws are not uncertainty for the final NLME fit.";

struct GaussianObjective<'a, 'b> {
    recycled: &'a Recycled<'b>,
    /// Each coefficient's prior precision, `(u_k / scale)^2`.
    precision: Vec<f64>,
    /// The trials refused for leaving support, in the order tried.
    exits: Vec<Vec<f64>>,
}

impl ManifoldObjective for GaussianObjective<'_, '_> {
    fn evaluate(&mut self, beta: &[f64]) -> Result<ObjectiveEvaluation> {
        match self.recycled.evaluate(beta) {
            Ok(e) => {
                let p = beta.len();
                let value = e.value + prior_value(&self.precision, beta);
                let gradient = (0..p)
                    .map(|k| e.gradient[k] + self.precision[k] * beta[k])
                    .collect();
                let mut hessian = e.hessian;
                for (k, row) in hessian.iter_mut().enumerate() {
                    row[k] += self.precision[k];
                }
                Ok(ObjectiveEvaluation {
                    value: Some(value),
                    feasible: true,
                    gradient,
                    hessian: Some(hessian.clone()),
                    metric: Some(hessian),
                    note: None,
                })
            }
            Err(exit) => Ok(ObjectiveEvaluation {
                value: {
                    self.exits.push(beta.to_vec());
                    None
                },
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some(format!(
                    "leaves support: {} subject(s) need augmentation, {} a refit",
                    exit.augmentation_required, exit.refit_required
                )),
            }),
        }
    }
}

/// The Gaussian prior's negative log-density, up to its constant.
fn prior_value(precision: &[f64], beta: &[f64]) -> f64 {
    0.5 * precision
        .iter()
        .zip(beta)
        .map(|(w, b)| w * b * b)
        .sum::<f64>()
}

#[allow(clippy::too_many_arguments)]
fn gaussian_map(
    recycled: &Recycled<'_>,
    labels: Vec<String>,
    scale: f64,
    starts: usize,
    max_iterations: usize,
    seed: u64,
    draws: usize,
    coefficient_scale: CoefficientScale,
    threads: Option<usize>,
) -> Result<Reference> {
    let p = recycled.dimension();
    let units = coefficient_scale.units(recycled)?;
    let precision: Vec<f64> = units.iter().map(|u| (u / scale) * (u / scale)).collect();
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real { dimension: p }]);
    let defaults = mantra_fit::FitConfig::default();
    let config = RtrCoreConfig {
        max_iterations,
        gradient_tolerance: defaults.gradient_tolerance,
        objective_tolerance: defaults.objective_tolerance,
        metric_frame: MetricFrame::Chart,
        ..RtrCoreConfig::default()
    };
    let start_points: Vec<Vec<f64>> = (0..=starts)
        .map(|s| {
            if s == 0 {
                return vec![0.0; p];
            }
            let mut rng = KeyedRng::new(seed, Some("postre-reference"), s, "map", "start");
            units
                .iter()
                .map(|u| 0.5 * scale / u * rng.sample_standard_normal())
                .collect()
        })
        .collect();
    let results = mantra_exec::map_outer(
        mantra_exec::Axis::Candidate,
        threads,
        start_points.len(),
        |s| {
            let mut objective = GaussianObjective {
                recycled,
                precision: precision.clone(),
                exits: Vec::new(),
            };
            let mut record = MapStart {
                start: s,
                coefficients: start_points[s].clone(),
                converged: false,
                reason: String::new(),
                iterations: 0,
                objective: None,
                failure: None,
                mode: None,
            };
            let outcome = ProductPoint::from_coordinates(&manifold, &start_points[s])
                .and_then(|start| minimize_on_manifold(&manifold, &mut objective, &start, &config));
            match outcome {
                Ok(result) => {
                    record.converged = result.converged;
                    record.reason = format!("{:?}", result.reason);
                    record.iterations = result.iterations.len();
                    let at = objective.evaluate(&result.natural).ok();
                    record.objective = at.as_ref().and_then(|e| e.value);
                    // A stop the trust region named otherwise (its radius collapsed on the
                    // surfaces' rounding) is stationary where the predicted decrease left is
                    // within the methods' tolerance, the rule `methods::fit_structure` applies.
                    if !result.converged {
                        let decrement = at.as_ref().and_then(|e| {
                            crate::methods::newton_decrement(&e.gradient, e.hessian.as_ref()?)
                        });
                        match decrement {
                            Some(d) if d <= crate::methods::NEWTON_DECREMENT_TOLERANCE => {
                                record.converged = true;
                                record.reason =
                                    format!("{:?}, Newton decrement {d:.1e}", result.reason);
                            }
                            Some(d) => {
                                record.reason = format!(
                                    "{:?}, not stationary: Newton decrement {d:.3e} nats",
                                    result.reason
                                )
                            }
                            None => {
                                record.reason = format!(
                                    "{:?}, not stationary: the Hessian is not positive definite",
                                    result.reason
                                )
                            }
                        }
                    }
                    record.coefficients = result.natural;
                }
                Err(error) => record.failure = Some(error.to_string()),
            }
            (record, objective.exits)
        },
    )?;
    // Every start's refused trials, in start order.
    let mut exits: Vec<Vec<f64>> = Vec::new();
    let mut results: Vec<MapStart> = results
        .into_iter()
        .map(|(record, refused)| {
            exits.extend(refused);
            record
        })
        .collect();
    // Distinct modes among the converged starts, in start order.
    let mut modes: Vec<(Vec<f64>, f64)> = Vec::new();
    for record in results.iter_mut() {
        let (true, Some(value)) = (record.converged, record.objective) else {
            continue;
        };
        let found = modes.iter().position(|(mode, _)| {
            mode.iter()
                .zip(&record.coefficients)
                .all(|(a, b)| (a - b).abs() <= 1e-4 * a.abs().max(1.0))
        });
        record.mode = Some(match found {
            Some(index) => index,
            None => {
                modes.push((record.coefficients.clone(), value));
                modes.len() - 1
            }
        });
    }
    let mut unqualified = Vec::new();
    let best = modes
        .iter()
        .enumerate()
        .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
        .map(|(k, _)| k);
    let Some(best) = best else {
        unqualified.push("no start converged".into());
        return Ok(Reference {
            objective: RECYCLED_MAP_GAUSSIAN.into(),
            labels,
            point: vec![0.0; p],
            point_kind: "none".into(),
            surrogate_part: None,
            prior_part: None,
            draws: Vec::new(),
            draws_out_of_support: 0,
            draws_outside: Vec::new(),
            trajectory_exits: None,
            support_exits: exits.len(),
            exit_coefficients: canonical_exits(exits).1,
            starts: results,
            modes: Vec::new(),
            diagnostics: Vec::new(),
            divergences: None,
            qualified: false,
            unqualified_because: unqualified,
            note: NOTE.into(),
            coefficient_scale,
        });
    };
    if modes.len() > 1 {
        unqualified.push(format!(
            "{} distinct modes; the projection reads the best",
            modes.len()
        ));
    }
    let point = modes[best].0.clone();
    let at = recycled
        .evaluate(&point)
        .map_err(|_| MantraError::Numerical("the best mode is outside support".into()))?;
    let prior_part = prior_value(&precision, &point);
    let mut hessian = at.hessian.clone();
    for (k, row) in hessian.iter_mut().enumerate() {
        row[k] += precision[k];
    }
    let lower = mantra_model::cholesky(&hessian).map_err(|error| {
        MantraError::Numerical(format!(
            "the MAP objective's Hessian at the best mode is not positive definite: {error}"
        ))
    })?;
    let mut sampled = Vec::with_capacity(draws);
    let mut out_of_support = 0;
    let mut outside = Vec::new();
    for d in 0..draws {
        let mut rng = KeyedRng::new(seed, Some("postre-reference"), d, "map", "laplace_draw");
        let normal: Vec<f64> = (0..p).map(|_| rng.sample_standard_normal()).collect();
        let shift = mantra_engine::solve_cholesky_transpose_back_substitution(&lower, &normal)?;
        let draw: Vec<f64> = point.iter().zip(&shift).map(|(a, b)| a + b).collect();
        if recycled.support_at(&draw).is_some() {
            out_of_support += 1;
            outside.push(draw.clone());
            exits.push(draw);
        } else {
            sampled.push(draw);
        }
    }
    Ok(Reference {
        objective: RECYCLED_MAP_GAUSSIAN.into(),
        labels,
        point,
        point_kind: "best_mode".into(),
        surrogate_part: Some(at.value),
        prior_part: Some(prior_part),
        draws: sampled,
        draws_out_of_support: out_of_support,
        draws_outside: canonical_exits(outside).1,
        trajectory_exits: None,
        support_exits: exits.len(),
        exit_coefficients: canonical_exits(exits).1,
        starts: results,
        modes: modes.into_iter().map(|(mode, _)| mode).collect(),
        diagnostics: Vec::new(),
        divergences: None,
        qualified: unqualified.is_empty(),
        unqualified_because: unqualified,
        note: NOTE.into(),
        coefficient_scale,
    })
}

/// The horseshoe's potential over `q = [beta~ (p), ln tau, ln lambda_g (G)]`.
pub struct Horseshoe<'a, 'b> {
    recycled: &'a Recycled<'b>,
    /// Each coefficient's group, `0..G`.
    group_of: Vec<usize>,
    groups: usize,
    global_scale: f64,
    slab_scale: f64,
    certification: SupportCertification,
    /// Each coefficient's unit `u_k` (`CoefficientScale::units`): `beta_k = beta~_k r_g / u_k`.
    units: Vec<f64>,
    /// Under trajectory certification, the coefficients of every evaluation that left support, in
    /// arrival order (sorted before they are read, so the set is the same at every thread count).
    exits: std::sync::Mutex<Vec<Vec<f64>>>,
    /// Under draw certification, how many evaluations were taken outside support.
    continued: std::sync::atomic::AtomicUsize,
}

/// `ln p(u)` of `u = ln x` for `x ~ C+(0, s)`, and its derivative, up to a constant.
pub(crate) fn log_half_cauchy_of_log(u: f64, s: f64) -> (f64, f64) {
    let r = math::exp(2.0 * u) / (s * s);
    (u - math::ln_1p(r), 1.0 - 2.0 * r / (1.0 + r))
}

impl Horseshoe<'_, '_> {
    /// `beta`, and each group's `r_g = tau lambda~_g` with `w_g = c^2 / (c^2 + tau^2 lambda_g^2)`.
    fn coefficients(&self, q: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let p = self.group_of.len();
        let tau = math::exp(q[p]);
        let c2 = self.slab_scale * self.slab_scale;
        let mut r = Vec::with_capacity(self.groups);
        let mut w = Vec::with_capacity(self.groups);
        for g in 0..self.groups {
            let lambda = math::exp(q[p + 1 + g]);
            let t2l2 = tau * tau * lambda * lambda;
            r.push(tau * lambda * (c2 / (c2 + t2l2)).sqrt());
            w.push(c2 / (c2 + t2l2));
        }
        let beta = (0..p)
            .map(|k| q[k] * r[self.group_of[k]] / self.units[k])
            .collect();
        (beta, r, w)
    }
}

impl Potential for Horseshoe<'_, '_> {
    fn dimension(&self) -> usize {
        self.group_of.len() + 1 + self.groups
    }

    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)> {
        let p = self.group_of.len();
        let (beta, r, w) = self.coefficients(q);
        let e = match self.certification {
            SupportCertification::Trajectory => match self.recycled.evaluate(&beta) {
                Ok(e) => e,
                Err(_) => {
                    // Outside support: no density.
                    self.exits.lock().expect("exits").push(beta);
                    return Ok((f64::INFINITY, vec![0.0; q.len()]));
                }
            },
            SupportCertification::Draws => {
                if self.recycled.support_at(&beta).is_some() {
                    self.continued
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.recycled.evaluate_unchecked(&beta)
            }
        };
        let mut gradient = vec![0.0; q.len()];
        let mut potential = e.value;
        for k in 0..p {
            let g = self.group_of[k];
            potential += 0.5 * q[k] * q[k];
            gradient[k] = e.gradient[k] * r[g] / self.units[k] + q[k];
            // d beta_k / d ln tau = d beta_k / d ln lambda_g = beta_k w_g.
            let through = e.gradient[k] * beta[k] * w[g];
            gradient[p] += through;
            gradient[p + 1 + g] += through;
        }
        let (log_tau, d_tau) = log_half_cauchy_of_log(q[p], self.global_scale);
        potential -= log_tau;
        gradient[p] -= d_tau;
        for g in 0..self.groups {
            let (log_lambda, d_lambda) = log_half_cauchy_of_log(q[p + 1 + g], 1.0);
            potential -= log_lambda;
            gradient[p + 1 + g] -= d_lambda;
        }
        Ok((potential, gradient))
    }
}

/// The horseshoe potential over the recycled objective's coefficients (`q = [beta~, ln tau,
/// ln lambda_g]`), each coefficient's group in the order its columns first appear.
pub fn horseshoe_potential<'a, 'b>(
    recycled: &'a Recycled<'b>,
    global_scale: f64,
    slab_scale: f64,
    certification: SupportCertification,
) -> Horseshoe<'a, 'b> {
    let mut order: Vec<usize> = Vec::new();
    let group_of: Vec<usize> = recycled
        .columns
        .iter()
        .map(|c| match order.iter().position(|g| *g == c.group) {
            Some(k) => k,
            None => {
                order.push(c.group);
                order.len() - 1
            }
        })
        .collect();
    let units = vec![1.0; group_of.len()];
    Horseshoe {
        recycled,
        group_of,
        groups: order.len(),
        global_scale,
        slab_scale,
        certification,
        units,
        exits: std::sync::Mutex::new(Vec::new()),
        continued: std::sync::atomic::AtomicUsize::new(0),
    }
}

impl<'a, 'b> Horseshoe<'a, 'b> {
    /// The same potential with each coefficient's prior in units `u_k` (`CoefficientScale::units`).
    pub fn with_units(mut self, units: Vec<f64>) -> Self {
        assert_eq!(units.len(), self.group_of.len());
        self.units = units;
        self
    }
}

/// The most exit coefficients a reference keeps (evenly thinned after sorting).
const KEPT_EXITS: usize = 500;

/// Sorted, deduplicated and evenly thinned exit coefficients.
fn canonical_exits(mut exits: Vec<Vec<f64>>) -> (usize, Vec<Vec<f64>>) {
    let count = exits.len();
    exits.sort_by(|a, b| {
        a.iter()
            .zip(b)
            .map(|(x, y)| x.total_cmp(y))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    exits.dedup();
    let total = exits.len();
    if total > KEPT_EXITS {
        exits = (0..KEPT_EXITS)
            .map(|k| exits[k * total / KEPT_EXITS].clone())
            .collect();
    }
    (count, exits)
}

#[allow(clippy::too_many_arguments)]
fn horseshoe(
    recycled: &Recycled<'_>,
    labels: Vec<String>,
    global_scale: f64,
    slab_scale: f64,
    chains: usize,
    warmup: usize,
    samples_per_chain: usize,
    nuts: &NutsSettings,
    certification: SupportCertification,
    seed: u64,
    draws: usize,
    coefficient_scale: CoefficientScale,
    threads: Option<usize>,
) -> Result<Reference> {
    if certification == SupportCertification::Draws {
        // The continuation must be a proper potential: bounded below, which its quadratic part's
        // curvature in the coefficients decides (the kernel terms are bounded).
        mantra_model::cholesky(&recycled.continuation_hessian()).map_err(|error| {
            MantraError::Validation(format!(
                "the surfaces' continuation outside support is not convex in the coefficients \
                 ({error}), so arm H cannot certify support on its draws alone; declare \
                 `support: trajectory`"
            ))
        })?;
    }
    let potential = horseshoe_potential(recycled, global_scale, slab_scale, certification)
        .with_units(coefficient_scale.units(recycled)?);
    let groups = potential.groups;
    let p = recycled.dimension();
    let schedule = ChainSchedule {
        seed,
        run: "postre-reference-horseshoe".into(),
        warmup,
        draws: samples_per_chain,
    };
    let starts: Vec<Vec<f64>> = (0..chains)
        .map(|chain| {
            let mut rng =
                KeyedRng::new(seed, Some("postre-reference"), chain, "horseshoe", "start");
            let mut q: Vec<f64> = (0..p).map(|_| 0.1 * rng.sample_standard_normal()).collect();
            q.push(math::ln(global_scale) + 0.1 * rng.sample_standard_normal());
            q.extend((0..groups).map(|_| 0.1 * rng.sample_standard_normal()));
            q
        })
        .collect();
    let runs = run_chains(&potential, nuts, &schedule, &starts, threads)?;
    let mut sampled = Vec::new();
    let mut per_coefficient: Vec<Vec<Vec<f64>>> = vec![Vec::new(); p];
    let mut divergences = 0;
    for run in &runs {
        divergences += run.sampling.divergences;
        let betas: Vec<Vec<f64>> = run
            .draws
            .iter()
            .map(|t| potential.coefficients(&t.q).0)
            .collect();
        for k in 0..p {
            per_coefficient[k].push(betas.iter().map(|b| b[k]).collect());
        }
        sampled.extend(betas);
    }
    // The chains' own diagnostics are read on every retained draw (the chains ran on the
    // continuation under draw certification); the reference is the draws inside support.
    let total_retained = sampled.len();
    let (sampled, outside): (Vec<Vec<f64>>, Vec<Vec<f64>>) = match certification {
        SupportCertification::Trajectory => (sampled, Vec::new()),
        SupportCertification::Draws => sampled
            .into_iter()
            .partition(|beta| recycled.support_at(beta).is_none()),
    };
    let inside_fraction = sampled.len() as f64 / total_retained.max(1) as f64;
    let n = sampled.len().max(1) as f64;
    let point: Vec<f64> = (0..p)
        .map(|k| sampled.iter().map(|b| b[k]).sum::<f64>() / n)
        .collect();
    let diagnostics: Vec<CoefficientDiagnostics> = (0..p)
        .map(|k| {
            let all: Vec<f64> = sampled.iter().map(|b| b[k]).collect();
            let sd = (all.iter().map(|v| (v - point[k]).powi(2)).sum::<f64>() / (n - 1.0).max(1.0))
                .sqrt();
            CoefficientDiagnostics {
                label: labels[k].clone(),
                mean: point[k],
                sd,
                r_hat: rank_normalized_r_hat(&per_coefficient[k]),
                ess_bulk: ess_bulk(&per_coefficient[k]),
                ess_tail: ess_tail(&per_coefficient[k]),
            }
        })
        .collect();
    let mut unqualified = Vec::new();
    if divergences > 0 {
        unqualified.push(format!(
            "{divergences} divergent transition(s) after warm-up"
        ));
    }
    if sampled.is_empty() {
        unqualified.push("no retained draw is inside support".into());
    }
    for d in &diagnostics {
        if d.r_hat.is_none_or(|r| r > 1.01) {
            unqualified.push(format!("{}: R-hat {:?} above 1.01", d.label, d.r_hat));
        }
        // The draws inside support are a thinning of the chain by rejection: their effective
        // size is the chain's times the fraction kept.
        let short = |e: Option<f64>| e.is_none_or(|e| e * inside_fraction < 100.0);
        if short(d.ess_bulk) || short(d.ess_tail) {
            unqualified.push(format!(
                "{}: bulk or tail ESS of the draws inside support below 100",
                d.label
            ));
        }
    }
    let surrogate_part = recycled.evaluate(&point).ok().map(|e| e.value);
    let (trajectory_support_exits, exit_coefficients) =
        canonical_exits(std::mem::take(&mut *potential.exits.lock().expect("exits")));
    let draws_out_of_support = outside.len();
    let (support_exits, trajectory_exits) = match certification {
        SupportCertification::Trajectory => (trajectory_support_exits, None),
        SupportCertification::Draws => (
            draws_out_of_support,
            Some(
                potential
                    .continued
                    .load(std::sync::atomic::Ordering::Relaxed),
            ),
        ),
    };
    // The projection reads `draws` of the retained draws, evenly spaced.
    let total = sampled.len();
    let sampled: Vec<Vec<f64>> = if draws == 0 || total <= draws {
        sampled
    } else {
        (0..draws)
            .map(|k| sampled[k * total / draws].clone())
            .collect()
    };
    Ok(Reference {
        objective: RECYCLED_POSTERIOR_HORSESHOE.into(),
        labels,
        point,
        point_kind: "posterior_mean".into(),
        surrogate_part,
        prior_part: None,
        draws: sampled,
        draws_out_of_support,
        draws_outside: canonical_exits(outside).1,
        trajectory_exits,
        support_exits,
        exit_coefficients,
        starts: Vec::new(),
        modes: Vec::new(),
        diagnostics,
        divergences: Some(divergences),
        qualified: unqualified.is_empty(),
        unqualified_because: unqualified,
        note: NOTE.into(),
        coefficient_scale,
    })
}

/// Fits the reference on `recycled` (the full structure).
pub fn fit_reference(
    recycled: &Recycled<'_>,
    labels: Vec<String>,
    request: &ReferenceRequest,
    threads: Option<usize>,
) -> Result<Reference> {
    if recycled.dimension() == 0 {
        return Err(MantraError::Validation(
            "the dictionary has no coefficient to fit".into(),
        ));
    }
    match &request.arm {
        ReferenceArm::GaussianMap {
            scale,
            starts,
            max_iterations,
        } => gaussian_map(
            recycled,
            labels,
            *scale,
            *starts,
            *max_iterations,
            request.seed,
            request.draws,
            request.coefficient_scale,
            threads,
        ),
        ReferenceArm::Horseshoe {
            global_scale,
            slab_scale,
            chains,
            warmup,
            samples_per_chain,
            nuts,
            support,
        } => horseshoe(
            recycled,
            labels,
            *global_scale,
            *slab_scale,
            *chains,
            *warmup,
            *samples_per_chain,
            nuts,
            *support,
            request.seed,
            request.draws,
            request.coefficient_scale,
            threads,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_half_cauchy_log_density_derivative_is_its_derivative() {
        for (u, s) in [(-1.3, 0.5), (0.2, 1.0), (2.0, 0.1)] {
            let h = 1e-6;
            let fd = (log_half_cauchy_of_log(u + h, s).0 - log_half_cauchy_of_log(u - h, s).0)
                / (2.0 * h);
            assert!((fd - log_half_cauchy_of_log(u, s).1).abs() < 1e-7);
        }
    }
}
