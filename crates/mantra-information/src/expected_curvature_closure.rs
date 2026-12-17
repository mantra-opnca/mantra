//! Exact gradient and observed Hessian of the `LaplaceExpectedCurvatureContinuous` population
//! objective (issue #222, `docs/lower-laplace.md`).
//!
//! In the basis that moves with Omega's chart, `eta = B(c) w` (issue #278, `moving_basis`), a
//! subject's term is
//!
//! ```text
//! NLL = f(theta, B w) + 1/2 w'w + psi,   psi = 1/2 ln|M|,
//! M   = I + sum_j w_j(p_j) G_j G_j^T,   p_j(theta, c, w) = f_j(theta, B(c) w),   G_j = d p_j / d w
//! ```
//!
//! at the mode `w_hat` of the exact conditional objective (`B^T F B` is `L^T F L` held where the
//! chart is; the `1/2 ln|Omega|` of the prior and of `ln|H_E|` cancel as in the Laplace term). The
//! first part is the profiled conditional objective, whose gradient and Hessian are the shared
//! Laplace closure's (`conditional_closure_in`, the envelope theorem and the implicit function
//! theorem). Only `psi` is new. With `S = d w_hat / d x` and `D` the total derivative along the
//! mode path,
//!
//! ```text
//! D_a psi    = psi_a + psi_w S_a
//! D_ab psi   = psi_ab + psi_aw S_b + psi_bw S_a + S_a' psi_ww S_b + psi_w d2w_ab
//! psi_x      = 1/2 tr(M^-1 M_x),   psi_xy = 1/2 [tr(M^-1 M_xy) - tr(M^-1 M_x M^-1 M_y)]
//! ```
//!
//! `M`'s partials need `G_j`'s, which are one derivative order above the predictions: the
//! gradient reads second-order prediction jets, the Hessian third-order ones and the mode's second
//! derivative `d2w` (third-order jets of the conditional objective, shared with the Laplace
//! closure's `mode_second_derivative`). That is one order below the exact Laplace closure's.
//! Each prediction jet goes through the same `MovingBasis::compose` the conditional objective's
//! does; the Fisher weight is a closed-form function of the prediction and the residual scales,
//! differentiated here to second order in both.
//!
//! Cost: the gradient takes the observation term's value from the shared closure and one
//! second-order pass for the records, never a third-order one. The Hessian takes one third-order
//! kernel pass, graded `Hessian`, whose records give both `M`'s partials and the conditional
//! objective's jet for `d2w` (`mantra_engine::conditional_nll_joint_third_order_with_records`);
//! before, it simulated the subject at third order twice.

// Dense index algebra over the small local coordinate set and the random-effect index.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{PredictionRecordState, SubjectModeCache};
use mantra_exec::reduce::Accumulator;
use mantra_model::{
    cholesky, ExecutableModelPlan, GradingPolicy, HigherOrderDual,
    MarginalApproximationDeclaration, ResidualError, RuntimePolicy,
};
use mantra_types::{math, MantraError, Result, SubjectId};

use crate::agq_closure::PopulationAgqGradient;
use crate::population_conditional_nll_closure::{
    laplace_at_mode, mode_second_derivative, theta_parameter_names, JetLayout,
    OmegaPrecomputedDerivatives, PopulationGradientDecomposition, PopulationGradientKind,
    PopulationGradientVector, SubjectGradientContribution,
};
use crate::{
    factorization_status, InformationKind, InformationMatrix, SubjectInformationContribution,
};

const ENTRY: &str = "population_expected_curvature_nll_closure_cached";

/// A second-order jet over three scalar inputs: the prediction and up to two residual scales.
#[derive(Debug, Clone, Copy)]
struct Small {
    v: f64,
    g: [f64; 3],
    h: [[f64; 3]; 3],
}

impl Small {
    fn constant(v: f64) -> Self {
        Self {
            v,
            g: [0.0; 3],
            h: [[0.0; 3]; 3],
        }
    }

    fn variable(v: f64, index: usize) -> Self {
        let mut out = Self::constant(v);
        out.g[index] = 1.0;
        out
    }

    /// `phi(self)` from `phi`, `phi'` and `phi''` at `self.v`.
    fn unary(self, f0: f64, f1: f64, f2: f64) -> Self {
        let mut out = Self::constant(f0);
        for i in 0..3 {
            out.g[i] = f1 * self.g[i];
            for j in 0..3 {
                out.h[i][j] = f2 * self.g[i] * self.g[j] + f1 * self.h[i][j];
            }
        }
        out
    }

    fn add(self, o: Self) -> Self {
        let mut out = Self::constant(self.v + o.v);
        for i in 0..3 {
            out.g[i] = self.g[i] + o.g[i];
            for j in 0..3 {
                out.h[i][j] = self.h[i][j] + o.h[i][j];
            }
        }
        out
    }

    fn mul(self, o: Self) -> Self {
        let mut out = Self::constant(self.v * o.v);
        for i in 0..3 {
            out.g[i] = self.g[i] * o.v + self.v * o.g[i];
            for j in 0..3 {
                out.h[i][j] = self.h[i][j] * o.v
                    + self.g[i] * o.g[j]
                    + o.g[i] * self.g[j]
                    + self.v * o.h[i][j];
            }
        }
        out
    }

    fn scale(self, c: f64) -> Self {
        self.mul(Self::constant(c))
    }

    fn recip(self) -> Self {
        let x = self.v;
        self.unary(1.0 / x, -1.0 / (x * x), 2.0 / (x * x * x))
    }

    fn square(self) -> Self {
        self.mul(self)
    }

    fn ln(self) -> Self {
        let x = self.v;
        self.unary(math::ln(x), 1.0 / x, -1.0 / (x * x))
    }

    fn exp(self) -> Self {
        let e = math::exp(self.v);
        self.unary(e, e, e)
    }
}

/// `w = 1/V + 1/2 (V_f/V)^2` (`1/(sigma f)^2` for a log-normal record) as a jet in
/// `(f, scale_0, scale_1)`: the formulas of `ResidualError::fisher_weight_for_record`, written
/// with the scales variable. `None` where the record has no weight (a variance that is not
/// positive, a log-normal prediction that is not).
fn weight_jet(residual: &ResidualError, f: f64) -> Option<Small> {
    let x = Small::variable(f, 0);
    let s = |i: usize| Small::variable(residual.scale_value(i), i + 1);
    let sign = f.signum();
    let magnitude = |x: Small| x.scale(sign);
    let from_variance = |v: Small, slope: Small| {
        if !(v.v.is_finite() && v.v > 0.0) {
            return None;
        }
        let ratio = slope.mul(v.recip());
        Some(v.recip().add(ratio.square().scale(0.5)))
    };
    match residual {
        ResidualError::Additive { .. } => from_variance(s(0).square(), Small::constant(0.0)),
        ResidualError::Proportional { .. } => {
            let s0 = s(0);
            from_variance(s0.mul(x).square(), s0.square().mul(x).scale(2.0))
        }
        ResidualError::Combined { .. } => {
            let (a, p) = (s(0), s(1));
            from_variance(
                a.square().add(p.mul(x).square()),
                p.square().mul(x).scale(2.0),
            )
        }
        ResidualError::Power { .. } => {
            if f == 0.0 {
                return None;
            }
            let (p, k) = (s(0), s(1));
            let ln_abs = magnitude(x).ln();
            // |f|^k and |f|^(2k-1) sign(f), through exp(k ln|f|).
            let power = k.mul(ln_abs).exp();
            let variance = p.mul(power).square();
            let slope = k
                .scale(2.0)
                .mul(p.square())
                .mul(k.scale(2.0).add(Small::constant(-1.0)).mul(ln_abs).exp())
                .scale(sign);
            from_variance(variance, slope)
        }
        ResidualError::CombinedSd { .. } => {
            let (a, p) = (s(0), s(1));
            let sd = a.add(p.mul(magnitude(x)));
            from_variance(sd.square(), sd.mul(p).scale(2.0 * sign))
        }
        ResidualError::LogNormal { .. } => {
            if !(f > 0.0 && f.is_finite()) {
                return None;
            }
            Some(s(0).mul(x).square().recip())
        }
        ResidualError::Custom(_) => None,
    }
}

/// A second-order jet over the closure's local coordinates `[theta (free fixed, free residual,
/// Omega chart); w]`.
#[derive(Debug, Clone)]
struct Local {
    v: f64,
    g: Vec<f64>,
    h: Vec<Vec<f64>>,
}

impl Local {
    fn constant(v: f64, d: usize) -> Self {
        Self {
            v,
            g: vec![0.0; d],
            h: vec![vec![0.0; d]; d],
        }
    }

    fn mul(&self, o: &Self) -> Self {
        let d = self.g.len();
        let mut out = Self::constant(self.v * o.v, d);
        for i in 0..d {
            out.g[i] = self.g[i] * o.v + self.v * o.g[i];
            for j in 0..d {
                out.h[i][j] = self.h[i][j] * o.v
                    + self.g[i] * o.g[j]
                    + o.g[i] * self.g[j]
                    + self.v * o.h[i][j];
            }
        }
        out
    }

    fn add_assign(&mut self, o: &Self) {
        self.v += o.v;
        for i in 0..self.g.len() {
            self.g[i] += o.g[i];
            for j in 0..self.g.len() {
                self.h[i][j] += o.h[i][j];
            }
        }
    }
}

/// The local coordinates' positions in the composed jet.
struct LocalLayout {
    positions: Vec<usize>,
    theta_dim: usize,
}

impl LocalLayout {
    fn dimension(&self) -> usize {
        self.positions.len()
    }

    fn latent(&self, k: usize) -> usize {
        self.theta_dim + k
    }
}

/// One subject's expected-curvature closure.
struct SubjectClosure {
    gradient: Vec<f64>,
    hessian: Option<Vec<Vec<f64>>>,
    marginal_nll: f64,
    converged: bool,
    eta_theta_sensitivity: Vec<Vec<f64>>,
}

/// `p_j`'s jet over the composed coordinates `[fixed; residual; c; w]` at the mode, from the
/// prediction's own over `[fixed; eta]`.
fn composed_prediction(
    source: HigherOrderDual,
    fixed: usize,
    residual: usize,
    basis: &crate::MovingBasis,
    w: &[f64],
    grading: GradingPolicy,
) -> Result<HigherOrderDual> {
    let q = source.d1.len() - fixed;
    let slot_map: Vec<usize> = (0..fixed)
        .chain((0..q).map(|k| fixed + residual + k))
        .collect();
    let embedded = source.embed(&slot_map, fixed + residual + q, fixed + residual);
    basis.compose(&embedded, fixed + residual, w, grading, None)
}

#[allow(clippy::too_many_lines)]
fn subject_closure(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    cache: Option<&SubjectModeCache>,
    with_hessian: bool,
) -> Result<SubjectClosure> {
    let held = laplace_at_mode(model, subject, policy, precomputed, cache, None)?;
    if held.reads_omega_cells() {
        return Err(MantraError::Unsupported(format!(
            "{ENTRY}: a free omega cell read (issue #97) is not folded into the expected-curvature \
             closure (issue #222)"
        )));
    }
    let plan = crate::subject_axis::AtJointPass::plan(&held);
    let base = held.base();
    if !base.converged {
        // The envelope and implicit-function identities this closure stands on hold at a mode.
        return Err(MantraError::Numerical(format!(
            "{ENTRY}: the conditional mode search of {} did not converge",
            subject.subject.0
        )));
    }
    let basis = precomputed.moving_basis()?;
    let w_hat = &base.whitened.z;
    let sensitivity = &base.whitened.sensitivity;
    let fixed = plan.fixed_parameter_ids.len();
    let residual_count = plan.residual_parameter_count();
    let theta_count = fixed + residual_count;
    let jet_layout = JetLayout::moving_basis(plan, basis.coordinates());
    let q = w_hat.len();
    let theta_dim = jet_layout.positions.len();
    let mut positions = jet_layout.positions.clone();
    positions.extend((0..q).map(|k| jet_layout.latent_offset + k));
    let local = LocalLayout {
        positions,
        theta_dim,
    };
    let d = local.dimension();
    let solver = policy.generic_ode_solver;
    let order: u8 = if with_hessian { 3 } else { 2 };
    let grading = if with_hessian {
        GradingPolicy::Hessian
    } else {
        GradingPolicy::Dense
    };

    // The observation term at the mode: its value is the shared closure's (the conditional
    // objective less the prior), so the gradient takes no third-order pass. With the Hessian, its
    // third-order jet for `d2w` is composed from the same records' jets the curvature reads, from
    // one kernel pass where the plan's pass is the model's own.
    let observation_value =
        base.whitened.blocks.conditional_nll - 0.5 * w_hat.iter().map(|v| v * v).sum::<f64>();
    let (d2w, third_order) = if with_hessian {
        let (raw, records) = match mantra_engine::conditional_nll_joint_third_order_with_records(
            plan,
            subject,
            &base.eta_hat,
            solver,
        )? {
            Some(pair) => pair,
            None => (
                mantra_engine::conditional_nll_joint_derivatives(
                    plan,
                    subject,
                    &base.eta_hat,
                    3,
                    GradingPolicy::Hessian,
                    solver,
                )?,
                mantra_engine::simulate_subject_with_joint_third_order_sensitivities(
                    plan,
                    subject,
                    &base.eta_hat,
                    GradingPolicy::Hessian,
                    solver,
                )?,
            ),
        };
        let composed = basis.compose(&raw, theta_count, w_hat, GradingPolicy::Hessian, None)?;
        let d2w = mode_second_derivative(
            &jet_layout,
            None,
            &composed,
            w_hat,
            sensitivity,
            &base.whitened.h_lower,
        )?;
        (Some(d2w), Some(records))
    } else {
        (None, None)
    };

    // Each observed record's prediction jet in the moving basis.
    let records: Vec<(mantra_engine::Prediction, HigherOrderDual)> = match third_order {
        Some(records) => records
            .into_iter()
            .map(|r| (r.prediction, r.dual))
            .collect(),
        None => mantra_engine::simulate_subject_with_joint_second_order_sensitivities(
            plan,
            subject,
            &base.eta_hat,
            solver,
        )?
        .into_iter()
        .map(|r| {
            let n = r.gradient.len();
            let mut jet = HigherOrderDual::constant_through_order_graded(
                r.prediction.prediction,
                n,
                2,
                fixed,
                GradingPolicy::Dense,
            );
            jet.d1.copy_from_slice(&r.gradient);
            for (i, row) in r.hessian.iter().enumerate() {
                jet.d2[i].copy_from_slice(row);
            }
            (r.prediction, jet)
        })
        .collect(),
    };
    debug_assert!(records.iter().all(|(_, jet)| jet.max_order >= order));

    // M = I + sum_j w_j G_j G_j^T as local jets.
    let free_residual = plan.free_residual_indices();
    let chart = plan.residual_chart_derivatives();
    let fold = plan.residual_fold();
    let mut m: Vec<Vec<Local>> = (0..q)
        .map(|k| {
            (0..q)
                .map(|l| Local::constant(if k == l { 1.0 } else { 0.0 }, d))
                .collect()
        })
        .collect();
    for (prediction, source) in records {
        match prediction.record_state {
            PredictionRecordState::Missing | PredictionRecordState::Excluded => continue,
            PredictionRecordState::Observed => {}
            PredictionRecordState::Censored | PredictionRecordState::Aggregate => {
                return Err(MantraError::Unsupported(format!(
                    "{ENTRY}: row {} of {} is not an observed record; the expected-information \
                     curvature is declared for observed records only (issue #222)",
                    prediction.source_row, subject.subject.0
                )));
            }
        }
        let jet = composed_prediction(source, fixed, residual_count, basis, w_hat, grading)?;
        let at = |i: usize| local.positions[i];
        // The prediction and its latent gradient G as local jets.
        let mut p = Local::constant(jet.value, d);
        for i in 0..d {
            p.g[i] = jet.d1[at(i)];
            for j in 0..d {
                p.h[i][j] = jet.d2[at(i)][at(j)];
            }
        }
        let g: Vec<Local> = (0..q)
            .map(|k| {
                let lk = at(local.latent(k));
                let mut out = Local::constant(jet.d1[lk], d);
                for i in 0..d {
                    out.g[i] = jet.d2[lk][at(i)];
                    if with_hessian {
                        for j in 0..d {
                            out.h[i][j] = jet.d3[[lk, at(i), at(j)]];
                        }
                    }
                }
                out
            })
            .collect();
        // The weight as a local jet, through the prediction and the endpoint's free scales.
        let endpoint = &plan.endpoints[prediction.endpoint];
        let residual = &endpoint.residual;
        let small = weight_jet(residual, prediction.prediction).ok_or_else(|| {
            MantraError::Numerical(format!(
                "{ENTRY}: row {} of {} has prediction {} and no Fisher weight there (issue #222)",
                prediction.source_row, subject.subject.0, prediction.prediction
            ))
        })?;
        let mut inputs: Vec<Local> = vec![p];
        for scale in 0..2 {
            let full = endpoint.residual_range.start + scale;
            let mut s = Local::constant(0.0, d);
            if endpoint.residual_range.contains(&full) {
                s.v = residual.scale_value(scale);
                let base = plan.free_fixed_indices().len();
                if let Some((_, terms)) = fold.entries.iter().find(|(slot, _)| *slot == full) {
                    // A residual relation's dependent (issue #98): `l_B = sum lambda_k(c_k)`, so
                    // its scale's local jet is the chart's through each free term's lambda.
                    let free_terms: Vec<(usize, f64, f64)> = terms
                        .iter()
                        .filter_map(|&(k, d1, d2)| {
                            free_residual
                                .iter()
                                .position(|&ri| ri == k)
                                .map(|ordinal| (base + ordinal, d1, d2))
                        })
                        .collect();
                    for &(i, d1, d2) in &free_terms {
                        s.g[i] += chart[full].0 * d1;
                        s.h[i][i] += chart[full].0 * d2;
                        for &(j, e1, _) in &free_terms {
                            s.h[i][j] += chart[full].1 * d1 * e1;
                        }
                    }
                } else if let Some(ordinal) = free_residual.iter().position(|&ri| ri == full) {
                    let i = base + ordinal;
                    s.g[i] = chart[full].0;
                    s.h[i][i] = chart[full].1;
                }
            }
            inputs.push(s);
        }
        let mut weight = Local::constant(small.v, d);
        for i in 0..d {
            weight.g[i] = (0..3).map(|u| small.g[u] * inputs[u].g[i]).sum();
            for j in 0..d {
                let mut value = 0.0;
                for u in 0..3 {
                    value += small.g[u] * inputs[u].h[i][j];
                    for v in 0..3 {
                        value += small.h[u][v] * inputs[u].g[i] * inputs[v].g[j];
                    }
                }
                weight.h[i][j] = value;
            }
        }
        for k in 0..q {
            let wg = weight.mul(&g[k]);
            for l in 0..=k {
                let term = wg.mul(&g[l]);
                m[k][l].add_assign(&term);
                if k != l {
                    m[l][k].add_assign(&term);
                }
            }
        }
    }

    // psi = 1/2 ln|M| and its local partials.
    let values: Vec<Vec<f64>> = m
        .iter()
        .map(|row| row.iter().map(|e| e.v).collect())
        .collect();
    let lower = cholesky(&values)?;
    let psi = (0..q).map(|i| math::ln(lower[i][i])).sum::<f64>();
    let inverse = mantra_engine::prior_whitening::inverse_from_cholesky(&lower)?;
    // X_i = M^-1 M_i.
    let x: Vec<Vec<Vec<f64>>> = (0..d)
        .map(|i| {
            (0..q)
                .map(|r| {
                    (0..q)
                        .map(|c| (0..q).map(|t| inverse[r][t] * m[t][c].g[i]).sum())
                        .collect()
                })
                .collect()
        })
        .collect();
    let trace = |a: &[Vec<f64>]| (0..q).map(|i| a[i][i]).sum::<f64>();
    let psi_g: Vec<f64> = (0..d).map(|i| 0.5 * trace(&x[i])).collect();

    let latent = |k: usize| local.latent(k);
    let mut gradient = base.gradient.clone();
    for a in 0..theta_dim {
        gradient[a] += psi_g[a]
            + (0..q)
                .map(|k| psi_g[latent(k)] * sensitivity[k][a])
                .sum::<f64>();
    }
    let hessian = match &d2w {
        None => None,
        Some(d2w) => {
            let psi_h = |i: usize, j: usize| -> f64 {
                let mut value = 0.0;
                for r in 0..q {
                    for c in 0..q {
                        value += inverse[r][c] * m[c][r].h[i][j] - x[i][r][c] * x[j][c][r];
                    }
                }
                0.5 * value
            };
            let mut hessian = base.hessian.clone();
            for a in 0..theta_dim {
                for b in 0..=a {
                    let mut value = psi_h(a, b);
                    for k in 0..q {
                        value += psi_h(a, latent(k)) * sensitivity[k][b]
                            + psi_h(b, latent(k)) * sensitivity[k][a]
                            + psi_g[latent(k)] * d2w[a][b][k];
                        for l in 0..q {
                            value +=
                                psi_h(latent(k), latent(l)) * sensitivity[k][a] * sensitivity[l][b];
                        }
                    }
                    hessian[a][b] += value;
                    if a != b {
                        hessian[b][a] += value;
                    }
                }
            }
            for a in 0..theta_dim {
                for b in (a + 1)..theta_dim {
                    let averaged = 0.5 * (hessian[a][b] + hessian[b][a]);
                    hessian[a][b] = averaged;
                    hessian[b][a] = averaged;
                }
            }
            Some(hessian)
        }
    };
    let latent_norm: f64 = w_hat.iter().map(|v| v * v).sum();
    Ok(SubjectClosure {
        gradient,
        hessian,
        // The prior's `q/2 ln 2 pi` and `1/2 ln|Omega|` cancel the Laplace term's (module doc).
        marginal_nll: observation_value + 0.5 * latent_norm + psi,
        converged: base.converged,
        eta_theta_sensitivity: base.eta_theta_sensitivity.clone(),
    })
}

/// Exact gradient (and, with `with_hessian`, observed negative Hessian) of the population
/// `LaplaceExpectedCurvatureContinuous` objective over the closures' `[fixed; residual;
/// omega_log_cholesky]` layout. The result has the shape of the adaptive closure's
/// ([`PopulationAgqGradient`]), labelled with this objective's own kinds.
pub fn population_expected_curvature_nll_closure_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
    with_hessian: bool,
) -> Result<PopulationAgqGradient> {
    mantra_engine::expected_curvature::reject_expected_curvature_scope(model, policy, ENTRY)?;
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let mut declaration =
        MarginalApproximationDeclaration::for_expected_curvature(model.eta_dimension());
    let mut ordered: Vec<&SubjectEvents> = population.subjects.iter().collect();
    ordered.sort_by(|a, b| a.subject.cmp(&b.subject));
    if ordered.is_empty() {
        return Err(MantraError::Validation(
            "population contains zero subjects".into(),
        ));
    }
    let run = || -> Vec<(SubjectId, Result<SubjectClosure>)> {
        mantra_exec::map(mantra_exec::Axis::Subject, &ordered, |subject| {
            (
                subject.subject.clone(),
                subject_closure(model, subject, policy, &precomputed, cache, with_hessian),
            )
        })
    };
    let results = mantra_engine::prepared::region(&population.subjects, policy.num_threads, run)?;
    let total = results.len();
    let (successes, failed) = crate::subject_axis::settle(
        results,
        policy,
        "expected-curvature Laplace closure",
        total,
        |id, error| {
            MantraError::Numerical(format!(
                "subject {} failed during the expected-curvature Laplace closure: {error}",
                id.0
            ))
        },
    )?;
    declaration.failed_subjects = failed.iter().map(|id| id.0.clone()).collect();
    let order = policy.execution.reduction();
    let mut values = Accumulator::vector(order, theta_dim);
    let mut hessian_values = Accumulator::matrix(order, theta_dim, theta_dim);
    let mut objective = Accumulator::scalar(order);
    let mut subjects = Vec::with_capacity(successes.len());
    let mut hessian_subjects = Vec::new();
    let mut sensitivities = BTreeMap::new();
    let mut unconverged_subjects = Vec::new();
    for (id, closure) in successes {
        values.add(&closure.gradient);
        objective.add(&closure.marginal_nll);
        if !closure.converged {
            unconverged_subjects.push(id.clone());
        }
        if let Some(hessian) = &closure.hessian {
            hessian_values.add(hessian);
            hessian_subjects.push(SubjectInformationContribution {
                subject: id.clone(),
                values: hessian.clone(),
                damping: 0.0,
            });
        }
        subjects.push(SubjectGradientContribution {
            subject: id.clone(),
            values: closure.gradient,
        });
        sensitivities.insert(id, closure.eta_theta_sensitivity);
    }
    let (values, hessian_values, objective) =
        (values.finish(), hessian_values.finish(), objective.finish());
    let chart =
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega)".to_string();
    let treatment = "LaplaceExpectedCurvatureContinuous: the one-node Laplace term at the exact \
        conditional mode with the expected-information curvature Omega^-1 + sum_j w_j g_j g_j^T; \
        the profiled conditional objective differentiated by the envelope and implicit-function \
        theorems, the curvature term through second- (gradient) and third-order (Hessian) \
        prediction jets in the basis that moves with Omega's chart, and the mode's own first and \
        second derivatives (issue #222) - no finite differencing"
        .to_string();
    let censoring_treatment =
        "censored and aggregate records fail their subject (the curvature is declared for \
         observed records)"
            .to_string();
    let missing_treatment = "excluded from the likelihood".to_string();
    let hessian = with_hessian.then(|| crate::SubjectLevelInformation {
        information: InformationMatrix {
            kind: InformationKind::PopulationExpectedCurvatureNllObservedHessian,
            parameters: names.clone(),
            chart: chart.clone(),
            expectation: "none - exact total second derivative (observed curvature) of the \
                LaplaceExpectedCurvatureContinuous population objective at the realized data and \
                current theta; not an expected information"
                .to_string(),
            random_effect_treatment: treatment.clone(),
            observation_model: crate::observation_model_label(model),
            censoring_treatment: censoring_treatment.clone(),
            missing_treatment: missing_treatment.clone(),
            regularization: 0.0,
            factorization_status: factorization_status(&hessian_values),
            values: hessian_values,
        },
        subjects: hessian_subjects,
        failed_subjects: failed.clone(),
    });
    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationExpectedCurvatureNllGradient,
            parameters: names,
            chart,
            expectation: "none - exact total derivative of the LaplaceExpectedCurvatureContinuous \
                population objective at the realized data and current theta"
                .to_string(),
            random_effect_treatment: treatment,
            observation_model: crate::observation_model_label(model),
            censoring_treatment,
            missing_treatment,
            values,
        },
        subjects,
    };
    Ok(PopulationAgqGradient {
        gradient,
        hessian,
        objective,
        declaration,
        sensitivities,
        unconverged_subjects,
        failed_subjects: failed,
    })
}
