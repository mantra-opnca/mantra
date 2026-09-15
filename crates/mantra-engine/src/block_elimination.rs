//! `block_elimination`: the fourth Stage 2 occasion-level latent-treatment strategy for issue #52
//! (inter-occasion variability).
//!
//! **Washout truncation.** At each occasion switch, the second-order sensitivity pass
//! (`crate::occasion_execution::occasion_aware_second_order_pass` with
//! `DerivativeScope::Truncated { lookahead: 0 }`)
//! drops the carried-over state's derivatives with respect to the outgoing group's kappa, and runs
//! every dual at local width `q + r` instead of the full `q + r·K`. Each prediction then depends on
//! eta and *its own* group's kappa only. That is exact when the earlier occasion has washed out by
//! the switch. Otherwise it is an approximation, and `dropped_carry_over_sensitivity` reports the
//! first-order sensitivity discarded at every switch. Only derivatives are truncated: prediction
//! *values* still carry the full state. The truncated gradient is therefore not the gradient of
//! any scalar objective. The search solves it as an estimating equation — each group's kappa is
//! stationary for the likelihood terms of its own occasion (plus the prior), ignoring its effect
//! on later occasions through carry-over — with a gradient-norm merit function, and the Laplace
//! value pairs the exact conditional NLL at that point with the truncated Hessian's `logdet`.
//!
//! **Arrow elimination.** With that truncation the conditional-mode Hessian is exactly
//! arrow-shaped: an eta block `A`, one eta–kappa coupling block `B_g` and one kappa block `D_g` per
//! group, and no kappa–kappa coupling across groups (the prior `Ω ⊕ (I_K ⊗ Π)` has none either).
//! The Newton step and `logdet` then come from a Schur complement `S = A − Σ_g B_g D_g⁻¹ B_gᵀ`, with
//! `logdet H = logdet S + Σ_g logdet D_g`: `K` solves of size `r` plus one of size `q`, rather than
//! one dense solve of size `q + r·K`.
//!
//! The dominant saving is the dual width (the second-order propagation cost scales with its
//! square), which no longer grows with `K`.

use mantra_data::SubjectEvents;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::latent_prior::LatentPrior;
use crate::occasion_execution::{
    laplace_nll_from, newton_mode_search, occasion_aware_second_order_pass, LineSearchMerit,
    ModeLinearAlgebra, SearchTermination,
};
use crate::occasions::SubjectOccasionSchedule;
use crate::ode::DerivativeScope;
use crate::{
    logdet_from_cholesky, record_nll_derivatives, solve_cholesky, PredictionRecordState,
    SubjectModeCarrier,
};

/// The `block_elimination` strategy's outcome for one subject (issue #52 Stage 2).
#[derive(Debug, Clone)]
pub struct BlockEliminationResult {
    pub mode: Vec<f64>,
    /// Exact conditional NLL at `mode` (values are never truncated, only derivatives).
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    pub iterations: usize,
    pub converged: bool,
    /// Why the search stopped; a gradient-norm search can also stop on an exhausted line search.
    pub termination: SearchTermination,
    /// Norm of the *truncated* gradient at `mode` (the convergence criterion).
    pub gradient_norm: f64,
    /// `q + r`: the dual width every sensitivity propagated at.
    pub sensitivity_width: usize,
    /// `q + r·K`.
    pub full_latent_dimension: usize,
    /// Per occasion switch, at `mode`: the largest carried-state gradient norm with respect to the
    /// outgoing group's kappa that the truncation discarded (state units). All zero means the
    /// truncation was exact for this subject.
    pub dropped_carry_over_sensitivity: Vec<f64>,
    /// The same per switch, but each compartment's dropped norm divided by that compartment's peak
    /// `|state|` over the subject: unitless, and zero under washout (`crate::ode::CarryOverTracker`).
    pub normalized_dropped_carry_over_sensitivity: Vec<f64>,
}

/// What a washout-truncated pass reports besides its carrier (issue #52 Stage 2).
#[derive(Debug, Clone)]
pub(crate) struct WashoutDiagnostics {
    pub dropped_carry_over_sensitivity: Vec<f64>,
    pub normalized_dropped_carry_over_sensitivity: Vec<f64>,
    /// Data-only Fisher information diagonal, full latent width, from the *truncated*
    /// sensitivities: each kappa coordinate counts only its own occasion's records, so a group
    /// with no included records of its own has exactly zero here even when it reaches later
    /// records through carry-over.
    pub data_information_diagonal: Vec<f64>,
}

/// Conditional NLL, truncated gradient, and exactly arrow-shaped truncated Hessian over the full
/// latent vector, plus the pass's [`WashoutDiagnostics`]: [`truncated_carrier`] at lookahead 0.
pub(crate) fn washout_truncated_carrier(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(SubjectModeCarrier, WashoutDiagnostics)> {
    truncated_carrier(model, subject, schedule, latent, generic_ode_solver, 0)
}

/// Conditional NLL, gradient, and Hessian over the full latent vector from a truncated pass
/// (`DerivativeScope::Truncated { lookahead }`), plus that pass's diagnostics. Each record's local
/// slots map to global indices through its live segments; a pooled group appearing in two live
/// segments accumulates both, which is the chain rule for a shared coordinate. At lookahead 0 the
/// Hessian is arrow-shaped; at lookahead 1, for groups that never recur, it is block-tridiagonal
/// in the kappa blocks with an eta border.
pub(crate) fn truncated_carrier(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    lookahead: usize,
) -> Result<(SubjectModeCarrier, WashoutDiagnostics)> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let n = latent.len();
    let pass = occasion_aware_second_order_pass(
        model,
        subject,
        schedule,
        latent,
        generic_ode_solver,
        DerivativeScope::Truncated { lookahead },
    )?;
    let mut observation_nll = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    let mut data_information_diagonal = vec![0.0; n];
    let mut predictions = Vec::with_capacity(pass.records.len());
    for record in &pass.records {
        predictions.push(record.prediction.clone());
        let slots: Vec<(usize, usize)> = record
            .global_slots(q, r)
            .into_iter()
            .enumerate()
            .filter_map(|(local, global)| global.map(|global| (local, global)))
            .collect();
        if !matches!(
            record.prediction.record_state,
            PredictionRecordState::Missing | PredictionRecordState::Excluded
        ) {
            let weight = model.residual.fisher_weight(record.prediction.prediction);
            // A coordinate's sensitivity is the sum over every live slot it owns.
            let mut merged: Vec<(usize, f64)> = Vec::with_capacity(slots.len());
            for &(local, global) in &slots {
                let g = record.dual.gradient[local];
                match merged.iter_mut().find(|(index, _)| *index == global) {
                    Some((_, total)) => *total += g,
                    None => merged.push((global, g)),
                }
            }
            for (slot, g) in merged {
                data_information_diagonal[slot] += weight * g * g;
            }
        }
        let Some((record_nll, d1, d2)) =
            record_nll_derivatives(&record.prediction, &model.residual)?
        else {
            continue;
        };
        observation_nll += record_nll;
        for &(i, si) in &slots {
            gradient[si] += d1 * record.dual.gradient[i];
            for &(j, sj) in &slots {
                hessian[si][sj] += d2 * record.dual.gradient[i] * record.dual.gradient[j]
                    + d1 * record.dual.hessian[i][j];
            }
        }
    }
    let prior = LatentPrior::new(model, schedule.group_count())?;
    let prior_nll = prior.nll(latent)?;
    for (g, p) in gradient.iter_mut().zip(prior.gradient(latent)?) {
        *g += p;
    }
    prior.hessian_add_into(&mut hessian)?;
    Ok((
        SubjectModeCarrier {
            conditional_nll: observation_nll + prior_nll,
            gradient,
            hessian,
            predictions,
        },
        WashoutDiagnostics {
            dropped_carry_over_sensitivity: pass.dropped_carry_over_sensitivity,
            normalized_dropped_carry_over_sensitivity: pass
                .normalized_dropped_carry_over_sensitivity,
            data_information_diagonal,
        },
    ))
}

/// Schur-complement linear algebra for an arrow-shaped matrix: eta block of size `q` first, then
/// one kappa block per group (sizes `block_sizes`, zero allowed) that couples only to the eta
/// block. Entries coupling two different kappa blocks are never read — callers must supply a
/// matrix where they are zero. Variable sizes let a shrink projection remove some coordinates of
/// a group (issue #52 Stage 2 composition) without losing the arrow shape.
pub(crate) struct ArrowSchur {
    pub q: usize,
    pub block_sizes: Vec<usize>,
}

struct ArrowFactors {
    /// Cholesky factor of each `D_g`.
    d_lower: Vec<Vec<Vec<f64>>>,
    /// `W_g = D_g⁻¹ B_gᵀ`, stored as `q` columns of length `r`.
    w: Vec<Vec<Vec<f64>>>,
    /// Cholesky factor of the Schur complement `S`.
    s_lower: Vec<Vec<f64>>,
}

impl ArrowSchur {
    /// `k` kappa blocks of size `r` each.
    pub(crate) fn uniform(q: usize, r: usize, k: usize) -> Self {
        Self {
            q,
            block_sizes: vec![r; k],
        }
    }

    fn dimension(&self) -> usize {
        self.q + self.block_sizes.iter().sum::<usize>()
    }

    fn block_offset(&self, group: usize) -> usize {
        self.q + self.block_sizes[..group].iter().sum::<usize>()
    }

    /// Factors `matrix + damping·I` blockwise, falling back exactly as
    /// `mantra_model::cholesky_with_damping_floor` does for the whole matrix: no damping first, then
    /// the whole matrix's Gershgorin floor with ×10 backoff. Uniform damping keeps the arrow shape,
    /// and `matrix + λI` is positive definite exactly when every damped `D_g` and the resulting
    /// Schur complement are, so the step and `logdet` equal the dense damped Cholesky's. Damping
    /// each block by its own floor instead would leave a 1×1 indefinite block at `1e-8` and blow the
    /// step up.
    fn factor(&self, matrix: &[Vec<f64>]) -> Result<ArrowFactors> {
        if matrix.len() != self.dimension() {
            return Err(MantraError::Validation(format!(
                "arrow matrix has dimension {}, expected q + Σ block sizes = {}",
                matrix.len(),
                self.dimension()
            )));
        }
        if let Some(factors) = self.factor_damped(matrix, 0.0)? {
            return Ok(factors);
        }
        let lower_bound = matrix
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row[i]
                    - row
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .map(|(_, value)| value.abs())
                        .sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min);
        let mut damping = (-lower_bound).max(0.0) + 1e-8;
        for _ in 0..16 {
            if let Some(factors) = self.factor_damped(matrix, damping)? {
                return Ok(factors);
            }
            damping = (damping * 10.0).max(1e-8);
        }
        Err(MantraError::Numerical(
            "arrow matrix is not positive definite after damping".into(),
        ))
    }

    /// `None` when `matrix + damping·I` is not positive definite.
    fn factor_damped(&self, matrix: &[Vec<f64>], damping: f64) -> Result<Option<ArrowFactors>> {
        let q = self.q;
        let k = self.block_sizes.len();
        let mut s: Vec<Vec<f64>> = (0..q).map(|i| matrix[i][..q].to_vec()).collect();
        for (i, row) in s.iter_mut().enumerate() {
            row[i] += damping;
        }
        let mut d_lower = Vec::with_capacity(k);
        let mut w = Vec::with_capacity(k);
        for group in 0..k {
            let offset = self.block_offset(group);
            let r = self.block_sizes[group];
            if r == 0 {
                // A block screened away entirely: nothing to eliminate.
                d_lower.push(Vec::new());
                w.push(vec![Vec::new(); q]);
                continue;
            }
            let d: Vec<Vec<f64>> = (0..r)
                .map(|a| {
                    let mut row = matrix[offset + a][offset..offset + r].to_vec();
                    row[a] += damping;
                    row
                })
                .collect();
            let Ok(lower) = mantra_model::cholesky(&d) else {
                return Ok(None);
            };
            // Column j of W_g solves D_g x = (column j of B_gᵀ) = row j of B_g.
            let columns: Vec<Vec<f64>> = (0..q)
                .map(|j| solve_cholesky(&lower, &matrix[j][offset..offset + r]))
                .collect::<Result<_>>()?;
            for (i, row) in s.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    let b_i = &matrix[i][offset..offset + r];
                    *cell -= b_i.iter().zip(&columns[j]).map(|(b, x)| b * x).sum::<f64>();
                }
            }
            d_lower.push(lower);
            w.push(columns);
        }
        let s_lower = if q == 0 {
            Vec::new()
        } else {
            match mantra_model::cholesky(&s) {
                Ok(lower) => lower,
                Err(_) => return Ok(None),
            }
        };
        Ok(Some(ArrowFactors {
            d_lower,
            w,
            s_lower,
        }))
    }
}

impl ModeLinearAlgebra for ArrowSchur {
    fn newton_step(&self, hessian: &[Vec<f64>], gradient: &[f64]) -> Result<Vec<f64>> {
        let q = self.q;
        let factors = self.factor(hessian)?;
        let mut rhs_eta = gradient[..q].to_vec();
        let mut y = Vec::with_capacity(self.block_sizes.len());
        for group in 0..self.block_sizes.len() {
            let offset = self.block_offset(group);
            let r = self.block_sizes[group];
            let y_g = solve_cholesky(&factors.d_lower[group], &gradient[offset..offset + r])?;
            for (i, value) in rhs_eta.iter_mut().enumerate() {
                *value -= hessian[i][offset..offset + r]
                    .iter()
                    .zip(&y_g)
                    .map(|(b, x)| b * x)
                    .sum::<f64>();
            }
            y.push(y_g);
        }
        let x_eta = if q == 0 {
            Vec::new()
        } else {
            solve_cholesky(&factors.s_lower, &rhs_eta)?
        };
        let mut step = x_eta.clone();
        for (group, y_g) in y.into_iter().enumerate() {
            for (a, y_a) in y_g.into_iter().enumerate() {
                let correction: f64 = factors.w[group]
                    .iter()
                    .zip(&x_eta)
                    .map(|(column, x)| column[a] * x)
                    .sum();
                step.push(y_a - correction);
            }
        }
        Ok(step)
    }

    fn log_determinant(&self, hessian: &[Vec<f64>]) -> Result<f64> {
        let factors = self.factor(hessian)?;
        let blocks: f64 = factors
            .d_lower
            .iter()
            .map(|l| logdet_from_cholesky(l))
            .sum();
        let schur = if self.q == 0 {
            0.0
        } else {
            logdet_from_cholesky(&factors.s_lower)
        };
        Ok(blocks + schur)
    }
}

/// Runs `block_elimination` for one subject (issue #52 Stage 2): an arrow-eliminated Newton
/// search for a zero of the washout-truncated gradient (gradient-norm merit), then the Laplace
/// value from the exact conditional NLL there and the truncated Hessian's Schur-complement
/// `logdet`.
pub fn evaluate_subject_occasion_aware_block_elimination(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<BlockEliminationResult> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let k = schedule.group_count();
    let n = q + r * k;
    let arrow = ArrowSchur::uniform(q, r, k);
    let outcome = newton_mode_search(
        |latent| {
            washout_truncated_carrier(model, subject, schedule, latent, generic_ode_solver)
                .map(|(carrier, _)| carrier)
        },
        vec![0.0; n],
        tolerance,
        max_iterations,
        &arrow,
        LineSearchMerit::GradientNorm,
    )?;
    let logdet = arrow.log_determinant(&outcome.carrier.hessian)?;
    let (_, diagnostics) =
        washout_truncated_carrier(model, subject, schedule, &outcome.point, generic_ode_solver)?;
    Ok(BlockEliminationResult {
        laplace_nll: laplace_nll_from(outcome.carrier.conditional_nll, logdet, n),
        conditional_nll: outcome.carrier.conditional_nll,
        mode: outcome.point,
        iterations: outcome.iterations,
        converged: outcome.converged,
        termination: outcome.termination,
        gradient_norm: outcome.gradient_norm,
        sensitivity_width: q + r,
        full_latent_dimension: n,
        dropped_carry_over_sensitivity: diagnostics.dropped_carry_over_sensitivity,
        normalized_dropped_carry_over_sensitivity: diagnostics
            .normalized_dropped_carry_over_sensitivity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iov_test_support::*;
    use crate::occasion_execution::{
        conditional_nll_occasion_aware_gradient_hessian, evaluate_subject_occasion_aware_laplace,
        DenseDampedCholesky, OccasionAwareLaplaceResult,
    };
    use crate::occasions::build_subject_schedule;
    use crate::ode::shift_kappa_blocks;
    use mantra_model::SecondOrderDual;

    fn block(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
    ) -> BlockEliminationResult {
        let result = evaluate_subject_occasion_aware_block_elimination(
            plan,
            subject,
            schedule,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        result
    }

    fn joint(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
    ) -> OccasionAwareLaplaceResult {
        let result = evaluate_subject_occasion_aware_laplace(
            plan,
            subject,
            schedule,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        result
    }

    fn clearance_plan(kernel: Kernel) -> ExecutableModelPlan {
        iv_iov_plan(kernel, 0.2, &[vec![0.3 * 0.3]], Residual::Proportional(0.1))
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn schur_step_and_logdet_match_a_dense_cholesky_of_the_same_arrow_matrix() {
        let (q, r, k) = (2, 2, 3);
        let n = q + r * k;
        // Deterministic SPD arrow matrix: diagonally dominant blocks, eta–kappa coupling only.
        let mut matrix = vec![vec![0.0; n]; n];
        for i in 0..q {
            for j in 0..q {
                matrix[i][j] = if i == j { 12.0 } else { 1.5 };
            }
        }
        for group in 0..k {
            let offset = q + group * r;
            for a in 0..r {
                for b in 0..r {
                    matrix[offset + a][offset + b] = if a == b { 4.0 + group as f64 } else { 0.7 };
                }
                for i in 0..q {
                    let coupling = 0.3 * (1.0 + i as f64) - 0.2 * (group + a) as f64;
                    matrix[i][offset + a] = coupling;
                    matrix[offset + a][i] = coupling;
                }
            }
        }
        let gradient: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
        let arrow = ArrowSchur::uniform(q, r, k);
        let arrow_step = arrow.newton_step(&matrix, &gradient).unwrap();
        let dense_step = DenseDampedCholesky.newton_step(&matrix, &gradient).unwrap();
        for (a, d) in arrow_step.iter().zip(&dense_step) {
            assert!(
                (a - d).abs() < 1e-12,
                "arrow={arrow_step:?} dense={dense_step:?}"
            );
        }
        let arrow_logdet = arrow.log_determinant(&matrix).unwrap();
        let dense_logdet = DenseDampedCholesky.log_determinant(&matrix).unwrap();
        assert!(
            (arrow_logdet - dense_logdet).abs() < 1e-12,
            "arrow={arrow_logdet} dense={dense_logdet}"
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn an_indefinite_arrow_matrix_is_damped_like_the_dense_cholesky() {
        // The conditional-mode curvature can be indefinite away from the mode (a residual-weighted
        // second-derivative term dominating one kappa). Per-block damping would leave the 1×1
        // block at its Gershgorin floor + 1e-8 and take a ~1e10 step; uniform damping must not.
        let matrix = vec![
            vec![1014.9, -67.2, 936.4, 120.7],
            vec![-67.2, -56.1, 0.0, 0.0],
            vec![936.4, 0.0, 947.5, 0.0],
            vec![120.7, 0.0, 0.0, 131.9],
        ];
        let gradient = [-134.1, -107.8, 59.3, -85.7];
        let arrow = ArrowSchur::uniform(1, 1, 3);
        let arrow_step = arrow.newton_step(&matrix, &gradient).unwrap();
        let dense_step = DenseDampedCholesky.newton_step(&matrix, &gradient).unwrap();
        for (a, d) in arrow_step.iter().zip(&dense_step) {
            assert!(
                (a - d).abs() < 1e-10 * d.abs().max(1.0),
                "arrow={arrow_step:?} dense={dense_step:?}"
            );
        }
        assert!(arrow_step.iter().all(|x| x.abs() < 10.0), "{arrow_step:?}");
        let arrow_logdet = arrow.log_determinant(&matrix).unwrap();
        let dense_logdet = DenseDampedCholesky.log_determinant(&matrix).unwrap();
        assert!((arrow_logdet - dense_logdet).abs() < 1e-10);
    }

    #[test]
    fn a_single_occasion_truncated_carrier_equals_the_full_carrier_bit_for_bit() {
        let plan = clearance_plan(Kernel::Analytical);
        let subject = repeated_occasions_subject(1, 24.0, 6);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let latent = [0.1, -0.2];
        let (truncated, dropped) =
            washout_truncated_carrier(&plan, &subject, &schedule, &latent, Default::default())
                .unwrap();
        let full = conditional_nll_occasion_aware_gradient_hessian(
            &plan,
            &subject,
            &schedule,
            &latent,
            Default::default(),
        )
        .unwrap();
        assert!(dropped.dropped_carry_over_sensitivity.is_empty());
        assert_eq!(truncated.conditional_nll, full.conditional_nll);
        assert_eq!(truncated.gradient, full.gradient);
        assert_eq!(truncated.hessian, full.hessian);
    }

    #[test]
    fn truncated_hessian_is_exactly_arrow_shaped_even_with_carry_over() {
        let plan = clearance_plan(Kernel::Analytical);
        let subject = repeated_occasions_subject(3, 12.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let latent = [0.1, 0.2, -0.1, 0.05];
        let (truncated, dropped) =
            washout_truncated_carrier(&plan, &subject, &schedule, &latent, Default::default())
                .unwrap();
        let full = conditional_nll_occasion_aware_gradient_hessian(
            &plan,
            &subject,
            &schedule,
            &latent,
            Default::default(),
        )
        .unwrap();
        let dropped = dropped.dropped_carry_over_sensitivity;
        assert_eq!(dropped.len(), 2);
        assert!(dropped.iter().all(|&d| d > 1.0), "{dropped:?}");
        for a in 1..4 {
            for b in 1..4 {
                if a != b {
                    assert_eq!(truncated.hessian[a][b], 0.0, "kappa {a} vs {b}");
                    // The full Hessian really does couple them here: the truncation is doing work.
                    assert!(full.hessian[a][b].abs() > 1e-6, "full[{a}][{b}]");
                }
            }
        }
        // Values are never truncated.
        assert_eq!(truncated.conditional_nll, full.conditional_nll);
    }

    fn assert_carriers_match(
        truncated: &SubjectModeCarrier,
        full: &SubjectModeCarrier,
        relative: f64,
        context: &str,
    ) {
        let close = |a: f64, b: f64| (a - b).abs() <= relative * a.abs().max(b.abs()).max(1.0);
        assert_eq!(truncated.conditional_nll, full.conditional_nll, "{context}");
        for (i, (a, b)) in truncated.gradient.iter().zip(&full.gradient).enumerate() {
            assert!(
                close(*a, *b),
                "{context}: gradient[{i}] truncated={a} full={b}"
            );
        }
        for (i, (row_a, row_b)) in truncated.hessian.iter().zip(&full.hessian).enumerate() {
            for (j, (a, b)) in row_a.iter().zip(row_b).enumerate() {
                assert!(
                    close(*a, *b),
                    "{context}: hessian[{i}][{j}] truncated={a} full={b}"
                );
            }
        }
    }

    fn full_carrier(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
        latent: &[f64],
    ) -> SubjectModeCarrier {
        conditional_nll_occasion_aware_gradient_hessian(
            plan,
            subject,
            schedule,
            latent,
            Default::default(),
        )
        .unwrap()
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn shifting_kappa_blocks_is_the_explicit_block_permutation_and_reduces_to_zeroing_one_block() {
        let (q, r, blocks) = (2, 2, 3);
        let width = q + r * blocks;
        let entry = |i: usize, j: usize| ((i * 7 + j * 3) as f64 * 0.31).sin() + (i + j) as f64;
        let dual = SecondOrderDual {
            value: 1.5,
            gradient: (0..width).map(|i| (i as f64 * 0.7).cos()).collect(),
            hessian: (0..width)
                .map(|i| (0..width).map(|j| entry(i.min(j), i.max(j))).collect())
                .collect(),
        };
        let mut shifted = dual.clone();
        shift_kappa_blocks(&mut shifted, q, r);
        // Explicit reference: new block b holds old block b + 1; the last block is zero.
        let old = |i: usize| -> Option<usize> {
            if i < q {
                Some(i)
            } else if i + r < width {
                Some(i + r)
            } else {
                None
            }
        };
        assert_eq!(shifted.value, dual.value);
        for i in 0..width {
            let expected = old(i).map_or(0.0, |o| dual.gradient[o]);
            assert_eq!(shifted.gradient[i], expected, "gradient[{i}]");
            for j in 0..width {
                let expected = match (old(i), old(j)) {
                    (Some(oi), Some(oj)) => dual.hessian[oi][oj],
                    _ => 0.0,
                };
                assert_eq!(shifted.hessian[i][j], expected, "hessian[{i}][{j}]");
            }
        }
        // A single kappa block: exactly the original washout drop.
        let single = SecondOrderDual {
            value: dual.value,
            gradient: dual.gradient[..q + r].to_vec(),
            hessian: dual.hessian[..q + r]
                .iter()
                .map(|row| row[..q + r].to_vec())
                .collect(),
        };
        let mut shifted_single = single.clone();
        shift_kappa_blocks(&mut shifted_single, q, r);
        let mut zeroed = single;
        crate::ode::zero_trailing_derivatives(&mut zeroed, q);
        assert_eq!(shifted_single.gradient, zeroed.gradient);
        assert_eq!(shifted_single.hessian, zeroed.hessian);
    }

    #[test]
    fn a_lookahead_covering_every_segment_equals_the_full_carrier() {
        let _guard = crate::telemetry::test_guard();
        // 12h spacing: strong carry-over, so any slot or shift mistake shows. Two kappa per group
        // (r = 2) so the shift moves whole blocks, not single slots.
        let two_kappa = |kernel| {
            iv_iov_plan(
                kernel,
                0.2,
                &[vec![0.09, 0.01], vec![0.01, 0.04]],
                Residual::Proportional(0.1),
            )
        };
        for kernel in [Kernel::Analytical, Kernel::GenericOde] {
            for (occasions, lookahead) in [(2, 1), (3, 2)] {
                let plan = two_kappa(kernel);
                let subject = repeated_occasions_subject(occasions, 12.0, 3);
                let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
                let latent: Vec<f64> = (0..1 + 2 * occasions)
                    .map(|i| 0.1 * ((i as f64) * 1.3).sin())
                    .collect();
                let (truncated, diagnostics) = truncated_carrier(
                    &plan,
                    &subject,
                    &schedule,
                    &latent,
                    Default::default(),
                    lookahead,
                )
                .unwrap();
                let full = full_carrier(&plan, &subject, &schedule, &latent);
                assert_carriers_match(
                    &truncated,
                    &full,
                    1e-12,
                    &format!("{kernel:?} K={occasions} lookahead={lookahead}"),
                );
                // Nothing reached the dropped oldest block yet.
                assert!(diagnostics
                    .dropped_carry_over_sensitivity
                    .iter()
                    .all(|&d| d == 0.0));
            }
        }
    }

    fn tagged_iv_dose(time: f64, source_row: usize, formulation: &str) -> mantra_data::EventRecord {
        let mut record = dose(time, source_row, 100.0);
        if let mantra_data::EventKind::Dose { tags, .. } = &mut record.event {
            tags.insert(
                "formulation".to_owned(),
                mantra_data::DoseTagValue::Level(formulation.into()),
            );
        }
        record
    }

    #[test]
    fn a_pooled_group_in_two_live_segments_accumulates_both_derivatives() {
        use mantra_model::{OccasionKey, OccasionRule, OccasionSharing, OccasionTrigger};
        let plan = clearance_plan(Kernel::Analytical);
        let rule = OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: Some("formulation".into()),
            },
            sharing: OccasionSharing::PooledByKey {
                key: OccasionKey::DoseTag {
                    tag: "formulation".into(),
                },
            },
            before_first_boundary: mantra_model::PreBoundaryPolicy::Reject,
            missing_value: None,
        };
        // tablet, solution, tablet 12h apart: segments A, B, A with carry-over through all three.
        let mut events = Vec::new();
        for (segment, formulation) in ["tablet", "solution", "tablet"].iter().enumerate() {
            let start = 12.0 * segment as f64;
            events.push(tagged_iv_dose(start, events.len(), formulation));
            for i in 1..=3 {
                let time = start + 3.0 * i as f64;
                events.push(observation(
                    time,
                    events.len(),
                    5.0 * (-0.2 * 3.0 * i as f64).exp(),
                ));
            }
        }
        let subject = SubjectEvents {
            subject: mantra_types::SubjectId("s1".into()),
            events,
        };
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        let latent = [0.1, 0.25, -0.15];
        let full = full_carrier(&plan, &subject, &schedule, &latent);
        // Lookahead 2 keeps all three segments live; the tablet group owns two of them.
        let (covering, _) =
            truncated_carrier(&plan, &subject, &schedule, &latent, Default::default(), 2).unwrap();
        assert_carriers_match(&covering, &full, 1e-12, "pooled, lookahead 2");
        // Lookahead 1 drops the first tablet segment's carry-over into the last one, so the
        // tablet coordinate is visibly (not negligibly) different there.
        let (short, _) =
            truncated_carrier(&plan, &subject, &schedule, &latent, Default::default(), 1).unwrap();
        assert!(
            (short.gradient[1] - full.gradient[1]).abs() > 1e-6,
            "short={} full={}",
            short.gradient[1],
            full.gradient[1]
        );
    }

    #[test]
    fn lookahead_one_keeps_the_adjacent_coupling_and_drops_only_the_next() {
        let plan = clearance_plan(Kernel::Analytical);
        let subject = repeated_occasions_subject(4, 12.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let latent = [0.1, 0.2, -0.1, 0.05, 0.15];
        let full = full_carrier(&plan, &subject, &schedule, &latent);
        let (arrow, _) =
            truncated_carrier(&plan, &subject, &schedule, &latent, Default::default(), 0).unwrap();
        let (banded, diagnostics) =
            truncated_carrier(&plan, &subject, &schedule, &latent, Default::default(), 1).unwrap();
        assert_eq!(diagnostics.dropped_carry_over_sensitivity.len(), 3);
        // The first switch has nothing old enough to drop; later ones drop two-segment carry-over.
        assert_eq!(diagnostics.dropped_carry_over_sensitivity[0], 0.0);
        assert!(diagnostics.dropped_carry_over_sensitivity[1] > 0.0);
        let kappa = |group: usize| 1 + group;
        for a in 0..4 {
            for b in 0..4 {
                let (i, j) = (kappa(a), kappa(b));
                match a.abs_diff(b) {
                    0 => {}
                    1 => {
                        assert_eq!(arrow.hessian[i][j], 0.0);
                        assert!(full.hessian[i][j].abs() > 1e-6);
                        assert!(banded.hessian[i][j].abs() > 1e-6);
                    }
                    _ => {
                        assert_eq!(banded.hessian[i][j], 0.0, "kappa {a} vs {b}");
                        assert!(full.hessian[i][j].abs() > 0.0, "full kappa {a} vs {b}");
                    }
                }
            }
        }
        // Within the band, one more segment of carry-over leaves a much smaller error.
        let band_error = |carrier: &SubjectModeCarrier| {
            let mut worst = 0.0_f64;
            for i in 0..5 {
                worst = worst.max((carrier.gradient[i] - full.gradient[i]).abs());
                for j in 0..5 {
                    if i == 0 || j == 0 || i.abs_diff(j) <= 1 {
                        worst = worst.max((carrier.hessian[i][j] - full.hessian[i][j]).abs());
                    }
                }
            }
            worst
        };
        let (arrow_error, banded_error) = (band_error(&arrow), band_error(&banded));
        assert!(
            banded_error < 0.2 * arrow_error,
            "arrow={arrow_error} banded={banded_error}"
        );
        // Under a one-week washout lookahead 1 is the full carrier.
        let washout = repeated_occasions_subject(4, 168.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &washout).unwrap();
        let full = full_carrier(&plan, &washout, &schedule, &latent);
        let (banded, _) =
            truncated_carrier(&plan, &washout, &schedule, &latent, Default::default(), 1).unwrap();
        assert_carriers_match(&banded, &full, 1e-10, "washout, lookahead 1");
    }

    #[test]
    fn matches_joint_laplace_to_near_machine_precision_under_washout() {
        let plan = clearance_plan(Kernel::Analytical);
        // A week between occasions: carry-over ≈ exp(-0.2 · 159) ≈ 1e-14 of a dose.
        let subject = repeated_occasions_subject(3, 168.0, 5);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let block = block(&plan, &subject, &schedule);
        let joint = joint(&plan, &subject, &schedule);
        assert_eq!(block.sensitivity_width, 2);
        assert_eq!(block.full_latent_dimension, 4);
        assert!(block
            .dropped_carry_over_sensitivity
            .iter()
            .all(|&d| d < 1e-10));
        assert!(
            relative_error(block.laplace_nll, joint.laplace_nll) < 1e-10,
            "block={} joint={}",
            block.laplace_nll,
            joint.laplace_nll
        );
        for (b, j) in block.mode.iter().zip(&joint.mode) {
            assert!(
                (b - j).abs() < 1e-6,
                "block={:?} joint={:?}",
                block.mode,
                joint.mode
            );
        }
    }

    #[test]
    fn approximation_error_grows_as_carry_over_grows() {
        let plan = clearance_plan(Kernel::Analytical);
        let mut previous_error = 0.0;
        let mut previous_dropped = 0.0;
        for spacing in [72.0, 36.0, 24.0, 12.0] {
            let subject = repeated_occasions_subject(3, spacing, 4);
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            let block = block(&plan, &subject, &schedule);
            let joint = joint(&plan, &subject, &schedule);
            let error = (block.laplace_nll - joint.laplace_nll).abs();
            let dropped = block
                .dropped_carry_over_sensitivity
                .iter()
                .copied()
                .fold(0.0, f64::max);
            assert!(
                error > previous_error && dropped > previous_dropped,
                "spacing={spacing}: error={error} (previous {previous_error}), dropped={dropped} (previous {previous_dropped})"
            );
            previous_error = error;
            previous_dropped = dropped;
        }
        assert!(
            previous_error > 1e-4,
            "12h spacing should be visibly approximate"
        );
    }

    #[test]
    fn generic_ode_matches_the_analytical_kernel() {
        let _guard = crate::telemetry::test_guard();
        let analytical = clearance_plan(Kernel::Analytical);
        let ode = clearance_plan(Kernel::GenericOde);
        let subject = repeated_occasions_subject(3, 24.0, 4);
        let mut ode_subject = subject.clone();
        for event in &mut ode_subject.events {
            if let mantra_data::EventKind::Observation { value } = &mut event.event {
                *value *= 20.0;
            }
        }
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let a = block(&analytical, &subject, &schedule);
        let o = block(&ode, &ode_subject, &schedule);
        for (x, y) in a.mode.iter().zip(&o.mode) {
            assert!(
                (x - y).abs() < 1e-4,
                "analytical={:?} ode={:?}",
                a.mode,
                o.mode
            );
        }
        let observations = 12.0;
        let shifted = o.laplace_nll - observations * 20.0_f64.ln();
        assert!(
            (a.laplace_nll - shifted).abs() < 1e-3,
            "analytical={}, ode(shifted)={shifted}",
            a.laplace_nll
        );
        // Dropped sensitivity is in state units: amount for the ODE, amount for the analytical
        // kernel's central compartment too.
        for (x, y) in a
            .dropped_carry_over_sensitivity
            .iter()
            .zip(&o.dropped_carry_over_sensitivity)
        {
            assert!(
                (x - y).abs() < 1e-3 * x.abs().max(1.0),
                "analytical={x} ode={y}"
            );
        }
    }
}
