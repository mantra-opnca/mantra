//! Jet-valued Rodas4 (issue #145 phase 1): the *same* six-stage Rosenbrock method
//! [`crate::rodas4`] implements against diffsol's `f64`-only operator/linear-solver traits over a
//! *widened* scalar sensitivity state, reimplemented here directly against
//! [`mantra_model::DualNumber`]'s named-method arithmetic over a state vector held at
//! **physical ODE-state width** — each vector entry is itself a jet (`SecondOrderDual`/
//! `HigherOrderDual`) carrying its own value/derivative-tensor structure, rather than the
//! physical state being augmented with one extra scalar slot per differentiated coordinate.
//!
//! # Why this cannot reuse [`crate::rodas4`]'s generic functions with `T = HigherOrderDual`
//!
//! `rodas4.rs`'s stepper is generic over `Rhs: NonLinearOpJacobian<T = f64>` and
//! `LS: LaLinearSolver<Rhs::M>` — both bounds, and `diffsol_la::LinearSolver` itself, are
//! pinned to `T = f64` throughout the `diffsol`/`diffsol_la` crates. `DualNumber` types
//! (`ForwardValue`/`SecondOrderDual`/`HigherOrderDual`) implement no `std::ops`/`num_traits`
//! arithmetic and so are not drop-in compatible with those traits at all — this module is a
//! structurally separate, bespoke stepper built only on `DualNumber`'s own named-method
//! arithmetic (`add`/`subtract`/`multiply`/`divide`/`scale`), never on diffsol's operator
//! machinery, exactly the reason `rodas4.rs` itself already gives (its own header, `rodas4.rs`
//! lines 1-56) for avoiding `diffsol::OdeSolverMethod`.
//!
//! # The payoff: no pack/unpack
//!
//! `ode.rs`'s existing second-/higher-order `Rodas4` call sites build a `HigherOrderDual`
//! state map, call [`mantra_model::ExecutableModelPlan::ode_tape_forward`] on it (already
//! generic over `T: DualNumber`), then *flatten* the resulting jet into a fixed-`f64` chunk
//! purely so the widened system can be handed to diffsol's `f64`-only `OdeBuilder`. Since this
//! module never goes through diffsol at all, it skips that round-trip entirely: the state
//! vector this module integrates is `Vec<T>` — one jet per physical compartment — and the RHS
//! closure ([`evaluate_jet_rhs`]) calls `ode_tape_forward`/`ode_tape_compartment` directly on
//! that physical-width state, no chunk-packing `SymmetricIndex` involved. The Jacobian this
//! module needs is therefore only `n_phys x n_phys` (its *entries* are jets, carrying every
//! differentiated coordinate's derivative automatically via `DualNumber`'s own chain rule), not
//! the `augmented_len x augmented_len` dense Jacobian `rodas4.rs`'s `build_fd_jacobian` must
//! forward-difference at second/higher order — the documented 97x-vs-`bdf` blowup issue #137
//! measured on a wide-augmented-carrier fixture, and the entire hypothesis this module tests.
//!
//! # Accept/reject and pivoting: primal-only
//!
//! Exactly like `rodas4.rs`'s own "error norm over physical components only" convention
//! (`rodas4_stages`'s doc comment), every scalar decision here — step accept/reject, minimum-
//! step underflow, LU pivot selection — reads only [`mantra_model::DualNumber::value`], never a
//! derivative component, so every derivative channel rides the *same* discrete step sequence.
//! Unlike `rodas4.rs`, there is no `physical_stride`/`physical_count` distinction to make here
//! at all: every component of this module's state vector *is* a physical compartment (no
//! augmentation), so the error norm is always the plain RMS over all `n` entries.
//!
//! # Scope (issue #145 phase 1)
//!
//! Formulation 1 only (generic dense jet LU, primal-pivoted). Formulation 2 (primal
//! factorization reused across derivative right-hand sides, including derivatives of the
//! stage matrix itself) is deferred per the issue's own escape hatch — see the #145 comment
//! recording this phase's scope, and `validation/rodas4_jet_comparison/README.md`.
//! `value_only`/`first_order` wiring is deferred too: `rodas4.rs`'s existing f64 path is
//! already adequate there (issue #137's own finding), so there is no new decision-gate
//! evidence in wiring this module in at those orders this session.

use std::collections::BTreeMap;

use mantra_model::{DualNumber, ExecutableModelPlan};
use mantra_types::{MantraError, OdeSolverFailureKind, Result, SemanticId};

use crate::rodas4::{
    FD_RELATIVE_STEP, FD_STEP_FLOOR, MIN_RELATIVE_STEP, RODAS4, RODAS4_STEP_BUDGET, STAGES,
};
use crate::telemetry;

/// Guards against a literally-zero (or denormal-underflow) pivot. `rodas4.rs`'s dense f64
/// stepper defers singular-matrix detection to `diffsol_la::LinearSolverError`; this bespoke
/// jet-valued LU has no such library to defer to, so [`JetLu::factor`] checks the pivot
/// candidate's own primal magnitude directly.
const JET_PIVOT_FLOOR: f64 = 1e-300;

/// Evaluates the compiled `generic_ode` component's right-hand side directly on a
/// physical-width jet-valued state — no `SymmetricIndex` chunk pack/unpack, unlike `ode.rs`'s
/// widened-system RHS closures (e.g. `ode.rs`'s `solve_ode_segment_higher_order::rhs`, which
/// this function's body mirrors minus the pack/unpack round-trip). `scratch` is reused across
/// calls (resized by `ode_tape_forward` itself on first use / tape-length change) to avoid
/// reallocating the tape's op buffer every stage evaluation.
#[allow(clippy::too_many_arguments)]
fn evaluate_jet_rhs<T: DualNumber>(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    scratch: &mut Vec<T>,
    dose_index: usize,
    infusion_rate: f64,
    dimension: usize,
    y: &[T],
) -> Vec<T> {
    let state_map: BTreeMap<SemanticId, T> = compartments
        .iter()
        .zip(y)
        .map(|(id, value)| (id.clone(), value.clone()))
        .collect();
    let ok = plan
        .ode_tape_forward(fixed, random, &state_map, scratch)
        .is_ok();
    let mut out: Vec<T> = (0..compartments.len())
        .map(|i| {
            if ok {
                plan.ode_tape_compartment(scratch, i).ok().cloned()
            } else {
                None
            }
            .unwrap_or_else(|| T::constant(f64::NAN, dimension))
        })
        .collect();
    out[dose_index] = out[dose_index].add(&T::constant(infusion_rate, dimension));
    out
}

/// The exact `n_phys x n_phys` Jacobian of a jet-valued right-hand side, obtained by
/// forward-differencing only each state entry's *primal* part (analogue of `rodas4.rs`'s
/// `build_fd_jacobian`, one dimension down: there the augmented `f64` state is
/// `augmented_len`-wide; here the jet-valued state is `n_phys`-wide, and each Jacobian *entry*
/// is itself a full jet carrying the true cross-coordinate coupling automatically, since the
/// perturbed evaluation `rhs(y_pert)` reruns the tape's own `DualNumber` arithmetic at the
/// bumped primal). `T::constant(h, dim)` is a zero-derivative perturbation, so `y_pert[j]`
/// keeps `y[j]`'s own derivative structure intact and only its primal shifts.
fn build_jet_fd_jacobian<T: DualNumber, F: FnMut(&[T]) -> Vec<T>>(
    rhs: &mut F,
    y: &[T],
    n: usize,
) -> Vec<Vec<T>> {
    let f0 = rhs(y);
    let mut jacobian: Vec<Vec<T>> = vec![Vec::with_capacity(n); n];
    let mut y_pert = y.to_vec();
    for col in 0..n {
        let base = y[col].clone();
        let dim = base.dimension();
        let h = FD_RELATIVE_STEP * base.value().abs().max(FD_STEP_FLOOR);
        y_pert[col] = base.add(&T::constant(h, dim));
        let f1 = rhs(&y_pert);
        y_pert[col] = base;
        for row in 0..n {
            let diff = f1[row].subtract(&f0[row]);
            jacobian[row].push(diff.scale(1.0 / h));
        }
    }
    jacobian
}

/// `W = I/(gamma*dt) - J` built from a jet-valued Jacobian, entrywise — the jet analogue of
/// `rodas4.rs`'s `build_stage_matrix`, which uses base `Matrix` trait ops (`from_diagonal`,
/// `Add`, `Scale`) generic over dense/sparse `f64` storage; here there is no such trait to lean
/// on, so the loop is written out directly against `Vec<Vec<T>>`.
fn build_jet_stage_matrix<T: DualNumber>(jacobian: &[Vec<T>], dt: f64, gamma: f64) -> Vec<Vec<T>> {
    let n = jacobian.len();
    let inv_gamma_dt = 1.0 / (gamma * dt);
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let neg_j = jacobian[i][j].scale(-1.0);
                    if i == j {
                        let dim = jacobian[i][j].dimension();
                        neg_j.add(&T::constant(inv_gamma_dt, dim))
                    } else {
                        neg_j
                    }
                })
                .collect()
        })
        .collect()
}

/// A generic dense LU factorization over jet-valued entries (issue #145's "generic jet LU"
/// formulation), partial-pivoted on each candidate's *primal* magnitude only
/// ([`mantra_model::DualNumber::value`]) — the direct generalization of
/// `HigherOrderDual::min`/`max`'s existing `.value()`-branching convention to row selection, so
/// pivot choice never depends on (and therefore never perturbs) any derivative channel.
#[derive(Debug)]
pub(crate) struct JetLu<T: DualNumber> {
    lu: Vec<Vec<T>>,
    /// `pivots[i]` is the original row now sitting at row `i` of `lu` (the permutation applied
    /// to `A`'s rows so that `P*A = L*U`) — apply the same permutation to a right-hand side
    /// before forward/back substitution in [`JetLu::solve_in_place`].
    pivots: Vec<usize>,
}

impl<T: DualNumber> JetLu<T> {
    /// Factors `a` (`n x n`, row-major) in place using Doolittle elimination with partial
    /// pivoting. Returns [`OdeSolverFailureKind::SingularStageMatrix`] if every pivot candidate
    /// in a column has primal magnitude at or under [`JET_PIVOT_FLOOR`].
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn factor(mut lu: Vec<Vec<T>>) -> Result<Self> {
        let n = lu.len();
        let mut pivots: Vec<usize> = (0..n).collect();
        for col in 0..n {
            let mut max_row = col;
            let mut max_val = lu[col][col].value().abs();
            for row in (col + 1)..n {
                let v = lu[row][col].value().abs();
                if v > max_val {
                    max_val = v;
                    max_row = row;
                }
            }
            if max_val <= JET_PIVOT_FLOOR {
                return Err(MantraError::OdeSolverFailure {
                    kind: OdeSolverFailureKind::SingularStageMatrix,
                    message: format!(
                        "rodas4_jet stage matrix column {col} has pivot magnitude {max_val:e} \
                         at/under the {JET_PIVOT_FLOOR:e} floor"
                    ),
                });
            }
            if max_row != col {
                lu.swap(max_row, col);
                pivots.swap(max_row, col);
            }
            let pivot = lu[col][col].clone();
            for row in (col + 1)..n {
                let factor = lu[row][col].divide(&pivot);
                for k in (col + 1)..n {
                    let sub = factor.multiply(&lu[col][k]);
                    lu[row][k] = lu[row][k].subtract(&sub);
                }
                lu[row][col] = factor;
            }
        }
        Ok(JetLu { lu, pivots })
    }

    /// Solves `A x = b` in place against this factorization: permute `b` by [`JetLu::pivots`],
    /// forward-substitute against the unit-lower-triangular part of `lu`, then back-substitute
    /// against its upper-triangular part.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn solve_in_place(&self, b: &mut [T]) {
        let n = self.lu.len();
        let mut x: Vec<T> = (0..n).map(|i| b[self.pivots[i]].clone()).collect();
        for row in 1..n {
            let mut acc = x[row].clone();
            for col in 0..row {
                acc = acc.subtract(&self.lu[row][col].multiply(&x[col]));
            }
            x[row] = acc;
        }
        for row in (0..n).rev() {
            let mut acc = x[row].clone();
            for col in (row + 1)..n {
                acc = acc.subtract(&self.lu[row][col].multiply(&x[col]));
            }
            x[row] = acc.divide(&self.lu[row][row]);
        }
        b.clone_from_slice(&x);
    }
}

/// One accepted jet-valued step's stage increments, kept for dense-output interpolation — the
/// jet analogue of `rodas4.rs`'s `AcceptedStep`.
pub(crate) struct AcceptedJetStep<T: DualNumber> {
    t_start: f64,
    dt: f64,
    next_dt: f64,
    y_start: Vec<T>,
    y_end: Vec<T>,
    stages: Vec<Vec<T>>,
}

impl<T: DualNumber> AcceptedJetStep<T> {
    /// Rodas4's own quadratic continuous extension (mechanical port of `rodas4.rs`'s
    /// `AcceptedStep::interpolate`, `f64` arithmetic replaced by `DualNumber` calls).
    fn interpolate(&self, t: f64) -> Vec<T> {
        let theta = (t - self.t_start) / self.dt;
        let n = self.y_start.len();
        (0..n)
            .map(|i| {
                let dim = self.y_start[i].dimension();
                let mut kappa0 = T::constant(0.0, dim);
                let mut kappa1 = T::constant(0.0, dim);
                for stage in 0..STAGES {
                    let h0 = RODAS4.h[0][stage];
                    let h1 = RODAS4.h[1][stage];
                    if h0 != 0.0 {
                        kappa0 = kappa0.add(&self.stages[stage][i].scale(h0));
                    }
                    if h1 != 0.0 {
                        kappa1 = kappa1.add(&self.stages[stage][i].scale(h1));
                    }
                }
                let inner = kappa0.add(&kappa1.scale(theta));
                let tail = self.y_end[i].add(&inner.scale(1.0 - theta));
                self.y_start[i].scale(1.0 - theta).add(&tail.scale(theta))
            })
            .collect()
    }
}

/// One Rodas4 step attempt: builds and factors `W`, solves the six stages, returns
/// `(y_new, stage_vectors, primal_error_norm)`. Jet analogue of `rodas4.rs`'s `rodas4_stages`,
/// minus the `physical_stride`/`physical_count` split — every entry of `y` is a physical
/// compartment here, so the RMS error norm always runs over every entry.
fn rodas4_jet_stages<T: DualNumber, F: FnMut(&[T]) -> Vec<T>>(
    rhs: &mut F,
    y: &[T],
    dt: f64,
    rtol: f64,
    atol: f64,
) -> Result<(Vec<T>, Vec<Vec<T>>, f64)> {
    let n = y.len();
    let jacobian = build_jet_fd_jacobian(rhs, y, n);
    let w = build_jet_stage_matrix(&jacobian, dt, RODAS4.gamma);
    let lu = JetLu::factor(w)?;

    let f0 = rhs(y);

    let mut stages: Vec<Vec<T>> = Vec::with_capacity(STAGES);
    let mut u_stage: Vec<T> = y.to_vec();
    for stage in 0..STAGES {
        u_stage = y.to_vec();
        for (j, k_j) in stages.iter().enumerate().take(stage) {
            let a_ij = RODAS4.a[stage][j];
            if a_ij != 0.0 {
                for (u_i, k_j_i) in u_stage.iter_mut().zip(k_j) {
                    *u_i = u_i.add(&k_j_i.scale(a_ij));
                }
            }
        }
        let mut stage_rhs = if stage == 0 {
            f0.clone()
        } else {
            rhs(&u_stage)
        };
        for (j, k_j) in stages.iter().enumerate().take(stage) {
            let c_ij = RODAS4.c[stage][j];
            if c_ij != 0.0 {
                let scale = c_ij / dt;
                for (r_i, k_j_i) in stage_rhs.iter_mut().zip(k_j) {
                    *r_i = r_i.add(&k_j_i.scale(scale));
                }
            }
        }
        lu.solve_in_place(&mut stage_rhs);
        stages.push(stage_rhs);
    }

    // Stiffly accurate: b_i = a[STAGES-1][i], b_s = 1 (see `rodas4.rs::rodas4_stages`'s
    // identical comment) — u_stage already holds y + sum_{j<STAGES-1} a_{STAGES-1,j}*k_j from
    // building the last stage's own evaluation point.
    let mut y_new = u_stage;
    for (y_i, k_i) in y_new.iter_mut().zip(&stages[STAGES - 1]) {
        *y_i = y_i.add(k_i);
    }

    let mut sum_sq = 0.0;
    for i in 0..n {
        let scale = atol + rtol * y[i].value().abs().max(y_new[i].value().abs());
        let e = stages[STAGES - 1][i].value() / scale;
        sum_sq += e * e;
    }
    let err_norm = (sum_sq / n as f64).sqrt();

    Ok((y_new, stages, err_norm))
}

/// Drives one accept/reject-controlled step, jet analogue of `rodas4.rs`'s `attempt_step`
/// (identical Hairer & Wanner I-controller, same `MIN_RELATIVE_STEP`/budget conventions).
#[allow(clippy::too_many_arguments)]
fn attempt_jet_step<T: DualNumber, F: FnMut(&[T]) -> Vec<T>>(
    rhs: &mut F,
    y: &[T],
    t: f64,
    dt_guess: f64,
    t_stop: f64,
    rtol: f64,
    atol: f64,
    rejects_budget: &mut usize,
    rejected_attempts: &mut u64,
) -> Result<AcceptedJetStep<T>> {
    let min_dt = (t_stop - t) * MIN_RELATIVE_STEP;
    let mut dt = dt_guess.min(t_stop - t);
    loop {
        if dt < min_dt {
            return Err(MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::MinimumStepSizeReached,
                message: format!(
                    "rodas4_jet step size underflowed below {min_dt:e} at t={t} without an \
                     acceptable local error"
                ),
            });
        }
        let (y_new, stages, err_norm) = rodas4_jet_stages(rhs, y, dt, rtol, atol)?;

        let safety = 0.9;
        let fac = if err_norm == 0.0 {
            6.0
        } else {
            (safety * err_norm.powf(-RODAS4.err_exp)).clamp(0.1, 6.0)
        };

        if err_norm <= 1.0 {
            return Ok(AcceptedJetStep {
                t_start: t,
                dt,
                next_dt: dt * fac,
                y_start: y.to_vec(),
                y_end: y_new,
                stages,
            });
        }
        *rejected_attempts += 1;
        if *rejects_budget == 0 {
            return Err(MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::NonlinearSolverDiverged,
                message: format!(
                    "rodas4_jet exceeded its per-solve rejected-step budget at t={t} (last \
                     weighted error norm {err_norm:e})"
                ),
            });
        }
        *rejects_budget -= 1;
        dt *= fac;
    }
}

/// Advances a physical-width jet-valued state from `y0` at `base_time` through every one of
/// `targets`, returning one jet-valued state per target — the jet analogue of `rodas4.rs`'s
/// `drive_rodas4_run`, with no `n`/`physical_stride`/`physical_count` parameters: `y0.len()`
/// alone determines the system width, since there is no augmentation to locate within it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_rodas4_jet_run<T: DualNumber>(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    dose_index: usize,
    infusion_rate: f64,
    y0: Vec<T>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: f64,
    solve_order: telemetry::SolveOrder,
) -> Result<Vec<Vec<T>>> {
    let construction_started = std::time::Instant::now();
    let mut results = Vec::with_capacity(targets.len());
    if targets.is_empty() {
        return Ok(results);
    }
    let t_stop = *targets.last().expect("non-empty targets");
    let n = compartments.len();
    let dimension = fixed.values().next().map_or(0, DualNumber::dimension);

    let mut scratch: Vec<T> = Vec::new();
    let mut rhs = |y: &[T]| -> Vec<T> {
        evaluate_jet_rhs(
            plan,
            compartments,
            fixed,
            random,
            &mut scratch,
            dose_index,
            infusion_rate,
            dimension,
            y,
        )
    };

    let mut y = y0;
    let mut t = base_time;
    let mut next_idx = 0usize;
    let mut accepted_steps: u64 = 0;
    let mut rejected_attempts: u64 = 0;
    let mut dt_guess = t_stop - base_time;

    while t < t_stop {
        accepted_steps += 1;
        if accepted_steps as usize > RODAS4_STEP_BUDGET {
            return Err(MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::StepBudgetExceeded,
                message: format!(
                    "rodas4_jet solve exceeded the {RODAS4_STEP_BUDGET}-step budget without \
                     reaching the target time"
                ),
            });
        }
        let mut rejects_budget = RODAS4_STEP_BUDGET;
        let step = attempt_jet_step(
            &mut rhs,
            &y,
            t,
            dt_guess.min(t_stop - t),
            t_stop,
            rtol,
            atol,
            &mut rejects_budget,
            &mut rejected_attempts,
        )?;
        dt_guess = step.next_dt;
        t = step.t_start + step.dt;

        while next_idx < targets.len() && targets[next_idx] <= t {
            let target = targets[next_idx];
            let value = if target == t {
                step.y_end.clone()
            } else {
                step.interpolate(target)
            };
            results.push(value);
            next_idx += 1;
        }
        y = step.y_end;
    }

    let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
    telemetry::record_segment_solve(
        solve_order,
        n,
        targets.len(),
        telemetry::SegmentSolveStatistics {
            steps: accepted_steps,
            error_test_failures: rejected_attempts,
            newton_iterations: 0,
            newton_failures: 0,
            linear_solver_setups: accepted_steps + rejected_attempts,
            linear_solver_setups_from_convergence_fail: 0,
            linear_solver_setups_from_error_test_fail: rejected_attempts,
        },
        construction_wall_time_ns,
    );

    debug_assert_eq!(next_idx, targets.len());
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::HigherOrderDual;

    fn dual(value: f64, dimension: usize) -> HigherOrderDual {
        HigherOrderDual::constant(value, dimension)
    }

    fn seed(value: f64, dimension: usize, index: usize) -> HigherOrderDual {
        let mut d = HigherOrderDual::constant(value, dimension);
        d.d1[index] = 1.0;
        d
    }

    /// `JetLu` on a known `p`-dependent 2x2 linear system: `A(p) x = b(p)` with
    /// `A = [[2+p, 1], [1, 3]]`, `b = [1, 2+p]`. Checks both the primal solution and `dx/dp`
    /// against the closed-form `dx/dp = A^-1 (db/dp - dA/dp * x)` — fails an implementation
    /// that pivots on the wrong row, or drops the stage matrix's own derivative dependence.
    #[test]
    fn jet_lu_matches_closed_form_sensitivity() {
        let dim = 1;
        let p = seed(0.25, dim, 0);
        let a00 = dual(2.0, dim).add(&p);
        let a01 = dual(1.0, dim);
        let a10 = dual(1.0, dim);
        let a11 = dual(3.0, dim);
        let b0 = dual(1.0, dim);
        let b1 = dual(2.0, dim).add(&p);

        let lu = JetLu::factor(vec![
            vec![a00.clone(), a01.clone()],
            vec![a10.clone(), a11.clone()],
        ])
        .expect("non-singular");
        let mut rhs = [b0.clone(), b1.clone()];
        lu.solve_in_place(&mut rhs);

        // Closed-form reference at p0 = 0.25, purely in f64.
        let p0 = 0.25;
        let (m00, m01, m10, m11) = (2.0 + p0, 1.0, 1.0, 3.0);
        let det = m00 * m11 - m01 * m10;
        let (rb0, rb1) = (1.0, 2.0 + p0);
        let x0 = (rb0 * m11 - m01 * rb1) / det;
        let x1 = (m00 * rb1 - rb0 * m10) / det;
        assert!((rhs[0].value() - x0).abs() < 1e-10);
        assert!((rhs[1].value() - x1).abs() < 1e-10);

        // dA/dp = [[1,0],[0,0]], db/dp = [0,1]. dx/dp = A^-1 (db/dp - dA/dp x).
        let da_x = [x0, 0.0];
        let rhs_sens = [0.0 - da_x[0], 1.0 - da_x[1]];
        let dx0 = (rhs_sens[0] * m11 - m01 * rhs_sens[1]) / det;
        let dx1 = (m00 * rhs_sens[1] - rhs_sens[0] * m10) / det;
        assert!((rhs[0].d1[0] - dx0).abs() < 1e-8);
        assert!((rhs[1].d1[0] - dx1).abs() < 1e-8);
    }

    /// `JetLu`'s pivot selection must depend only on each candidate's primal magnitude, never
    /// a derivative component — matches a plain-f64 reference LU's pivot choice on a
    /// deliberately small-diagonal matrix that requires a row swap.
    #[test]
    fn jet_lu_pivots_on_primal_magnitude_only() {
        let dim = 1;
        // a00 tiny in value but with a large derivative slot; a plausible-wrong
        // implementation comparing derivative-influenced magnitude would refuse to swap.
        let mut a00 = dual(1e-10, dim);
        a00.d1[0] = 1e6;
        let a01 = dual(1.0, dim);
        let a10 = dual(1.0, dim);
        let a11 = dual(1.0, dim);

        let lu = JetLu::factor(vec![vec![a00, a01], vec![a10, a11]]).expect("non-singular");
        // Reference: plain f64 partial-pivot LU on the primal-only matrix swaps rows (|1.0| >
        // |1e-10|), so pivots should read [1, 0].
        assert_eq!(lu.pivots, vec![1, 0]);
    }

    /// A deliberately singular stage matrix (zero column) must raise
    /// `OdeSolverFailureKind::SingularStageMatrix`, not panic or silently produce NaN.
    #[test]
    fn jet_lu_rejects_singular_matrix() {
        let dim = 1;
        let zero = dual(0.0, dim);
        let one = dual(1.0, dim);
        let err = JetLu::factor(vec![vec![zero.clone(), zero.clone()], vec![zero, one]])
            .expect_err("singular column should be rejected");
        match err {
            MantraError::OdeSolverFailure { kind, .. } => {
                assert_eq!(kind, OdeSolverFailureKind::SingularStageMatrix);
            }
            other => panic!("expected OdeSolverFailure, got {other:?}"),
        }
    }
}
