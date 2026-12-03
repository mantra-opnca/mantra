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
    laplace_nll_from, newton_mode_search, no_laplace_term, occasion_aware_second_order_pass,
    occasion_prior_whitening, CurvatureTerms, LineSearchMerit, ModeLinearAlgebra,
    SearchTermination, TrustRegion,
};
use crate::occasions::{SubjectOccasionSchedule, SubjectPeriodSchedule};
use crate::ode::DerivativeScope;
use crate::prior_whitening::LaplaceTerms;
use crate::{
    logdet_from_cholesky, record_nll_derivatives, solve_cholesky, PredictionRecordState,
    SubjectModeCarrier,
};

/// The `block_elimination` strategy's outcome for one subject (issue #52 Stage 2).
#[derive(Debug, Clone)]
pub struct BlockEliminationResult {
    /// `laplace_nll` decomposed (issue #225): each record's exact term by endpoint, the prior by
    /// level and the truncated Hessian's correction.
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::SubjectObjectiveDecomposition>>,
    pub mode: Vec<f64>,
    /// Diagonal of the posterior covariance at `mode` under the arrow-shaped truncated Hessian,
    /// full width, same order as `mode` (issue #52 Stage 3): `diag(L W⁻¹ Lᵀ)` from the arrow
    /// factors of the whitened Hessian `W` ([`crate::prior_whitening::PriorWhitening::laplace_terms`]).
    /// `block_elimination` never screens, so every coordinate here is estimated, not pinned or
    /// marginalized.
    pub posterior_variance: Vec<f64>,
    /// Exact conditional NLL at `mode` (values are never truncated, only derivatives).
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    /// The arrow `logdet` of the truncated Hessian at `mode` that enters `laplace_nll`.
    pub hessian_log_determinant: f64,
    pub iterations: usize,
    pub converged: bool,
    /// Why the search stopped; a gradient-norm search can also stop on an exhausted line search.
    pub termination: SearchTermination,
    /// Norm of the *truncated* gradient at `mode` (the convergence criterion).
    pub gradient_norm: f64,
    /// The widest dual the search propagated: `q + r` for [`BlockSearchDirection::TruncatedHessian`],
    /// `q + 2r` for [`BlockSearchDirection::LookaheadJacobian`].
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

/// A block search that ended where its truncated Hessian has no Cholesky factor (issue #276):
/// what the search found, without the Laplace term it does not have. A root of the truncated
/// estimating equation is not a minimum of an objective, so this can be a search that reports
/// `converged` as well as one that stopped short.
#[derive(Debug, Clone)]
pub struct BlockSearchWithoutLaplaceTerm {
    pub mode: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub termination: SearchTermination,
    pub gradient_norm: f64,
    pub dropped_carry_over_sensitivity: Vec<f64>,
    pub normalized_dropped_carry_over_sensitivity: Vec<f64>,
}

impl BlockSearchWithoutLaplaceTerm {
    /// The failure of an evaluation that needed the term.
    pub fn error(&self) -> MantraError {
        no_laplace_term(self.termination, self.iterations)
    }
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
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(SubjectModeCarrier, WashoutDiagnostics)> {
    truncated_carrier(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
        0,
        0,
    )
}

/// [`washout_truncated_carrier`]'s observation term alone ([`truncated_observation_carrier`] at
/// lookahead 0).
pub(crate) fn washout_truncated_observation_carrier(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(SubjectModeCarrier, WashoutDiagnostics)> {
    truncated_observation_carrier(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
        0,
        0,
    )
}

/// Conditional NLL, gradient, and Hessian over the full latent vector from a truncated pass
/// (`DerivativeScope::Truncated { lookahead, period_lookahead }`), plus that pass's
/// `WashoutDiagnostics`. Each record's local slots map to global indices through its live
/// segments; a pooled group appearing in two live segments accumulates both, which is the chain
/// rule for a shared coordinate. At `lookahead = 0` the Hessian is arrow-shaped (issue #81 Stage
/// 2a phase 5b: with a period block, one leaf per occasion group, each carrying its own nested
/// period groups' rho slots too — see [`ArrowSchur::nested_with_period`]) *regardless of
/// `period_lookahead`*, since a period window never straddles an occasion boundary (issue #81
/// Stage 2a phase 7) and so never introduces coupling between two leaves; at `lookahead = 1`, for
/// groups that never recur, it is block-tridiagonal in the kappa blocks with an eta border, with a
/// period block's own rho slots nested exactly like the arrow-shaped case (issue #81 Stage 2a
/// phase 5c) — the `EstimatingEquationJacobian` consuming it falls back to a dense solve for a
/// period-block model rather than its own block-forward-substitution fast path (`Self::uniform`'s
/// own doc comment). `period_lookahead > 0` (issue #81 Stage 2a phase 7) widens the period window
/// the same way `lookahead > 0` widens the kappa window one tier up — every production call site
/// still passes `0` (bit-for-bit unchanged); only `composed_latent_treatment`'s `CarryOverCheck`
/// recheck pass uses a nonzero value, to see period-to-period carry-over the block pass itself
/// truncates away.
#[allow(clippy::too_many_arguments)]
pub(crate) fn truncated_carrier(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    lookahead: usize,
    period_lookahead: usize,
) -> Result<(SubjectModeCarrier, WashoutDiagnostics)> {
    let (mut carrier, diagnostics) = truncated_observation_carrier(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
        lookahead,
        period_lookahead,
    )?;
    LatentPrior::new(
        model,
        schedule.group_count(),
        period_schedule.map_or(0, SubjectPeriodSchedule::group_count),
    )?
    .add_to_carrier(latent, &mut carrier)?;
    Ok((carrier, diagnostics))
}

/// The observation term of [`truncated_carrier`]: value, truncated gradient and truncated Hessian
/// over the latent vector with no prior, which the caller adds in the basis it works in (issue
/// #280, [`crate::prior_whitening`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn truncated_observation_carrier(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    lookahead: usize,
    period_lookahead: usize,
) -> Result<(SubjectModeCarrier, WashoutDiagnostics)> {
    crate::hidden_markov::reject_arrow_structured(model, "truncated_carrier")?;
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();
    let kappa_groups = schedule.group_count();
    let n = latent.len();
    let pass = occasion_aware_second_order_pass(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
        DerivativeScope::Truncated {
            lookahead,
            period_lookahead,
        },
    )?;
    let mut observation_nll = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    let mut data_information_diagonal = vec![0.0; n];
    let mut predictions = Vec::with_capacity(pass.records.len());
    let mut endpoints = crate::objective_decomposition::EndpointTerms::new(model.endpoints.len());
    for record in &pass.records {
        predictions.push(record.prediction.clone());
        let slots: Vec<(usize, usize)> = record
            .global_slots(q, r, s, kappa_groups)
            .into_iter()
            .enumerate()
            .filter_map(|(local, global)| global.map(|global| (local, global)))
            .collect();
        if !matches!(
            record.prediction.record_state,
            PredictionRecordState::Missing | PredictionRecordState::Excluded
        ) {
            let weight = record
                .prediction
                .fisher_weight(model.endpoint_residual(record.prediction.endpoint))?;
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
        let Some((record_nll, d1, d2, scale)) = record_nll_derivatives(
            &record.prediction,
            model.endpoint_residual(record.prediction.endpoint),
        )?
        else {
            continue;
        };
        observation_nll += record_nll;
        endpoints.record(record.prediction.endpoint, record_nll);
        // The sensitivities in the units the record's derivatives are held in (issue #356).
        let record_gradient = crate::in_record_units(&record.dual.gradient, scale);
        let record_hessian = crate::square_in_record_units(&record.dual.hessian, scale);
        for &(i, si) in &slots {
            gradient[si] += d1 * record_gradient[i];
            for &(j, sj) in &slots {
                hessian[si][sj] +=
                    d2 * (record_gradient[i] * record_gradient[j]) + d1 * record_hessian[i][j];
            }
        }
    }
    Ok((
        SubjectModeCarrier {
            conditional_nll: observation_nll,
            gradient,
            hessian,
            predictions,
            endpoints,
        },
        WashoutDiagnostics {
            dropped_carry_over_sensitivity: pass.dropped_carry_over_sensitivity,
            normalized_dropped_carry_over_sensitivity: pass
                .normalized_dropped_carry_over_sensitivity,
            data_information_diagonal,
        },
    ))
}

/// Schur-complement linear algebra for an arrow-shaped matrix: eta block of size `q` (always the
/// leading `[0, q)` global indices) first, then one leaf per group, each an explicit list of
/// global column/row indices (`block_indices`, zero allowed) that couples only to the eta block.
/// Entries coupling two different leaves are never read — callers must supply a matrix where they
/// are zero. A leaf's indices need not be contiguous: issue #81 Stage 2a phase 5b uses this to let
/// one occasion group's leaf carry its own kappa slots *and* every period group nested in it
/// (scattered after the *entire* kappa block in true global storage, `period_slot_map`'s
/// convention) as one dense block, without permuting the caller's own global latent order.
/// Variable leaf sizes also let a shrink projection remove some coordinates of a group (issue #52
/// Stage 2 composition) without losing the arrow shape.
pub(crate) struct ArrowSchur {
    pub q: usize,
    pub block_indices: Vec<Vec<usize>>,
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
    /// One leaf per size in `block_sizes`, each occupying its own contiguous global range
    /// immediately after the previous leaf's own (starting right after eta at `q`) — the
    /// pre-issue-#81-Stage-2a-phase-5b addressing, generalized to non-uniform leaf sizes. Used
    /// directly by `group_occasion_execution.rs` (issue #81 axis 1 item C): a group-hub's own
    /// leaves are its member subjects' own occasion/period-extended latent blocks, which
    /// naturally vary in width (subjects have different occasion/period counts) — the reference
    /// shape `schur_step_and_logdet_match_a_dense_cholesky_of_the_same_arrow_matrix` and friends
    /// already checked the general (index-list) math against, now load-bearing rather than only a
    /// test fixture.
    pub(crate) fn contiguous(q: usize, block_sizes: Vec<usize>) -> Self {
        let mut offset = q;
        let block_indices = block_sizes
            .into_iter()
            .map(|size| {
                let indices: Vec<usize> = (offset..offset + size).collect();
                offset += size;
                indices
            })
            .collect();
        Self { q, block_indices }
    }

    /// `k` kappa blocks of size `r` each, occupying the contiguous global range right after eta
    /// (`[q, q + r·k)`) — the pre-issue-#81-Stage-2a-phase-5b, occasion-only shape; exactly what
    /// [`Self::nested_with_period`] degenerates to when every group's `periods_in_group` entry is
    /// empty. Kept as the simple reference case tests check that degeneration against, since no
    /// production path calls it directly anymore.
    #[allow(dead_code)]
    pub(crate) fn uniform(q: usize, r: usize, k: usize) -> Self {
        Self::contiguous(q, vec![r; k])
    }

    /// One leaf per occasion group `g`: its own `r`-wide kappa range, extended with the `s`-wide
    /// global range of every period group `periods_in_group[g]` names (issue #81 Stage 2a phase
    /// 5b) — `q + r·kappa_groups + period_group·s .. + s`, `period_slot_map`'s own convention for
    /// where a period group's slots sit in true global storage. `periods_in_group` all empty
    /// degenerates to exactly [`Self::uniform`]'s leaves.
    pub(crate) fn nested_with_period(
        q: usize,
        r: usize,
        kappa_groups: usize,
        s: usize,
        periods_in_group: &[Vec<usize>],
    ) -> Self {
        let block_indices = (0..kappa_groups)
            .map(|g| {
                let mut indices: Vec<usize> = (q + g * r..q + (g + 1) * r).collect();
                for &period_group in periods_in_group.get(g).into_iter().flatten() {
                    let period_base = q + r * kappa_groups + period_group * s;
                    indices.extend(period_base..period_base + s);
                }
                indices
            })
            .collect();
        Self { q, block_indices }
    }

    fn dimension(&self) -> usize {
        self.q + self.block_indices.iter().map(Vec::len).sum::<usize>()
    }

    /// Factors `matrix + damping·I` blockwise on the schedule the dense
    /// `mantra_model::cholesky_with_damping_floor` runs (`mantra_model::factor_with_damping_floor`,
    /// the one definition of it): no damping first, then the whole matrix's Gershgorin floor with
    /// ×10 backoff. Uniform damping keeps the arrow shape,
    /// and `matrix + λI` is positive definite exactly when every damped `D_g` and the resulting
    /// Schur complement are, so the step equals the dense damped Cholesky's. Damping
    /// each block by its own floor instead would leave a 1×1 indefinite block at `1e-8` and blow the
    /// step up. For a Newton step only: the curvature terms are read from [`Self::factor_damped`]
    /// with no damping, or not at all.
    fn factor(&self, matrix: &[Vec<f64>]) -> Result<ArrowFactors> {
        self.require_dimension(matrix)?;
        mantra_model::factor_with_damping_floor(matrix, &mut 0.0, 1.0, |damping| {
            self.factor_damped(matrix, damping)
        })?
        .ok_or_else(|| {
            MantraError::Numerical("arrow matrix is not positive definite after damping".into())
        })
    }

    fn require_dimension(&self, matrix: &[Vec<f64>]) -> Result<()> {
        if matrix.len() != self.dimension() {
            return Err(MantraError::Validation(format!(
                "arrow matrix has dimension {}, expected q + Σ block sizes = {}",
                matrix.len(),
                self.dimension()
            )));
        }
        Ok(())
    }

    /// `None` when `matrix + damping·I` is not positive definite.
    fn factor_damped(&self, matrix: &[Vec<f64>], damping: f64) -> Result<Option<ArrowFactors>> {
        let q = self.q;
        let k = self.block_indices.len();
        let mut s: Vec<Vec<f64>> = (0..q).map(|i| matrix[i][..q].to_vec()).collect();
        for (i, row) in s.iter_mut().enumerate() {
            row[i] += damping;
        }
        let mut d_lower = Vec::with_capacity(k);
        let mut w = Vec::with_capacity(k);
        for group in 0..k {
            let indices = &self.block_indices[group];
            let r = indices.len();
            if r == 0 {
                // A block screened away entirely: nothing to eliminate.
                d_lower.push(Vec::new());
                w.push(vec![Vec::new(); q]);
                continue;
            }
            let d: Vec<Vec<f64>> = indices
                .iter()
                .enumerate()
                .map(|(local_a, &global_a)| {
                    let mut row: Vec<f64> = indices
                        .iter()
                        .map(|&global_b| matrix[global_a][global_b])
                        .collect();
                    row[local_a] += damping;
                    row
                })
                .collect();
            let Ok(lower) = mantra_model::cholesky(&d) else {
                return Ok(None);
            };
            // Column j of W_g solves D_g x = (column j of B_gᵀ) = row j of B_g, gathered at this
            // leaf's own global indices.
            let columns: Vec<Vec<f64>> = (0..q)
                .map(|j| {
                    let gathered: Vec<f64> = indices
                        .iter()
                        .map(|&global_a| matrix[j][global_a])
                        .collect();
                    solve_cholesky(&lower, &gathered)
                })
                .collect::<Result<_>>()?;
            for (i, row) in s.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    let b_i: Vec<f64> = indices
                        .iter()
                        .map(|&global_a| matrix[i][global_a])
                        .collect();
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
    /// Full global-order output (length `self.dimension()`), not a compact "eta then block 0 then
    /// block 1..." vector: issue #81 Stage 2a phase 5b's nested leaves are not contiguous in true
    /// global storage, so each leaf's own delta is scattered directly to its own global indices.
    /// For every pre-phase-5b caller (contiguous leaves from [`Self::uniform`]) this is the same
    /// vector the old compact form was, bit for bit.
    fn newton_step(&self, hessian: &[Vec<f64>], gradient: &[f64]) -> Result<Vec<f64>> {
        let factors = self.factor(hessian)?;
        self.solve_with(&factors, hessian, gradient)
    }

    fn curvature_terms(
        &self,
        hessian: &[Vec<f64>],
        vectors: &[Vec<f64>],
    ) -> Result<Option<CurvatureTerms>> {
        self.require_dimension(hessian)?;
        // The matrix itself, undamped: a term of a shifted matrix is not the block's.
        let Some(factors) = self.factor_damped(hessian, 0.0)? else {
            return Ok(None);
        };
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
        let inverse_quadratic_forms = vectors
            .iter()
            .map(|vector| {
                let solved = self.solve_with(&factors, hessian, vector)?;
                Ok(vector.iter().zip(&solved).map(|(a, b)| a * b).sum())
            })
            .collect::<Result<_>>()?;
        Ok(Some(CurvatureTerms {
            log_determinant: blocks + schur,
            inverse_quadratic_forms,
        }))
    }
}

impl ArrowSchur {
    /// `(hessian + damping·I)⁻¹ gradient` from `factors` (those of `hessian`, with whatever
    /// damping [`Self::factor`] needed).
    fn solve_with(
        &self,
        factors: &ArrowFactors,
        hessian: &[Vec<f64>],
        gradient: &[f64],
    ) -> Result<Vec<f64>> {
        let q = self.q;
        let mut rhs_eta = gradient[..q].to_vec();
        let mut y: Vec<Vec<f64>> = Vec::with_capacity(self.block_indices.len());
        for (group, indices) in self.block_indices.iter().enumerate() {
            let gathered: Vec<f64> = indices.iter().map(|&global_a| gradient[global_a]).collect();
            let y_g = solve_cholesky(&factors.d_lower[group], &gathered)?;
            for (i, value) in rhs_eta.iter_mut().enumerate() {
                let b_i: Vec<f64> = indices
                    .iter()
                    .map(|&global_a| hessian[i][global_a])
                    .collect();
                *value -= b_i.iter().zip(&y_g).map(|(b, x)| b * x).sum::<f64>();
            }
            y.push(y_g);
        }
        let x_eta = if q == 0 {
            Vec::new()
        } else {
            solve_cholesky(&factors.s_lower, &rhs_eta)?
        };
        let mut step = vec![0.0; self.dimension()];
        step[..q].copy_from_slice(&x_eta);
        for (group, indices) in self.block_indices.iter().enumerate() {
            for (a, &global_a) in indices.iter().enumerate() {
                let correction: f64 = factors.w[group]
                    .iter()
                    .zip(&x_eta)
                    .map(|(column, x)| column[a] * x)
                    .sum();
                step[global_a] = y[group][a] - correction;
            }
        }
        Ok(step)
    }
}

/// How `block_elimination` steps towards the zero of its washout-truncated gradient `F`
/// (issue #52 Stage 2). Both search for the same point, so a converged search reports the same
/// mode and Laplace value (up to the search tolerance) whichever is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockSearchDirection {
    /// `H_trunc⁻¹ F`, with `H_trunc` the arrow-shaped truncated Hessian: dual width `q + r`. It is
    /// not `F`'s Jacobian — it drops how each kappa moves later occasions' records through
    /// carry-over — so on data far from the model's profile it can fail to lower `‖F‖` at all.
    TruncatedHessian,
    /// `J⁻¹ F`, with `J` `F`'s Jacobian from a lookahead-1 pass (dual width `q + 2r`,
    /// [`truncated_gradient_jacobian_carrier`]): it keeps each kappa's carry-over into the next
    /// occasion segment and misses only carry-over two or more segments ahead.
    LookaheadJacobian,
}

/// For each occasion group `0..kappa_groups`, the sorted, deduplicated list of *global* period-
/// group indices actually observed among this subject's own records (issue #81 Stage 2a phase
/// 5b) — read directly off `(occasion_schedule.record_group, period_schedule.record_period_group)`
/// rather than reasoned from occasion-instance/ordinal structure, so it is correct under
/// `PooledByKey` sharing (where several ordinal occasion instances share one group) without its
/// own separate case: an occasion group's own leaf, in [`ArrowSchur::nested_with_period`], must
/// carry *every* period group any of its records ever belongs to. `period_schedule = None`
/// returns `kappa_groups` empty lists.
pub(crate) fn periods_nested_in_group(
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    kappa_groups: usize,
) -> Vec<Vec<usize>> {
    let mut periods_in_group: Vec<std::collections::BTreeSet<usize>> =
        vec![std::collections::BTreeSet::new(); kappa_groups];
    if let Some(period_schedule) = period_schedule {
        for (&group, &period_group) in schedule
            .record_group
            .iter()
            .zip(&period_schedule.record_period_group)
        {
            periods_in_group[group].insert(period_group);
        }
    }
    periods_in_group
        .into_iter()
        .map(|set| set.into_iter().collect())
        .collect()
}

/// Runs `block_elimination` for one subject (issue #52 Stage 2): a Newton search for a zero of the
/// washout-truncated gradient (gradient-norm merit, step from `direction`), then the Laplace value
/// from the exact conditional NLL there and the truncated Hessian's Schur-complement `logdet`.
/// `period_schedule` (issue #81 Stage 2a phase 5b/5c) extends both directions to a period-block
/// model: `TruncatedHessian` with one nested arrow leaf per occasion group
/// ([`periods_nested_in_group`], [`ArrowSchur::nested_with_period`]); `LookaheadJacobian` by
/// falling back to `EstimatingEquationJacobian`'s dense solve rather than its block-forward-
/// substitution fast path (`EstimatingEquationJacobian::uniform`'s own doc comment) — both solve
/// the same system, so this is an interim cost, not correctness, limitation.
///
/// A search that ends where the truncated Hessian has no Cholesky factor has no Laplace value
/// and is an error here; [`search_subject_occasion_aware_block_elimination`] returns what it
/// found instead.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_subject_occasion_aware_block_elimination(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    direction: BlockSearchDirection,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<BlockEliminationResult> {
    search_subject_occasion_aware_block_elimination(
        model,
        subject,
        schedule,
        period_schedule,
        direction,
        tolerance,
        max_iterations,
        generic_ode_solver,
    )?
    .map_err(|stopped| stopped.error())
}

/// [`evaluate_subject_occasion_aware_block_elimination`], with a search that has no Laplace
/// term returned as what it is (its mode, why it stopped, what the truncation dropped) and not
/// as an error: the composed treatment falls back on it for the reason the search itself gives.
#[allow(clippy::too_many_arguments)]
pub fn search_subject_occasion_aware_block_elimination(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    direction: BlockSearchDirection,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<std::result::Result<BlockEliminationResult, BlockSearchWithoutLaplaceTerm>> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();
    let k = schedule.group_count();
    let m = period_schedule.map_or(0, SubjectPeriodSchedule::group_count);
    let n = q + r * k + s * m;
    let periods_in_group = periods_nested_in_group(schedule, period_schedule, k);
    let arrow = ArrowSchur::nested_with_period(q, r, k, s, &periods_in_group);
    // The search runs in the basis where the prior is the identity (issue #280). Its factor is
    // block diagonal over the eta, occasion and period blocks, so the whitened Hessian keeps the
    // arrow shape and the whitened Jacobian its block structure. The trust region still bounds
    // the step in latent coordinates, each by its own prior standard deviation. The coordinates
    // are the search's own (`PriorWhitening::for_search`), a diagonal rescaling that keeps both.
    let whitening = occasion_prior_whitening(model, schedule, period_schedule)?.for_search();
    let lift = |step: &[f64]| whitening.latent(step);
    let trust_region = TrustRegion {
        caps: TrustRegion::from_prior(model, k, m).caps,
        lift: Some(&lift),
    };
    // The truncated gradient's norm with respect to the latent vector: what the search stops
    // on and its merits compare, as before the search moved basis.
    let latent_norm = |gradient: &[f64]| whitening.latent_gradient_norm(gradient);
    let outcome = match direction {
        BlockSearchDirection::TruncatedHessian => newton_mode_search(
            |z| {
                let (observation, _) = washout_truncated_observation_carrier(
                    model,
                    subject,
                    schedule,
                    period_schedule,
                    &whitening.latent(z),
                    generic_ode_solver,
                )?;
                Ok(whitening.conditional_carrier(z, observation))
            },
            vec![0.0; n],
            tolerance,
            max_iterations,
            &arrow,
            LineSearchMerit::GradientNorm,
            Some(&trust_region),
            &latent_norm,
        )?,
        BlockSearchDirection::LookaheadJacobian => newton_mode_search(
            |z| {
                Ok(whitening.estimating_equation_carrier(
                    z,
                    truncated_gradient_jacobian_observation_carrier(
                        model,
                        subject,
                        schedule,
                        period_schedule,
                        &whitening.latent(z),
                        generic_ode_solver,
                    )?,
                ))
            },
            vec![0.0; n],
            tolerance,
            max_iterations,
            &EstimatingEquationJacobian::uniform(schedule, q, r, s > 0),
            LineSearchMerit::GradientNormOrObjectiveValue,
            Some(&trust_region),
            &latent_norm,
        )?,
    };
    // The Laplace value always pairs the exact NLL with the arrow `logdet` of the truncated Hessian,
    // re-evaluated at the mode (for `TruncatedHessian` this is the search's own last carrier).
    let mode = whitening.latent(&outcome.point);
    let (observation, diagnostics) = washout_truncated_observation_carrier(
        model,
        subject,
        schedule,
        period_schedule,
        &mode,
        generic_ode_solver,
    )?;
    let prior = crate::objective_decomposition::leveled(
        &whitening.block_prior_nll(&outcome.point),
        q,
        r * schedule.group_count(),
        crate::objective_decomposition::PriorParts::Both,
    );
    let carrier = whitening.conditional_carrier(&outcome.point, observation);
    // The truncated Hessian at a root of the truncated equation is not the Hessian of an
    // objective at its minimum: nothing makes it positive definite there, and where it is not
    // the block has no Laplace term.
    let Some(LaplaceTerms {
        log_determinant: logdet,
        posterior_variance,
    }) = whitening.laplace_terms(&arrow, &carrier.hessian)?
    else {
        return Ok(Err(BlockSearchWithoutLaplaceTerm {
            mode,
            iterations: outcome.iterations,
            converged: outcome.converged,
            termination: outcome.termination,
            gradient_norm: outcome.gradient_norm,
            dropped_carry_over_sensitivity: diagnostics.dropped_carry_over_sensitivity,
            normalized_dropped_carry_over_sensitivity: diagnostics
                .normalized_dropped_carry_over_sensitivity,
        }));
    };
    let laplace_nll = laplace_nll_from(carrier.conditional_nll, logdet, n);
    // The data terms are each record's exact term; only the correction is the truncated Hessian's.
    let objective_decomposition = crate::objective_decomposition::latent_decomposition(
        model,
        subject,
        &carrier.endpoints,
        &prior,
        logdet,
        n,
        Some(crate::objective_decomposition::CorrectionCarrier::BlockEliminationTruncated),
        carrier.conditional_nll,
        laplace_nll,
    )?;
    Ok(Ok(BlockEliminationResult {
        objective_decomposition: Some(Box::new(objective_decomposition)),
        laplace_nll,
        hessian_log_determinant: logdet,
        conditional_nll: carrier.conditional_nll,
        mode,
        posterior_variance,
        iterations: outcome.iterations,
        converged: outcome.converged,
        termination: outcome.termination,
        gradient_norm: outcome.gradient_norm,
        sensitivity_width: direction_sensitivity_width(direction, q, r, s),
        full_latent_dimension: n,
        dropped_carry_over_sensitivity: diagnostics.dropped_carry_over_sensitivity,
        normalized_dropped_carry_over_sensitivity: diagnostics
            .normalized_dropped_carry_over_sensitivity,
    }))
}

/// The widest dual a block search with `direction` propagates. `s` (issue #81 Stage 2a phase 5b)
/// is the period tail's own width at `period_lookahead = 0` — every production block search stays
/// at that default (issue #81 Stage 2a phase 7 only widens the period window in
/// `composed_latent_treatment`'s own recheck passes, which report their width separately), so this
/// reported number is unaffected by the period window's now-real ability to widen. `0` degenerates
/// exactly to the pre-phase-5b widths.
pub(crate) fn direction_sensitivity_width(
    direction: BlockSearchDirection,
    q: usize,
    r: usize,
    s: usize,
) -> usize {
    match direction {
        BlockSearchDirection::TruncatedHessian => q + r + s,
        BlockSearchDirection::LookaheadJacobian => q + 2 * r + s,
    }
}

/// The exact conditional NLL, the washout-truncated gradient `F` (as `gradient`), and `F`'s
/// Jacobian from a lookahead-1 pass (as `hessian`, **not symmetric**) over the full latent vector
/// (issue #52 Stage 2).
///
/// `F` sums each record's derivative over the eta slots and its *own* group's kappa slots only,
/// exactly as the lookahead-0 pass does (the own block of a truncated dual never depends on the
/// lookahead). Its Jacobian row for such a slot differentiates that same term with respect to every
/// live slot, `Σ d2·s_a·s_b + d1·s_ab`, so it also sees the previous segment's kappa through
/// carry-over, which the arrow Hessian drops. The prior is added to both. Only carry-over two or
/// more segments back is missing.
#[cfg(test)]
pub(crate) fn truncated_gradient_jacobian_carrier(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    let mut carrier = truncated_gradient_jacobian_observation_carrier(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
    )?;
    LatentPrior::new(
        model,
        schedule.group_count(),
        period_schedule.map_or(0, SubjectPeriodSchedule::group_count),
    )?
    .add_to_carrier(latent, &mut carrier)?;
    Ok(carrier)
}

/// The observation term of [`truncated_gradient_jacobian_carrier`], with no prior (issue #280).
pub(crate) fn truncated_gradient_jacobian_observation_carrier(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    crate::hidden_markov::reject_arrow_structured(model, "truncated_gradient_jacobian_carrier")?;
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();
    let kappa_groups = schedule.group_count();
    let n = latent.len();
    let pass = occasion_aware_second_order_pass(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
        DerivativeScope::Truncated {
            lookahead: 1,
            period_lookahead: 0,
        },
    )?;
    let mut observation_nll = 0.0;
    let mut gradient = vec![0.0; n];
    let mut jacobian = vec![vec![0.0; n]; n];
    let mut predictions = Vec::with_capacity(pass.records.len());
    let mut endpoints = crate::objective_decomposition::EndpointTerms::new(model.endpoints.len());
    for record in &pass.records {
        predictions.push(record.prediction.clone());
        // The period tail (issue #81 Stage 2a phase 5c) always sits after the *entire* kappa
        // window (both live positions), which is already `>= own_start` below — period never
        // carries its own lookahead, so its own row is always "own", never "carried older",
        // exactly like the newest kappa slot's.
        let own_start = q + r * record.live_groups.len().saturating_sub(1);
        let slots: Vec<(usize, usize)> = record
            .global_slots(q, r, s, kappa_groups)
            .into_iter()
            .enumerate()
            .filter_map(|(local, global)| global.map(|global| (local, global)))
            .collect();
        let Some((record_nll, d1, d2, scale)) = record_nll_derivatives(
            &record.prediction,
            model.endpoint_residual(record.prediction.endpoint),
        )?
        else {
            continue;
        };
        observation_nll += record_nll;
        endpoints.record(record.prediction.endpoint, record_nll);
        // The sensitivities in the units the record's derivatives are held in (issue #356).
        let record_gradient = crate::in_record_units(&record.dual.gradient, scale);
        let record_hessian = crate::square_in_record_units(&record.dual.hessian, scale);
        for &(i, si) in slots.iter().filter(|(i, _)| *i < q || *i >= own_start) {
            gradient[si] += d1 * record_gradient[i];
            for &(j, sj) in &slots {
                jacobian[si][sj] +=
                    d2 * (record_gradient[i] * record_gradient[j]) + d1 * record_hessian[i][j];
            }
        }
    }
    Ok(SubjectModeCarrier {
        conditional_nll: observation_nll,
        gradient,
        hessian: jacobian,
        predictions,
        endpoints,
    })
}

/// Linear algebra for the Newton step `J⁻¹F` of [`truncated_gradient_jacobian_carrier`]'s
/// non-symmetric Jacobian: eta block of size `q` first, then one kappa block per group (sizes
/// `block_sizes`, zero allowed).
///
/// When each occasion segment's group is newer than the one before it (`structured`), a record's
/// row block only reaches earlier kappa blocks, so the kappa part `D` is block lower triangular
/// and the step is a forward substitution over the blocks plus a `q × q` Schur complement
/// `S = A − B D⁻¹ C`: cost linear in the block count up to the forward sums. Otherwise (a pooled
/// group recurring after a newer one) it is a dense LU of the whole matrix. Both solve the same
/// system. A singular matrix is retried as `J + λI` with the arrow solve's damping schedule.
///
/// It has no `logdet`: `J` is a search direction, not a curvature.
pub(crate) struct EstimatingEquationJacobian {
    pub q: usize,
    pub block_sizes: Vec<usize>,
    pub structured: bool,
}

impl EstimatingEquationJacobian {
    /// `has_period` (issue #81 Stage 2a phase 5c) forces the dense LU fallback
    /// (`structured: false`) rather than the block-forward-substitution fast path: a period
    /// group's own rho slots sit after the *entire* kappa window in true global storage, not
    /// contiguous with their own nested occasion's kappa block, so the fast path's "earlier
    /// columns are a contiguous range" assumption does not hold. The dense fallback solves
    /// exactly the same system — see [`Self::solve_damped`]'s own doc comment — so this is an
    /// interim cost limitation, not a correctness one; `false` reproduces the pre-phase-5c
    /// behavior exactly.
    pub(crate) fn uniform(
        schedule: &SubjectOccasionSchedule,
        q: usize,
        r: usize,
        has_period: bool,
    ) -> Self {
        Self {
            q,
            block_sizes: vec![r; schedule.group_count()],
            structured: segment_groups_increase(schedule) && !has_period,
        }
    }

    fn block_offset(&self, group: usize) -> usize {
        self.q + self.block_sizes[..group].iter().sum::<usize>()
    }

    /// `None` when `matrix + damping·I` is numerically singular.
    fn solve_damped(&self, matrix: &[Vec<f64>], rhs: &[f64], damping: f64) -> Option<Vec<f64>> {
        let n = rhs.len();
        let damped = |i: usize, j: usize| matrix[i][j] + if i == j { damping } else { 0.0 };
        if !self.structured {
            let full: Vec<Vec<f64>> = (0..n)
                .map(|i| (0..n).map(|j| damped(i, j)).collect())
                .collect();
            return lu_solve(&full, rhs);
        }
        let q = self.q;
        let k = self.block_sizes.len();
        // Forward substitution of D X = Y column by column, for Y = rhs_κ and each column of C.
        let forward = |columns: &[Vec<f64>]| -> Option<Vec<Vec<f64>>> {
            let mut solved: Vec<Vec<f64>> = vec![Vec::with_capacity(n - q); columns.len()];
            for group in 0..k {
                let offset = self.block_offset(group);
                let size = self.block_sizes[group];
                if size == 0 {
                    continue;
                }
                let block: Vec<Vec<f64>> = (0..size)
                    .map(|a| (0..size).map(|b| damped(offset + a, offset + b)).collect())
                    .collect();
                for (column, out) in columns.iter().zip(solved.iter_mut()) {
                    let local: Vec<f64> = (0..size)
                        .map(|a| {
                            column[offset - q + a]
                                - (q..offset)
                                    .map(|j| matrix[offset + a][j] * out[j - q])
                                    .sum::<f64>()
                        })
                        .collect();
                    out.extend(lu_solve(&block, &local)?);
                }
            }
            Some(solved)
        };
        let mut columns: Vec<Vec<f64>> = (0..q)
            .map(|j| (q..n).map(|i| matrix[i][j]).collect())
            .collect();
        columns.push(rhs[q..].to_vec());
        let solved = forward(&columns)?;
        let (y, z) = solved.split_at(q);
        let z = &z[0];
        let b_dot = |i: usize, vector: &[f64]| -> f64 {
            (q..n).map(|j| matrix[i][j] * vector[j - q]).sum()
        };
        let schur: Vec<Vec<f64>> = (0..q)
            .map(|i| (0..q).map(|j| damped(i, j) - b_dot(i, &y[j])).collect())
            .collect();
        let eta_rhs: Vec<f64> = (0..q).map(|i| rhs[i] - b_dot(i, z)).collect();
        let eta = lu_solve(&schur, &eta_rhs)?;
        let mut step = eta.clone();
        step.extend((0..n - q).map(|a| z[a] - (0..q).map(|j| y[j][a] * eta[j]).sum::<f64>()));
        Some(step)
    }
}

impl ModeLinearAlgebra for EstimatingEquationJacobian {
    /// A Jacobian of an estimating equation is a search direction, not a curvature: its step
    /// falls back to damping in its own unit and is never bounded as an indefinite curvature's.
    fn is_indefinite_curvature(&self, _jacobian: &[Vec<f64>]) -> Result<bool> {
        Ok(false)
    }

    fn newton_step(&self, jacobian: &[Vec<f64>], gradient: &[f64]) -> Result<Vec<f64>> {
        let descends =
            |step: &[f64]| gradient.iter().zip(step).map(|(g, s)| g * s).sum::<f64>() > 0.0;
        if let Some(step) = self.solve_damped(jacobian, gradient, 0.0) {
            if descends(&step) {
                return Ok(step);
            }
        }
        let scale = jacobian
            .iter()
            .flatten()
            .fold(0.0_f64, |max, value| max.max(value.abs()));
        // The damping starts at `1e-8` of the Jacobian's largest entry: a fraction of the
        // matrix, in its own unit (issue #278). Floored at an absolute one it was `1e-8` beside
        // a Jacobian of any smaller scale, which is no damping of a matrix in large units and
        // the whole of one in small units. A Jacobian that is entirely zero has no scale of
        // its own and takes one.
        let unit = if scale > 0.0 && scale.is_finite() {
            scale
        } else {
            1.0
        };
        let mut damping = 1e-8 * unit;
        for _ in 0..24 {
            if let Some(step) = self.solve_damped(jacobian, gradient, damping) {
                if descends(&step) {
                    return Ok(step);
                }
            }
            damping *= 10.0;
        }
        Err(MantraError::Numerical(
            "estimating-equation Jacobian gives no descent direction after damping".into(),
        ))
    }

    fn curvature_terms(
        &self,
        _jacobian: &[Vec<f64>],
        _vectors: &[Vec<f64>],
    ) -> Result<Option<CurvatureTerms>> {
        Err(MantraError::Validation(
            "an estimating-equation Jacobian is a search direction, not a curvature: it has no \
             Laplace logdet and no posterior variance"
                .into(),
        ))
    }
}

/// Whether every occasion segment of `schedule` uses a newer group than the segment before it.
pub(crate) fn segment_groups_increase(schedule: &SubjectOccasionSchedule) -> bool {
    schedule
        .occasions
        .windows(2)
        .all(|pair| pair[0].group < pair[1].group)
}

/// Gaussian elimination with partial pivoting; `None` when a pivot is below `1e-14` of the
/// matrix's largest entry (or the matrix is all zero, or a value is not finite).
fn lu_solve(matrix: &[Vec<f64>], rhs: &[f64]) -> Option<Vec<f64>> {
    let n = rhs.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let scale = matrix
        .iter()
        .flatten()
        .fold(0.0_f64, |max, value| max.max(value.abs()));
    if !scale.is_finite() || scale == 0.0 {
        return None;
    }
    let mut rows: Vec<Vec<f64>> = matrix
        .iter()
        .zip(rhs)
        .map(|(row, value)| {
            let mut augmented = row.clone();
            augmented.push(*value);
            augmented
        })
        .collect();
    for column in 0..n {
        let pivot =
            (column..n).max_by(|&a, &b| rows[a][column].abs().total_cmp(&rows[b][column].abs()))?;
        if rows[pivot][column].abs() <= 1e-14 * scale {
            return None;
        }
        rows.swap(column, pivot);
        let (upper, lower) = rows.split_at_mut(column + 1);
        let pivot_row = &upper[column];
        for row in lower.iter_mut() {
            let factor = row[column] / pivot_row[column];
            for (cell, pivot_cell) in row[column..].iter_mut().zip(&pivot_row[column..]) {
                *cell -= factor * pivot_cell;
            }
        }
    }
    let mut solution = vec![0.0; n];
    for i in (0..n).rev() {
        let tail: f64 = (i + 1..n).map(|j| rows[i][j] * solution[j]).sum();
        solution[i] = (rows[i][n] - tail) / rows[i][i];
    }
    solution
        .iter()
        .all(|value| value.is_finite())
        .then_some(solution)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iov_test_support::*;
    use crate::occasion_execution::{
        conditional_nll_occasion_aware_gradient_hessian,
        conditional_nll_occasion_aware_gradient_hessian_and_period,
        evaluate_subject_occasion_aware_laplace, DenseDampedCholesky, OccasionAwareLaplaceResult,
    };
    use crate::occasions::{build_subject_period_schedule, build_subject_schedule};
    use crate::ode::shift_kappa_blocks;
    use mantra_model::SecondOrderDual;
    use mantra_types::math;

    /// The diagonal of `H⁻¹` from the arrow factors: `ArrowSchur::inverse_quadratic_forms` on the
    /// unit vectors.
    fn arrow_posterior_variance(hessian: &[Vec<f64>], arrow: &ArrowSchur) -> Result<Vec<f64>> {
        let n = hessian.len();
        let units: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect();
        Ok(arrow
            .curvature_terms(hessian, &units)?
            .expect("a positive definite test matrix")
            .inverse_quadratic_forms)
    }

    /// Issue #52 Stage 3: the arrow factors' inverse quadratic forms must match a dense inversion
    /// of the same Hessian wherever η and κ are genuinely coupled (`B ≠ 0`) — a decoupled fixture
    /// would pass even with the `W_g S⁻¹ W_gᵀ` correction dropped entirely, so this fixture's
    /// `B = [1, 0.5]` is deliberately nonzero. The negative half shows that shortcut (`D_g⁻¹`
    /// alone) is not just theoretically incomplete but visibly wrong here.
    #[test]
    fn arrow_posterior_variance_matches_dense_inversion_under_real_eta_kappa_coupling() {
        // q = 1 eta, one kappa group of width 2: A = [5], B = [1, 0.5], D = [[4, 0.2], [0.2, 3]].
        let hessian = vec![
            vec![5.0, 1.0, 0.5],
            vec![1.0, 4.0, 0.2],
            vec![0.5, 0.2, 3.0],
        ];
        let arrow = ArrowSchur::uniform(1, 2, 1);
        let arrow_variance = arrow_posterior_variance(&hessian, &arrow).unwrap();
        let dense_variance =
            crate::posterior_variance::dense_posterior_variance_diagonal(&hessian).unwrap();
        assert_eq!(arrow_variance.len(), dense_variance.len());
        for (a, d) in arrow_variance.iter().zip(&dense_variance) {
            assert!(
                (a - d).abs() <= 1e-8 * d.abs().max(1.0),
                "arrow {arrow_variance:?} vs dense {dense_variance:?}"
            );
            assert!(*a >= 0.0, "posterior variance must be non-negative: {a}");
        }

        // Negative result: D_g⁻¹ alone (ignoring the eta-kappa coupling) diverges from the dense
        // reference on the kappa coordinates, by construction wherever B couples them to eta.
        let d = vec![vec![4.0, 0.2], vec![0.2, 3.0]];
        let d_lower = mantra_model::cholesky(&d).unwrap();
        let naive_kappa_variance =
            crate::posterior_variance::diagonal_of_inverse_from_cholesky(&d_lower).unwrap();
        let coupled_kappa_reference = &dense_variance[1..];
        let max_absolute_gap = naive_kappa_variance
            .iter()
            .zip(coupled_kappa_reference)
            .map(|(naive, reference)| (naive - reference).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_absolute_gap > 1e-3,
            "the D_g⁻¹-only shortcut should visibly diverge from the coupled reference: \
naive {naive_kappa_variance:?} vs reference {coupled_kappa_reference:?} (gap {max_absolute_gap})"
        );
    }

    /// Issue #52 Stage 2: the estimating equation has more than one root on sparse data at large
    /// `π`, and an unbounded Jacobian step from the prior mean can land in a far root's basin —
    /// where the search converges happily to a value several nats away from `joint_laplace`, and
    /// where *both* nats checks accept it, because their estimate is local to whatever root was
    /// reached. The prior trust region bounds each step to one prior standard deviation, so the
    /// search stays on the branch that starts at the prior mean.
    #[test]
    fn the_prior_trust_region_keeps_the_jacobian_search_off_a_far_root() {
        let plan = oral_ka_iov_plan(0.8);
        // Six doses, one sample each, every observation at twice the typical profile.
        let subject = oral_qd_subject(
            6,
            &[(0, 1.0), (1, 3.0), (2, 8.0), (3, 20.0), (4, 1.0), (5, 3.0)],
            2.0,
        );
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let (q, r, k) = (
            plan.eta_dimension(),
            plan.kappa_dimension(),
            schedule.group_count(),
        );
        assert_eq!(k, 6);
        let joint = evaluate_subject_occasion_aware_laplace(
            &plan,
            &subject,
            &schedule,
            1e-6,
            100,
            Default::default(),
        )
        .unwrap();
        let bounded = evaluate_subject_occasion_aware_block_elimination(
            &plan,
            &subject,
            &schedule,
            None,
            BlockSearchDirection::LookaheadJacobian,
            1e-6,
            100,
            Default::default(),
        )
        .unwrap();
        // The same search without the trust region, as `block_elimination` ran it before.
        let unbounded = crate::occasion_execution::newton_mode_search(
            |latent| {
                truncated_gradient_jacobian_carrier(
                    &plan,
                    &subject,
                    &schedule,
                    None,
                    latent,
                    Default::default(),
                )
            },
            vec![0.0; q + r * k],
            1e-6,
            100,
            &EstimatingEquationJacobian::uniform(&schedule, q, r, false),
            crate::occasion_execution::LineSearchMerit::GradientNormOrObjectiveValue,
            None,
            &crate::occasion_execution::euclidean_norm,
        )
        .unwrap();

        let excursion = |mode: &[f64]| mode[q..].iter().map(|v| v.abs()).fold(0.0, f64::max);
        assert!(
            unbounded.converged,
            "the unbounded search converges — to the wrong root"
        );
        assert!(
            excursion(&unbounded.point) > 2.0 * 0.8,
            "the unbounded search must leave its branch for this fixture to mean anything: {}",
            excursion(&unbounded.point)
        );
        let unbounded_error = (unbounded.carrier.conditional_nll - joint.conditional_nll).abs();
        assert!(
            unbounded_error > 1.0,
            "the far root must be clearly wrong: {unbounded_error}"
        );

        assert!(bounded.converged, "{:?}", bounded.termination);
        assert!(
            (bounded.laplace_nll - joint.laplace_nll).abs() < 0.1,
            "the bounded search must stay near joint_laplace: {} vs {}",
            bounded.laplace_nll,
            joint.laplace_nll
        );
        assert!(
            excursion(&bounded.mode) < excursion(&unbounded.point),
            "the bounded mode must stay closer to the prior mean: {} vs {}",
            excursion(&bounded.mode),
            excursion(&unbounded.point)
        );
    }

    fn block(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
    ) -> BlockEliminationResult {
        let result = evaluate_subject_occasion_aware_block_elimination(
            plan,
            subject,
            schedule,
            None,
            BlockSearchDirection::TruncatedHessian,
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
        let gradient: Vec<f64> = (0..n).map(|i| math::sin(i as f64 * 0.37)).collect();
        let arrow = ArrowSchur::uniform(q, r, k);
        let arrow_step = arrow.newton_step(&matrix, &gradient).unwrap();
        let dense_step = DenseDampedCholesky.newton_step(&matrix, &gradient).unwrap();
        for (a, d) in arrow_step.iter().zip(&dense_step) {
            assert!(
                (a - d).abs() < 1e-12,
                "arrow={arrow_step:?} dense={dense_step:?}"
            );
        }
        let arrow_terms = arrow.curvature_terms(&matrix, &[]).unwrap().unwrap();
        let dense_terms = DenseDampedCholesky
            .curvature_terms(&matrix, &[])
            .unwrap()
            .unwrap();
        let (arrow_logdet, dense_logdet) =
            (arrow_terms.log_determinant, dense_terms.log_determinant);
        assert!(
            (arrow_logdet - dense_logdet).abs() < 1e-12,
            "arrow={arrow_logdet} dense={dense_logdet}"
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn an_indefinite_arrow_matrix_steps_like_the_dense_cholesky_and_has_no_laplace_term() {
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
        // Issue #276: the step is the search's and may be damped; the Laplace term is the
        // block's and is not. Neither factorization returns a log-determinant or a quadratic
        // form of a matrix it had to shift.
        let units: Vec<Vec<f64>> = (0..4)
            .map(|i| (0..4).map(|j| f64::from(u8::from(i == j))).collect())
            .collect();
        assert!(arrow.curvature_terms(&matrix, &units).unwrap().is_none());
        assert!(DenseDampedCholesky
            .curvature_terms(&matrix, &units)
            .unwrap()
            .is_none());
        // Lifted above its negative diagonal entry the same matrix has both, and they agree.
        let mut lifted = matrix.clone();
        for (i, row) in lifted.iter_mut().enumerate() {
            row[i] += mantra_model::damping_floor(&matrix, 1.0);
        }
        let arrow_terms = arrow.curvature_terms(&lifted, &units).unwrap().unwrap();
        let dense_terms = DenseDampedCholesky
            .curvature_terms(&lifted, &units)
            .unwrap()
            .unwrap();
        assert!((arrow_terms.log_determinant - dense_terms.log_determinant).abs() < 1e-10);
        for (a, d) in arrow_terms
            .inverse_quadratic_forms
            .iter()
            .zip(&dense_terms.inverse_quadratic_forms)
        {
            assert!((a - d).abs() < 1e-10 * d.abs().max(1.0), "{a} vs {d}");
        }
    }

    #[test]
    fn a_single_occasion_truncated_carrier_equals_the_full_carrier_bit_for_bit() {
        let plan = clearance_plan(Kernel::Analytical);
        let subject = repeated_occasions_subject(1, 24.0, 6);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let latent = [0.1, -0.2];
        let (truncated, dropped) = washout_truncated_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
        )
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
        let (truncated, dropped) = washout_truncated_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
        )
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

    /// Issue #81 Stage 2a phase 5b: a single occasion holding a single period — no carry-over of
    /// any kind is possible — makes `washout_truncated_carrier` exactly equal the full carrier,
    /// one tier deeper than [`a_single_occasion_truncated_carrier_equals_the_full_carrier_bit_for_bit`].
    #[test]
    fn a_single_occasion_single_period_truncated_carrier_equals_the_full_carrier_bit_for_bit() {
        let plan = iv_iov_period_plan(
            Kernel::Analytical,
            0.2,
            0.3,
            0.25,
            Residual::Proportional(0.1),
        );
        let subject = period_iv_subject(1, 24.0, 6);
        let occasion_schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        assert_eq!(occasion_schedule.group_count(), 1);
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &plan.period_block.as_ref().unwrap().rule,
            &subject,
        )
        .unwrap();
        assert_eq!(period_schedule.group_count(), 1);
        let latent = [0.1, -0.2, 0.15];
        let (truncated, dropped) = washout_truncated_carrier(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            Default::default(),
        )
        .unwrap();
        let full = conditional_nll_occasion_aware_gradient_hessian_and_period(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            Default::default(),
        )
        .unwrap();
        assert!(dropped.dropped_carry_over_sensitivity.is_empty());
        assert_eq!(truncated.conditional_nll, full.conditional_nll);
        assert_eq!(truncated.gradient, full.gradient);
        assert_eq!(truncated.hessian, full.hessian);
    }

    /// Issue #81 Stage 2a phase 7: before this phase, a period-only switch contributed *no* entry
    /// at all to `dropped_carry_over_sensitivity` — the exact gap `composed_latent_treatment`'s
    /// module doc named ("a subject with real, uncaptured period-to-period carry-over reports a
    /// clean check"). Four doses an hour apart (much shorter than this model's ~3.5 h half-life,
    /// so real carry-over survives every switch) give one occasion switch (dose 2) and two
    /// period-only switches (doses 1 and 3, issue #81's own `every_nth: 2` occasion / every-dose
    /// period fixture). At the production default (`washout_truncated_carrier`, `lookahead =
    /// period_lookahead = 0`) every one of the three switches now reports its own dropped-
    /// sensitivity entry, and the two period-only ones are genuinely nonzero — not just present,
    /// but actually flagging the carry-over a naive "period never needs a check" reading would
    /// miss.
    #[test]
    fn a_period_only_switch_reports_its_own_nonzero_dropped_carry_over_sensitivity() {
        let plan = iv_iov_period_plan(
            Kernel::Analytical,
            0.2,
            0.3,
            0.25,
            Residual::Proportional(0.1),
        );
        let subject = period_iv_subject(4, 1.0, 3);
        let occasion_schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        assert_eq!(occasion_schedule.group_count(), 2);
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &plan.period_block.as_ref().unwrap().rule,
            &subject,
        )
        .unwrap();
        assert_eq!(period_schedule.group_count(), 4);
        let latent = [0.1, -0.15, 0.2, 0.1, -0.2, 0.15, -0.1];
        let (_, diagnostics) = washout_truncated_carrier(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            Default::default(),
        )
        .unwrap();
        // Before issue #81 Stage 2a phase 7 this vector held exactly 1 entry (the occasion switch
        // at dose 2 only) — the two period-only switches (doses 1 and 3) were invisible to it.
        assert_eq!(
            diagnostics.dropped_carry_over_sensitivity.len(),
            3,
            "expected one entry per switch (occasion or period-only): {:?}",
            diagnostics.dropped_carry_over_sensitivity
        );
        assert_eq!(
            diagnostics.normalized_dropped_carry_over_sensitivity.len(),
            3
        );
        // Every switch, including both period-only ones, reports a genuinely nonzero normalized
        // sensitivity: with a 1 h redosing interval against a ~3.5 h half-life, the state truly
        // still depends on the outgoing period's own rho when it gets dropped.
        for (switch, &normalized) in diagnostics
            .normalized_dropped_carry_over_sensitivity
            .iter()
            .enumerate()
        {
            assert!(
                normalized.is_finite() && normalized > 1e-6,
                "switch {switch}: normalized dropped sensitivity {normalized} should be clearly \
nonzero under real carry-over"
            );
        }
    }

    /// Issue #81 Stage 2a phase 5b: the truncated Hessian's period-extended arrow shape holds
    /// exactly — no cross-occasion kappa coupling, no cross-period rho coupling, and a genuine
    /// nonzero kappa-rho coupling exactly where a period nests in an occasion, zero for every
    /// other (occasion, period) pair — the direct analogue of
    /// [`truncated_hessian_is_exactly_arrow_shaped_even_with_carry_over`] one tier deeper. Values
    /// are never truncated, so the conditional NLL still matches the full pass exactly.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn truncated_hessian_with_period_has_kappa_rho_coupling_exactly_where_nested_and_zero_elsewhere(
    ) {
        let plan = iv_iov_period_plan(
            Kernel::Analytical,
            0.2,
            0.3,
            0.25,
            Residual::Proportional(0.1),
        );
        let subject = period_iv_subject(4, 12.0, 3);
        let occasion_schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        assert_eq!(occasion_schedule.group_count(), 2);
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &plan.period_block.as_ref().unwrap().rule,
            &subject,
        )
        .unwrap();
        assert_eq!(period_schedule.group_count(), 4);
        let latent = [0.1, 0.2, -0.1, 0.05, -0.08, 0.12, -0.06];
        let (truncated, _) = washout_truncated_carrier(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            Default::default(),
        )
        .unwrap();
        let full = conditional_nll_occasion_aware_gradient_hessian_and_period(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            Default::default(),
        )
        .unwrap();
        assert_eq!(truncated.conditional_nll, full.conditional_nll);
        let q = plan.eta_dimension();
        let r = plan.kappa_dimension();
        let s = plan.period_dimension();
        let k = occasion_schedule.group_count();
        let periods_in_group =
            periods_nested_in_group(&occasion_schedule, Some(&period_schedule), k);
        let kappa_index = |g: usize| q + g * r;
        let period_index = |h: usize| q + r * k + h * s;
        // No cross-occasion kappa coupling.
        for g1 in 0..k {
            for g2 in 0..k {
                if g1 != g2 {
                    assert_eq!(
                        truncated.hessian[kappa_index(g1)][kappa_index(g2)],
                        0.0,
                        "kappa {g1} vs {g2}"
                    );
                }
            }
        }
        // No cross-period rho coupling.
        for h1 in 0..period_schedule.group_count() {
            for h2 in 0..period_schedule.group_count() {
                if h1 != h2 {
                    assert_eq!(
                        truncated.hessian[period_index(h1)][period_index(h2)],
                        0.0,
                        "period {h1} vs {h2}"
                    );
                }
            }
        }
        // kappa-rho coupling is nonzero exactly where a period nests in an occasion.
        for g in 0..k {
            for h in 0..period_schedule.group_count() {
                let nested = periods_in_group[g].contains(&h);
                let coupling = truncated.hessian[kappa_index(g)][period_index(h)];
                if nested {
                    assert!(coupling.abs() > 1e-8, "kappa {g} vs period {h}: {coupling}");
                } else {
                    assert_eq!(coupling, 0.0, "kappa {g} vs period {h}");
                }
            }
        }
    }

    /// Issue #81 Stage 2a phase 5b: `arrow_posterior_variance` against dense inversion of the
    /// same truncated Hessian, with a genuine period block present — the direct analogue of
    /// [`arrow_posterior_variance_matches_dense_inversion_under_real_eta_kappa_coupling`] one tier
    /// deeper, via [`ArrowSchur::nested_with_period`].
    #[test]
    fn arrow_with_period_posterior_variance_matches_dense_inversion() {
        let plan = iv_iov_period_plan(
            Kernel::Analytical,
            0.2,
            0.3,
            0.25,
            Residual::Proportional(0.1),
        );
        let subject = period_iv_subject(4, 12.0, 3);
        let occasion_schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &plan.period_block.as_ref().unwrap().rule,
            &subject,
        )
        .unwrap();
        let latent = [0.1, 0.2, -0.1, 0.05, -0.08, 0.12, -0.06];
        let (truncated, _) = washout_truncated_carrier(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            Default::default(),
        )
        .unwrap();
        let q = plan.eta_dimension();
        let r = plan.kappa_dimension();
        let s = plan.period_dimension();
        let k = occasion_schedule.group_count();
        let periods_in_group =
            periods_nested_in_group(&occasion_schedule, Some(&period_schedule), k);
        let arrow = ArrowSchur::nested_with_period(q, r, k, s, &periods_in_group);
        let arrow_variance = arrow_posterior_variance(&truncated.hessian, &arrow).unwrap();
        let dense_variance = crate::posterior_variance::diagonal_of_inverse_from_cholesky(
            &mantra_model::cholesky(&truncated.hessian).unwrap(),
        )
        .unwrap();
        for (i, (a, d)) in arrow_variance.iter().zip(&dense_variance).enumerate() {
            assert!(
                (a - d).abs() <= 1e-8 * a.abs().max(*d).max(1.0),
                "index {i}: arrow {a} vs dense {d}"
            );
        }
    }

    /// Issue #81 Stage 2a phase 5b: the default `Rtr` optimizer's own `TruncatedHessian` search
    /// now converges on a genuinely period-wired subject instead of the explicit rejection every
    /// prior phase left in place.
    #[test]
    fn block_elimination_converges_with_a_period_block() {
        let plan = iv_iov_period_plan(
            Kernel::Analytical,
            0.2,
            0.3,
            0.25,
            Residual::Proportional(0.1),
        );
        let subject = period_iv_subject(4, 12.0, 3);
        let occasion_schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &plan.period_block.as_ref().unwrap().rule,
            &subject,
        )
        .unwrap();
        let result = evaluate_subject_occasion_aware_block_elimination(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            BlockSearchDirection::TruncatedHessian,
            1e-8,
            200,
            Default::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        assert!(result.gradient_norm < 1e-6, "{}", result.gradient_norm);
        assert_eq!(
            result.full_latent_dimension,
            plan.eta_dimension()
                + plan.kappa_dimension() * occasion_schedule.group_count()
                + plan.period_dimension() * period_schedule.group_count()
        );
    }

    /// Issue #81 Stage 2a phase 5c: the `LookaheadJacobian` direction also converges on a
    /// period-wired subject, via `EstimatingEquationJacobian`'s dense fallback
    /// (`Self::uniform`'s own doc comment) rather than its block-forward-substitution fast path.
    #[test]
    fn block_elimination_converges_with_a_period_block_via_lookahead_jacobian() {
        let plan = iv_iov_period_plan(
            Kernel::Analytical,
            0.2,
            0.3,
            0.25,
            Residual::Proportional(0.1),
        );
        let subject = period_iv_subject(4, 12.0, 3);
        let occasion_schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &plan.period_block.as_ref().unwrap().rule,
            &subject,
        )
        .unwrap();
        let result = evaluate_subject_occasion_aware_block_elimination(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            BlockSearchDirection::LookaheadJacobian,
            1e-8,
            200,
            Default::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        assert!(result.gradient_norm < 1e-6, "{}", result.gradient_norm);
    }

    /// Issue #81 Stage 2a phase 5c: [`truncated_gradient_jacobian_carrier`]'s conditional NLL and
    /// gradient (both exact, never truncated) match [`washout_truncated_carrier`]'s own with a
    /// genuine period block present — the direct analogue of
    /// [`the_jacobian_carrier_keeps_the_truncated_nll_and_gradient`] one tier deeper.
    #[test]
    fn the_jacobian_carrier_with_period_keeps_the_truncated_nll_and_gradient() {
        let plan = iv_iov_period_plan(
            Kernel::Analytical,
            0.2,
            0.3,
            0.25,
            Residual::Proportional(0.1),
        );
        let subject = period_iv_subject(4, 12.0, 3);
        let occasion_schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &plan.period_block.as_ref().unwrap().rule,
            &subject,
        )
        .unwrap();
        let latent = [0.1, 0.2, -0.1, 0.05, -0.08, 0.12, -0.06];
        let jacobian = truncated_gradient_jacobian_carrier(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            Default::default(),
        )
        .unwrap();
        let (arrow, _) = washout_truncated_carrier(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            Default::default(),
        )
        .unwrap();
        assert_eq!(jacobian.conditional_nll, arrow.conditional_nll);
        assert_eq!(jacobian.gradient, arrow.gradient);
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
        let entry = |i: usize, j: usize| math::sin((i * 7 + j * 3) as f64 * 0.31) + (i + j) as f64;
        let dual = SecondOrderDual {
            value: 1.5,
            gradient: (0..width).map(|i| math::cos(i as f64 * 0.7)).collect(),
            hessian: (0..width)
                .map(|i| (0..width).map(|j| entry(i.min(j), i.max(j))).collect())
                .collect(),
        };
        let mut shifted = dual.clone();
        shift_kappa_blocks(&mut shifted, q, r, r * blocks);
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
            hessian: dual
                .hessian
                .iter()
                .take(q + r)
                .map(|row| row[..q + r].to_vec())
                .collect(),
        };
        let mut shifted_single = single.clone();
        shift_kappa_blocks(&mut shifted_single, q, r, r);
        let mut zeroed = single;
        crate::ode::zero_trailing_derivatives(&mut zeroed, q);
        assert_eq!(shifted_single.gradient, zeroed.gradient);
        assert_eq!(shifted_single.hessian, zeroed.hessian);
    }

    #[test]
    fn a_lookahead_covering_every_segment_equals_the_full_carrier() {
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
                    .map(|i| 0.1 * math::sin((i as f64) * 1.3))
                    .collect();
                let (truncated, diagnostics) = truncated_carrier(
                    &plan,
                    &subject,
                    &schedule,
                    None,
                    &latent,
                    Default::default(),
                    lookahead,
                    0,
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
                    5.0 * math::exp(-0.2 * 3.0 * i as f64),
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
        let (covering, _) = truncated_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
            2,
            0,
        )
        .unwrap();
        assert_carriers_match(&covering, &full, 1e-12, "pooled, lookahead 2");
        // Lookahead 1 drops the first tablet segment's carry-over into the last one, so the
        // tablet coordinate is visibly (not negligibly) different there.
        let (short, _) = truncated_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
            1,
            0,
        )
        .unwrap();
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
        let (arrow, _) = truncated_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
            0,
            0,
        )
        .unwrap();
        let (banded, diagnostics) = truncated_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
            1,
            0,
        )
        .unwrap();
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
        let (banded, _) = truncated_carrier(
            &plan,
            &washout,
            &schedule,
            None,
            &latent,
            Default::default(),
            1,
            0,
        )
        .unwrap();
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

    fn block_along(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
        direction: BlockSearchDirection,
        tolerance: f64,
    ) -> BlockEliminationResult {
        evaluate_subject_occasion_aware_block_elimination(
            plan,
            subject,
            schedule,
            None,
            direction,
            tolerance,
            100,
            Default::default(),
        )
        .unwrap()
    }

    /// Central finite differences of the washout-truncated gradient `F`, column by column.
    fn finite_difference_jacobian(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
        latent: &[f64],
    ) -> Vec<Vec<f64>> {
        let n = latent.len();
        let h = 1e-5;
        let f = |point: &[f64]| {
            washout_truncated_carrier(plan, subject, schedule, None, point, Default::default())
                .unwrap()
                .0
                .gradient
        };
        let mut jacobian = vec![vec![0.0; n]; n];
        for column in 0..n {
            let mut plus = latent.to_vec();
            plus[column] += h;
            let mut minus = latent.to_vec();
            minus[column] -= h;
            let (f_plus, f_minus) = (f(&plus), f(&minus));
            for (row, cells) in jacobian.iter_mut().enumerate() {
                cells[column] = (f_plus[row] - f_minus[row]) / (2.0 * h);
            }
        }
        jacobian
    }

    fn max_abs_difference(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .fold(0.0, |max, (x, y)| max.max((x - y).abs()))
    }

    #[test]
    fn the_jacobian_carrier_keeps_the_truncated_nll_and_gradient() {
        for kernel in [Kernel::Analytical, Kernel::GenericOde] {
            let plan = clearance_plan(kernel);
            let subject = off_profile_iv_subject(&plan, 2.0);
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            let latent = [-0.3, 0.2, -0.1, 0.4];
            let jacobian = truncated_gradient_jacobian_carrier(
                &plan,
                &subject,
                &schedule,
                None,
                &latent,
                Default::default(),
            )
            .unwrap();
            let (arrow, _) = washout_truncated_carrier(
                &plan,
                &subject,
                &schedule,
                None,
                &latent,
                Default::default(),
            )
            .unwrap();
            let relative = match kernel {
                Kernel::Analytical => 1e-12,
                Kernel::GenericOde => 1e-8,
            };
            let close = |a: f64, b: f64| (a - b).abs() <= relative * a.abs().max(b.abs()).max(1.0);
            assert!(
                close(jacobian.conditional_nll, arrow.conditional_nll),
                "{kernel:?}"
            );
            for (a, b) in jacobian.gradient.iter().zip(&arrow.gradient) {
                assert!(close(*a, *b), "{kernel:?}: jacobian F={a} arrow F={b}");
            }
        }
    }

    #[test]
    fn the_jacobian_is_exact_when_lookahead_one_covers_every_segment_and_beats_the_arrow_hessian_otherwise(
    ) {
        let plan = clearance_plan(Kernel::Analytical);
        // Two occasions: a lookahead of one covers every segment, so `J` is F's exact Jacobian.
        let subject = off_profile_iv_subject(&plan, 2.0);
        let mut two = subject.clone();
        two.events.retain(|event| event.time < 24.0);
        let schedule = build_subject_schedule(&every_dose_rule(), &two).unwrap();
        assert_eq!(schedule.group_count(), 2);
        let latent = [-0.3, 0.2, -0.1];
        let jacobian = truncated_gradient_jacobian_carrier(
            &plan,
            &two,
            &schedule,
            None,
            &latent,
            Default::default(),
        )
        .unwrap()
        .hessian;
        let reference = finite_difference_jacobian(&plan, &two, &schedule, &latent);
        let scale = reference
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            max_abs_difference(&jacobian, &reference) < 1e-6 * scale,
            "J={jacobian:?} FD={reference:?}"
        );
        // `F`'s Jacobian is genuinely non-symmetric here: κ₀ moves occasion 1's records, κ₁ never
        // moves occasion 0's.
        assert_eq!(jacobian[1][2], 0.0);
        assert!(jacobian[2][1].abs() > 1e-3 * scale, "{jacobian:?}");

        // Three occasions: carry-over two segments back is missing, but J is still far closer to
        // F's Jacobian than the arrow Hessian.
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let latent = [-0.3, 0.2, -0.1, 0.4];
        let jacobian = truncated_gradient_jacobian_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
        )
        .unwrap()
        .hessian;
        let (arrow, _) = washout_truncated_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
        )
        .unwrap();
        let reference = finite_difference_jacobian(&plan, &subject, &schedule, &latent);
        let jacobian_error = max_abs_difference(&jacobian, &reference);
        let arrow_error = max_abs_difference(&arrow.hessian, &reference);
        assert!(
            jacobian_error * 5.0 < arrow_error,
            "jacobian error {jacobian_error}, arrow error {arrow_error}"
        );
    }

    #[test]
    fn under_washout_the_jacobian_is_the_arrow_hessian() {
        let plan = clearance_plan(Kernel::Analytical);
        let subject = repeated_occasions_subject(3, 168.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let latent = [0.2, -0.3, 0.1, 0.25];
        let jacobian = truncated_gradient_jacobian_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
        )
        .unwrap();
        let (arrow, _) = washout_truncated_carrier(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
        )
        .unwrap();
        // Carry-over is ~1e-14 of a dose; the largest entries are O(10²).
        assert_carriers_match(&jacobian, &arrow, 1e-8, "one-week washout");
    }

    /// Issue #278: the damping an estimating-equation Jacobian falls back to is a fraction of
    /// the Jacobian. `J = [[-1, 0], [0, 2]]` with `g = (1, 1)` gives no descent direction
    /// undamped, and the first damping of the schedule that does is the one at which
    /// `J + lambda I` is positive: the step is then the same in any units of `J` and `g`. Floored
    /// at an absolute `1e-8`, the first damping tried was `1e4` times a Jacobian of scale
    /// `2^-40`, and the step returned was `g / 1e-8`.
    #[test]
    fn the_damped_estimating_equation_step_does_not_depend_on_the_jacobian_s_units() {
        let solver = EstimatingEquationJacobian {
            q: 2,
            block_sizes: Vec::new(),
            structured: false,
        };
        let step_at = |exponent: i32| {
            let s = 2f64.powi(exponent);
            solver
                .newton_step(&[vec![-s, 0.0], vec![0.0, 2.0 * s]], &[s, s])
                .unwrap()
        };
        let reference = step_at(0);
        assert!(
            reference[0] > 0.0 && (reference[1] - 0.25).abs() < 1e-6,
            "{reference:?}"
        );
        for exponent in [-40, 40] {
            assert_eq!(step_at(exponent), reference, "2^{exponent}");
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn the_structured_jacobian_solve_equals_a_dense_lu_of_the_same_matrix() {
        // Bordered, block lower-triangular, non-symmetric; block sizes 2, 0, 1, 2.
        let q = 2;
        let block_sizes = vec![2, 0, 1, 2];
        let n = q + block_sizes.iter().sum::<usize>();
        let offsets = [2, 4, 4, 5];
        let block_of = |index: usize| {
            (0..block_sizes.len())
                .rev()
                .find(|&g| block_sizes[g] > 0 && index >= offsets[g])
        };
        let mut matrix = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                let entry = math::sin((i * 5 + j * 3) as f64 * 0.37);
                let keep = match (block_of(i), block_of(j)) {
                    (Some(row), Some(column)) => column <= row,
                    _ => true,
                };
                if keep {
                    matrix[i][j] = entry;
                }
            }
            matrix[i][i] += if i < q { 6.0 } else { 4.0 };
        }
        let rhs: Vec<f64> = (0..n).map(|i| math::cos(i as f64 * 0.9)).collect();
        let dense_reference = lu_solve(&matrix, &rhs).unwrap();
        // The undamped step must already descend, or `newton_step` would damp it.
        assert!(
            rhs.iter()
                .zip(&dense_reference)
                .map(|(g, s)| g * s)
                .sum::<f64>()
                > 0.0
        );
        let structured = EstimatingEquationJacobian {
            q,
            block_sizes: block_sizes.clone(),
            structured: true,
        }
        .newton_step(&matrix, &rhs)
        .unwrap();
        let dense = EstimatingEquationJacobian {
            q,
            block_sizes,
            structured: false,
        }
        .newton_step(&matrix, &rhs)
        .unwrap();
        for i in 0..n {
            let residual: f64 = (0..n).map(|j| matrix[i][j] * structured[j]).sum::<f64>() - rhs[i];
            assert!(residual.abs() < 1e-12, "row {i}: residual {residual}");
            assert!((structured[i] - dense[i]).abs() < 1e-12);
            assert!((structured[i] - dense_reference[i]).abs() < 1e-12);
        }
        assert!(EstimatingEquationJacobian {
            q,
            block_sizes: vec![2, 0, 1, 2],
            structured: true
        }
        .curvature_terms(&matrix, &[])
        .is_err());
    }

    #[test]
    fn a_pooled_group_recurring_after_a_newer_one_uses_the_dense_solve() {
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
        let mut events = Vec::new();
        for (segment, formulation) in ["tablet", "solution", "tablet"].iter().enumerate() {
            let start = 12.0 * segment as f64;
            events.push(tagged_iv_dose(start, events.len(), formulation));
            for i in 1..=3 {
                events.push(observation(
                    start + 3.0 * i as f64,
                    events.len(),
                    5.0 * math::exp(-0.2 * 3.0 * i as f64),
                ));
            }
        }
        let subject = SubjectEvents {
            subject: mantra_types::SubjectId("s1".into()),
            events,
        };
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert!(!segment_groups_increase(&schedule));
        assert!(!EstimatingEquationJacobian::uniform(&schedule, 1, 1, false).structured);
        let jacobian = block_along(
            &plan,
            &subject,
            &schedule,
            BlockSearchDirection::LookaheadJacobian,
            1e-9,
        );
        let arrow = block_along(
            &plan,
            &subject,
            &schedule,
            BlockSearchDirection::TruncatedHessian,
            1e-9,
        );
        assert!(
            jacobian.converged && arrow.converged,
            "{jacobian:?} {arrow:?}"
        );
        for (a, b) in jacobian.mode.iter().zip(&arrow.mode) {
            assert!((a - b).abs() < 1e-8, "{:?} {:?}", jacobian.mode, arrow.mode);
        }
    }

    #[test]
    fn the_jacobian_direction_converges_off_profile_where_the_arrow_search_stalls() {
        let plan = clearance_plan(Kernel::Analytical);
        for scale in [0.2, 2.0, 5.0] {
            let subject = off_profile_iv_subject(&plan, scale);
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            // The arrow search stalls. Where it stalls on a truncated Hessian with no factor
            // (scale 0.2) it has no Laplace value either (issue #276); the search says why it
            // stopped in both cases.
            let arrow_termination = match search_subject_occasion_aware_block_elimination(
                &plan,
                &subject,
                &schedule,
                None,
                BlockSearchDirection::TruncatedHessian,
                1e-6,
                100,
                Default::default(),
            )
            .unwrap()
            {
                Ok(result) => result.termination,
                Err(stopped) => {
                    assert!(!stopped.converged, "scale {scale}");
                    assert!(stopped
                        .error()
                        .to_string()
                        .contains("LineSearchExhausted after"));
                    stopped.termination
                }
            };
            assert_eq!(
                arrow_termination,
                SearchTermination::LineSearchExhausted,
                "scale {scale}"
            );
            let result = block_along(
                &plan,
                &subject,
                &schedule,
                BlockSearchDirection::LookaheadJacobian,
                1e-6,
            );
            assert!(result.converged, "scale {scale}: {result:?}");
            assert!(result.iterations <= 25, "scale {scale}: {result:?}");
            assert_eq!(result.sensitivity_width, 3);
            // A genuine zero of the truncated gradient, checked on an independent evaluation.
            let (carrier, _) = washout_truncated_carrier(
                &plan,
                &subject,
                &schedule,
                None,
                &result.mode,
                Default::default(),
            )
            .unwrap();
            let residual = carrier.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
            assert!(residual <= 1e-6, "scale {scale}: |F| = {residual}");
            // It is the truncation's root, not joint's mode: off-profile, the truncation is a poor
            // approximation (0.1 nats at ×0.2, several nats at ×2 and ×5).
            let joint = joint(&plan, &subject, &schedule);
            let error = result.laplace_nll - joint.laplace_nll;
            assert!(error > 0.05, "scale {scale}: error {error}");
        }
    }

    #[test]
    fn both_directions_find_the_same_mode_where_the_arrow_search_converges() {
        let ka_plan = oral_ka_iov_plan(0.3);
        let mut samples: Vec<(usize, f64)> = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
            .iter()
            .map(|&h| (0, h))
            .collect();
        samples.extend([(4, 23.5), (9, 23.5), (14, 3.0)]);
        let ka_subject = oral_qd_subject(15, &samples, 1.1);
        let iv_plan = clearance_plan(Kernel::Analytical);
        let iv_subject = repeated_occasions_subject(3, 24.0, 4);
        for (label, plan, subject) in [
            ("every-dose Ka K=15", &ka_plan, &ka_subject),
            ("IV 24h", &iv_plan, &iv_subject),
        ] {
            let schedule = build_subject_schedule(&every_dose_rule(), subject).unwrap();
            let arrow = block_along(
                plan,
                subject,
                &schedule,
                BlockSearchDirection::TruncatedHessian,
                1e-10,
            );
            let jacobian = block_along(
                plan,
                subject,
                &schedule,
                BlockSearchDirection::LookaheadJacobian,
                1e-10,
            );
            assert!(arrow.converged && jacobian.converged, "{label}");
            for (a, b) in arrow.mode.iter().zip(&jacobian.mode) {
                assert!((a - b).abs() < 1e-8, "{label}: {a} vs {b}");
            }
            assert!(
                (arrow.laplace_nll - jacobian.laplace_nll).abs() < 1e-9,
                "{label}: {} vs {}",
                arrow.laplace_nll,
                jacobian.laplace_nll
            );
        }
    }

    #[test]
    fn the_jacobian_direction_agrees_across_kernels() {
        let analytical = clearance_plan(Kernel::Analytical);
        let ode = clearance_plan(Kernel::GenericOde);
        let subject = off_profile_iv_subject(&analytical, 2.0);
        let ode_subject = off_profile_iv_subject(&ode, 2.0);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let a = block_along(
            &analytical,
            &subject,
            &schedule,
            BlockSearchDirection::LookaheadJacobian,
            1e-6,
        );
        let o = block_along(
            &ode,
            &ode_subject,
            &schedule,
            BlockSearchDirection::LookaheadJacobian,
            1e-6,
        );
        assert!(a.converged && o.converged, "{a:?} {o:?}");
        for (x, y) in a.mode.iter().zip(&o.mode) {
            assert!(
                (x - y).abs() < 1e-4,
                "analytical={:?} ode={:?}",
                a.mode,
                o.mode
            );
        }
    }

    #[test]
    fn generic_ode_matches_the_analytical_kernel() {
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
        let shifted = o.laplace_nll - observations * math::ln(20.0_f64);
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

    /// A period-block model reaching `washout_truncated_carrier` with no period schedule supplied
    /// is rejected explicitly (`split_latent`'s own validation, run before the pass) — genuinely
    /// scheduled period support under `Truncated` scope landed in issue #81 Stage 2a phase 5b
    /// (`a_single_occasion_single_period_truncated_carrier_equals_the_full_carrier_bit_for_bit`
    /// and friends, below), so this is a missing-schedule guard now, not a blanket rejection.
    #[test]
    fn truncated_carrier_rejects_a_period_block_model_with_no_period_schedule() {
        let plan = clearance_plan(Kernel::Analytical);
        let mut value = serde_json::to_value(&plan.model).unwrap();
        value["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOP_SYNTHETIC",
                "effects": ["KAPPA_PERIOD_SYNTHETIC"],
                "covariance": [[0.01]],
                "level": {"period": {
                    "trigger": {"kind": "dose"},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "own_occasion"
                }}
            }));
        let period_model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let period_plan = period_model.compile().unwrap();
        let subject = repeated_occasions_subject(1, 24.0, 6);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let latent = [0.1, -0.2];
        let error = washout_truncated_carrier(
            &period_plan,
            &subject,
            &schedule,
            None,
            &latent,
            Default::default(),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("period-level random-effect block"),
            "{error}"
        );
    }
}
