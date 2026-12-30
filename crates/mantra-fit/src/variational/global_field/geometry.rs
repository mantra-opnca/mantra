//! What the records say of a correction, by the mean's sensitivity (issue #337, section 4B).
//!
//! With `J` the observation mean's Jacobian over the whitened field coefficients `w` and chosen
//! conventional coordinates `lambda`, and `R` the residual covariance held at the fit,
//!
//! ```text
//! H = E_q[J' R^-1 J],   H_corr = H_ww - H_wl H_ll^+ H_lw
//! ```
//!
//! is the q-averaged pullback of the conditional observations' Fisher information, and what of it
//! is left once `lambda` may compensate. It is conditional on the effects: it is no
//! random-effect-marginal information, no curvature of the bound and no estimator's precision. So
//! the same matrices are also read with `V = R + J_xi J_xi'` in place of `R`, the first-order
//! marginal law's covariance at each draw, where a correction one subject's effects could mimic
//! counts for less. The prior's precision on `w` is the identity, so an eigenvalue is the data's
//! information along its direction in units of the prior's.

use super::objective::{FieldObjective, FieldPosterior};
use mantra_engine::observation_moments::{observation_moments, ObservationVariance};
use mantra_exec::Axis;
use mantra_model::eigen::symmetric_eigen;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

const RUN: &str = "global_field/geometry/v1";
/// An eigenvalue of the nuisance block under this share of its largest is null, the repository's
/// convention for a metric's spectrum.
pub const NUISANCE_NULL_CUTOFF: f64 = 1e-10;

pub(super) fn log_mean_exp(values: &[f64]) -> f64 {
    mantra_types::math::log_sum_exp(values) - mantra_types::math::ln(values.len() as f64)
}

/// One law's spectra, each from the largest eigenvalue down.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorrectionSpectrum {
    /// Of `H_ww`.
    pub unadjusted: Vec<f64>,
    /// Of `H_corr`.
    pub adjusted: Vec<f64>,
    /// `H_corr`'s eigenvectors, in the order of `adjusted`.
    pub directions: Vec<Vec<f64>>,
    /// Of `H_ll`, in the chart's units.
    pub nuisance: Vec<f64>,
    pub nuisance_rank: usize,
    /// `|(I - H_ll H_ll^+) H_lw| / |H_lw|`: what of the cross block lies outside the nuisance
    /// block's numerical range, zero in exact arithmetic.
    pub outside_nuisance_range: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorrectionInformation {
    pub quantity: String,
    pub draws: usize,
    /// Draws at which a solve failed. The averages are then undefined and no spectrum is given.
    pub failed_draws: usize,
    pub nuisance_coordinates: Vec<String>,
    /// The prior's precision along every direction.
    pub prior: f64,
    pub conditional: Option<CorrectionSpectrum>,
    pub first_order_marginal: Option<CorrectionSpectrum>,
}

type Matrix = Vec<Vec<f64>>;

/// `J' W J` and `J' (R + J_xi J_xi')^-1 J` of one subject at one draw, `J` over `[w; lambda]`.
fn subject_information(
    objective: &FieldObjective<'_>,
    plan: &ExecutableModelPlan,
    i: usize,
    xi: &[f64],
    nuisance: &[usize],
) -> Result<(Matrix, Matrix)> {
    let subject = &objective.population.subjects[i];
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
    let plan = bound.as_ref().unwrap_or(plan);
    let basis = mantra_information::MovingBasis::for_omega(plan)?;
    let found = mantra_engine::simulate_subject_with_sensitivities(
        plan,
        subject,
        &basis.eta(xi),
        objective.policy.generic_ode_solver,
    )?;
    let (mut rows, mut effects) = (Vec::new(), Vec::new());
    for at in found.iter().filter(|p| p.prediction.observation.is_some()) {
        let residual = plan.endpoint_residual(at.prediction.endpoint);
        let moments = observation_moments(
            residual,
            at.prediction.prediction,
            &at.prediction.likelihood_record(),
        );
        let ObservationVariance::Exact(variance) = moments.variance else {
            return Err(MantraError::Unsupported(
                "the correction's information needs each record's own variance".into(),
            ));
        };
        let sd = variance.sqrt();
        let mut row = objective.whitened_field_row(&at.fixed_log_derivatives);
        row.extend(nuisance.iter().map(|&c| at.fixed_log_derivatives[c]));
        rows.push(row.iter().map(|v| v / sd).collect::<Vec<f64>>());
        let by_effect: Vec<f64> = (0..xi.len())
            .map(|b| {
                (basis.factor().iter().zip(&at.eta_derivatives))
                    .map(|(l, d)| l[b] * d / sd)
                    .sum()
            })
            .collect();
        effects.push(by_effect);
    }
    let covariance: Matrix = (0..rows.len())
        .map(|a| {
            (0..rows.len())
                .map(|b| f64::from(a == b) + crate::bfgs::dot(&effects[a], &effects[b]))
                .collect()
        })
        .collect();
    let gram = |rows: &Matrix| -> Matrix {
        let width = rows.first().map_or(0, Vec::len);
        (0..width)
            .map(|a| {
                (0..width)
                    .map(|b| rows.iter().map(|r| r[a] * r[b]).sum())
                    .collect()
            })
            .collect()
    };
    let conditional = gram(&rows);
    let factor = mantra_model::cholesky(&covariance)?;
    let width = rows.first().map_or(0, Vec::len);
    let columns: Matrix = (0..width)
        .map(|c| {
            let column: Vec<f64> = rows.iter().map(|r| r[c]).collect();
            mantra_engine::solve_cholesky_forward_substitution(&factor, &column)
        })
        .collect::<Result<_>>()?;
    let marginal = (0..width)
        .map(|a| {
            (0..width)
                .map(|b| crate::bfgs::dot(&columns[a], &columns[b]))
                .collect()
        })
        .collect();
    Ok((conditional, marginal))
}

/// The spectra of `h` over `[w; lambda]`, `m` field coordinates first.
fn spectrum(h: &Matrix, m: usize) -> Result<CorrectionSpectrum> {
    let total = h.len();
    let block = |rows: std::ops::Range<usize>, columns: std::ops::Range<usize>| -> Matrix {
        h[rows]
            .iter()
            .map(|r| r[columns.clone()].to_vec())
            .collect()
    };
    let field = block(0..m, 0..m);
    let descending = |matrix: &Matrix| -> Result<(Vec<f64>, Matrix)> {
        if matrix.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let found = symmetric_eigen(matrix)?;
        let mut order: Vec<usize> = (0..found.values.len()).collect();
        order.sort_by(|&a, &b| found.values[b].total_cmp(&found.values[a]));
        Ok((
            order.iter().map(|&k| found.values[k]).collect(),
            order.iter().map(|&k| found.vectors[k].clone()).collect(),
        ))
    };
    let (nuisance, vectors) = descending(&block(m..total, m..total))?;
    let cross = block(m..total, 0..m);
    let floor = NUISANCE_NULL_CUTOFF * nuisance.first().copied().unwrap_or(0.0);
    let rank = nuisance.iter().filter(|v| **v > floor && **v > 0.0).count();
    let mut adjusted = field.clone();
    let mut outside = 0.0;
    for (k, vector) in vectors.iter().enumerate() {
        let along: Vec<f64> = (0..m)
            .map(|c| vector.iter().zip(&cross).map(|(v, row)| v * row[c]).sum())
            .collect();
        if k >= rank {
            outside += along.iter().map(|v| v * v).sum::<f64>();
            continue;
        }
        for a in 0..m {
            for b in 0..m {
                adjusted[a][b] -= along[a] * along[b] / nuisance[k];
            }
        }
    }
    let size: f64 = cross.iter().flatten().map(|v| v * v).sum();
    let (values, directions) = descending(&adjusted)?;
    Ok(CorrectionSpectrum {
        unadjusted: descending(&field)?.0,
        adjusted: values,
        directions,
        nuisance,
        nuisance_rank: rank,
        outside_nuisance_range: if size > 0.0 {
            (outside / size).sqrt()
        } else {
            0.0
        },
    })
}

/// The information `draws` draws of the fitted posterior give of the correction, once the
/// conventional fixed effects named by `nuisance` (their coordinates among the plan's fixed
/// effects) may compensate.
pub fn correction_information(
    objective: &FieldObjective<'_>,
    psi: &[f64],
    state: &FieldPosterior,
    nuisance: &[mantra_types::SemanticId],
    seed: u64,
    draws: usize,
) -> Result<CorrectionInformation> {
    let m = objective.field_dimension();
    let coordinates = objective.fixed_positions(nuisance)?;
    let subjects = &objective.population.subjects;
    let ids: Vec<&str> = subjects.iter().map(|s| s.subject.0.as_str()).collect();
    let found: Vec<_> = (0..draws).map(|k| state.draw(&ids, seed, RUN, k)).collect();
    let fields: Vec<Vec<f64>> = found.iter().map(|d| d.w.clone()).collect();
    let plans = objective.plans(psi, &fields)?;
    let pairs: Vec<usize> = (0..draws * subjects.len()).collect();
    let terms = mantra_exec::map(Axis::Subject, &pairs, |&pair| {
        let (k, i) = (pair / subjects.len(), pair % subjects.len());
        subject_information(objective, &plans[k], i, &found[k].effects[i], &coordinates)
    });
    let failed_draws = (terms.chunks(subjects.len()))
        .filter(|of| of.iter().any(Result::is_err))
        .count();
    let width = m + coordinates.len();
    let mut sums = [vec![vec![0.0; width]; width], vec![vec![0.0; width]; width]];
    for (conditional, marginal) in terms.iter().flatten() {
        for (sum, term) in sums.iter_mut().zip([conditional, marginal]) {
            for (row, by) in sum.iter_mut().zip(term) {
                for (s, v) in row.iter_mut().zip(by) {
                    *s += v / draws as f64;
                }
            }
        }
    }
    let [conditional, marginal] = sums;
    let defined = failed_draws == 0 && draws > 0;
    Ok(CorrectionInformation {
        quantity: "q_averaged_observation_fisher_pullback_at_held_residual_scale".into(),
        draws,
        failed_draws,
        nuisance_coordinates: nuisance.iter().map(|id| id.0.clone()).collect(),
        prior: 1.0,
        conditional: defined.then(|| spectrum(&conditional, m)).transpose()?,
        first_order_marginal: defined.then(|| spectrum(&marginal, m)).transpose()?,
    })
}
