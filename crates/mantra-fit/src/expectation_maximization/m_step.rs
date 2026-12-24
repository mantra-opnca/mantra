//! The closed-form part of the EM M-step (issue #307, `docs/iterative-two-stage.md`): Omega's new
//! free factor and the mu-referenced population parameters, from the sufficient statistics alone.
//!
//! The mu-referenced means come first (a GLS of the expected chart values on the population
//! intercepts and the regressed covariate terms, solved as least squares in the whitened basis), then Omega from the second moments
//! centered at the new means: each a conditional maximization of the complete-data likelihood,
//! together an ECM cycle. Omega's update is the constrained maximizer of every structure a
//! single-level plan can declare, never a projection of the unconstrained average.

#![allow(clippy::needless_range_loop)]

use std::collections::{BTreeMap, BTreeSet};

use mantra_engine::solve_cholesky_forward_substitution;
use mantra_exec::reduce::Accumulator;
use mantra_model::{cholesky, ExecutableModelPlan, SemanticId};
use mantra_types::{MantraError, ReductionOrder, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::statistics::SufficientStatistics;

/// A mu-referenced population parameter's closed-form move.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationMove {
    pub population: SemanticId,
    pub effect: SemanticId,
    pub from: f64,
    pub to: f64,
}

/// What the closed form wrote.
#[derive(Debug, Clone)]
pub struct ClosedFormUpdate {
    /// The plan with the new mu-referenced population values and the new Omega.
    pub plan: ExecutableModelPlan,
    /// The plan with the new population values and the E-step's Omega: the surrogate's base
    /// (issue #307).
    pub base: ExecutableModelPlan,
    /// Each subject's whitened shift of its points (in the statistics' basis), in the statistics'
    /// subject order: the effects move as `z -> z - shift_i` so that every individual parameter
    /// stays where the E-step found it.
    pub shift: Vec<Vec<f64>>,
    pub moves: Vec<PopulationMove>,
    /// The positions, among Omega's free effects, of the whitened coordinates no draw had moved
    /// and that took the caller's declared share of their variance (`unmoved_share`).
    pub unmoved: Vec<usize>,
    /// The moved population parameters' new natural values: what a caller writes into a plan
    /// that keeps the E-step's Omega (the surrogate's base, issue #307).
    pub values: Vec<(SemanticId, f64)>,
    /// The new free factor of Omega.
    pub free_factor: Vec<Vec<f64>>,
}

fn product_lower(left: &[Vec<f64>], right: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = left.len();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            out[i][j] = (j..=i).map(|k| left[i][k] * right[k][j]).sum();
        }
    }
    out
}

fn congruence(factor: &[Vec<f64>], middle: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = factor.len();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = (0..n)
                .flat_map(|a| (0..n).map(move |b| (a, b)))
                .map(|(a, b)| factor[i][a] * middle[a][b] * factor[j][b])
                .sum();
        }
    }
    out
}

fn sub(matrix: &[Vec<f64>], rows: &[usize], columns: &[usize]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|&i| columns.iter().map(|&j| matrix[i][j]).collect())
        .collect()
}

fn no_factor(what: &str, err: MantraError) -> MantraError {
    MantraError::Numerical(format!(
        "the M-step's {what} has no Cholesky factor ({err}); the moment update is not positive \
definite"
    ))
}

/// The mu-referenced effects the closed form moves: free, not a replica, population not held.
fn mu_referenced_effects(
    plan: &ExecutableModelPlan,
) -> Vec<(usize, &mantra_model::mu_reference::MuReference)> {
    let free = plan.omega_free_indices();
    plan.mu_reference
        .referenced
        .iter()
        .filter(|r| !plan.held_fixed_parameter_ids.contains(&r.population))
        .filter_map(|r| {
            let index = plan.eta_ids.iter().position(|id| *id == r.effect)?;
            free.contains(&index).then_some((index, r))
        })
        .collect()
}

/// Which mu-referenced covariate terms join the closed form's regression, and every subject's
/// resolved covariates, in the statistics' subject order. Decided once, on the plan bound to the
/// population's declarations: a term joins when its coefficient is a free `real` parameter and its
/// regressor reads only covariates that are constant within a subject (declared once per subject,
/// never an event series), evaluated for every subject. Any other term's coefficient is moved by
/// the surrogate, and its parameter's intercept keeps its closed form all the same.
#[derive(Debug, Clone, PartialEq)]
pub struct MuDesign {
    pub covariates: Vec<BTreeMap<SemanticId, f64>>,
    pub regressed: BTreeSet<SemanticId>,
    /// The coefficients left to the surrogate, each with why.
    pub not_regressed: Vec<(SemanticId, String)>,
}

impl MuDesign {
    pub fn new(plan: &ExecutableModelPlan, covariates: Vec<BTreeMap<SemanticId, f64>>) -> Self {
        let series: BTreeSet<&SemanticId> = plan
            .series_backed_covariates
            .keys()
            .chain(plan.series_backed_categorical_covariates.keys())
            .collect();
        let mut regressed = BTreeSet::new();
        let mut not_regressed = Vec::new();
        for (_, reference) in mu_referenced_effects(plan) {
            for term in &reference.covariate_terms {
                let coefficient = &term.coefficient;
                let domain = plan
                    .model
                    .parameters
                    .iter()
                    .find(|p| p.id == *coefficient)
                    .map(|p| p.domain);
                let read = mantra_model::mu_reference::covariates_read(&term.regressor);
                let why = if plan.held_fixed_parameter_ids.contains(coefficient) {
                    Some("it is held".to_string())
                } else if domain != Some(mantra_model::ParameterDomain::Real) {
                    Some("its domain is not real, so a linear move could leave it".to_string())
                } else if let Some(varying) = read.iter().find(|c| series.contains(c)) {
                    Some(format!(
                        "its regressor reads the time-varying covariate {}",
                        varying.0
                    ))
                } else if let Some((i, error)) = covariates.iter().enumerate().find_map(|(i, c)| {
                    mantra_model::mu_reference::evaluate_data_expression(&term.regressor, c)
                        .err()
                        .map(|e| (i, e))
                }) {
                    Some(format!(
                        "its regressor has no value for subject {} of the population ({error})",
                        i + 1
                    ))
                } else {
                    None
                };
                match why {
                    None => {
                        regressed.insert(coefficient.clone());
                    }
                    Some(why) => not_regressed.push((coefficient.clone(), why)),
                }
            }
        }
        Self {
            covariates,
            regressed,
            not_regressed,
        }
    }
}

/// One column of the mean regression: an effect's intercept or one of its regressed terms.
pub(crate) struct Column {
    pub(crate) effect: usize,
    pub(crate) coefficient: SemanticId,
    pub(crate) intercept: bool,
    /// The regressor per subject (one for an intercept).
    pub(crate) values: Vec<f64>,
}

/// The mean regression's least squares in the whitened basis, at each subject's first moment:
/// `min sum_i |zbar_i - X_i delta|^2`, column `c` of `X_i` being `u_{j(c)} a_ic` with
/// `u_j = L^-1 e_j` the whitened direction of a moved effect. The M-step solves it; a posterior
/// sampler's shear draws `delta` from it (issue #304), `gram` being the precision of the
/// effects' Gaussian in `delta` and `rhs` its linear term.
pub(crate) struct MeanRegression {
    pub(crate) columns: Vec<Column>,
    /// The effects' dimension `q`.
    dimension: usize,
    directions: BTreeMap<usize, Vec<f64>>,
    pub(crate) gram: Vec<Vec<f64>>,
    pub(crate) rhs: Vec<f64>,
}

impl MeanRegression {
    /// The regression's columns at `plan` under `design`, in its order.
    pub(crate) fn columns(plan: &ExecutableModelPlan, design: &MuDesign) -> Result<Vec<Column>> {
        mean_columns(plan, design)
    }

    /// The regression at `plan` under `design`, with `basis` the factor `L` the first moments
    /// `subject_first` are whitened by, summed over subjects under `order`.
    pub(crate) fn new(
        plan: &ExecutableModelPlan,
        design: &MuDesign,
        basis: &[Vec<f64>],
        subject_first: &[Vec<f64>],
        order: ReductionOrder,
    ) -> Result<Self> {
        let q = basis.len();
        let moved = mu_referenced_effects(plan);
        let columns = mean_columns(plan, design)?;
        let directions: BTreeMap<usize, Vec<f64>> = moved
            .iter()
            .map(|(index, _)| {
                let mut unit = vec![0.0; q];
                unit[*index] = 1.0;
                Ok((*index, solve_cholesky_forward_substitution(basis, &unit)?))
            })
            .collect::<Result<_>>()?;
        let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
        let k = columns.len();
        if k == 0 {
            return Ok(Self {
                columns,
                dimension: q,
                directions,
                gram: Vec::new(),
                rhs: Vec::new(),
            });
        }
        let inner: Vec<Vec<f64>> = (0..k)
            .map(|c| {
                (0..k)
                    .map(|d| {
                        dot(
                            &directions[&columns[c].effect],
                            &directions[&columns[d].effect],
                        )
                    })
                    .collect()
            })
            .collect();
        let mut gram = Accumulator::matrix(order, k, k);
        let mut rhs = Accumulator::vector(order, k);
        for (i, first) in subject_first.iter().enumerate() {
            let a: Vec<f64> = columns.iter().map(|c| c.values[i]).collect();
            let term: Vec<Vec<f64>> = (0..k)
                .map(|c| (0..k).map(|d| a[c] * a[d] * inner[c][d]).collect())
                .collect();
            gram.add(&term);
            let projected: Vec<f64> = (0..k)
                .map(|c| a[c] * dot(&directions[&columns[c].effect], first))
                .collect();
            rhs.add(&projected);
        }
        Ok(Self {
            columns,
            dimension: q,
            directions,
            gram: gram.finish(),
            rhs: rhs.finish(),
        })
    }

    /// Each subject's whitened shift `d_i = X_i delta` over the columns `columns` (indices into
    /// the regression's), `delta` holding one entry per column listed, for `subjects` subjects.
    pub(crate) fn shift(&self, columns: &[usize], delta: &[f64], subjects: usize) -> Vec<Vec<f64>> {
        (0..subjects)
            .map(|i| {
                (0..self.dimension)
                    .map(|r| {
                        columns
                            .iter()
                            .map(|&c| &self.columns[c])
                            .zip(delta)
                            .map(|(c, d)| self.directions[&c.effect][r] * c.values[i] * d)
                            .sum()
                    })
                    .collect()
            })
            .collect()
    }
}

/// The mean regression's columns: each moved effect's intercept, then its regressed terms.
fn mean_columns(plan: &ExecutableModelPlan, design: &MuDesign) -> Result<Vec<Column>> {
    let subjects = design.covariates.len();
    let moved = mu_referenced_effects(plan);
    let mut columns = Vec::new();
    for (index, reference) in &moved {
        columns.push(Column {
            effect: *index,
            coefficient: reference.population.clone(),
            intercept: true,
            values: vec![1.0; subjects],
        });
        for term in &reference.covariate_terms {
            if design.regressed.contains(&term.coefficient) {
                let values = design
                    .covariates
                    .iter()
                    .map(|c| {
                        mantra_model::mu_reference::evaluate_data_expression(&term.regressor, c)
                    })
                    .collect::<Result<Vec<f64>>>()?;
                columns.push(Column {
                    effect: *index,
                    coefficient: term.coefficient.clone(),
                    intercept: false,
                    values,
                });
            }
        }
    }
    Ok(columns)
}

/// The latent variable under which Louis' identity is well conditioned at `plan` (issue #54,
/// `mantra_information::louis`): the individual parameter, not the random effect, for every
/// coordinate the closed form's regression moves. An intercept is listed where its mu-reference's
/// chart is its fit chart (so the individual parameter's chart value is affine in the coordinate
/// with slope one), a regressed coefficient with its regressor.
pub fn latent_centering(
    plan: &ExecutableModelPlan,
    design: &MuDesign,
) -> Result<mantra_information::louis::LatentCentering> {
    let free = plan.free_fixed_parameter_ids();
    let coordinates = plan.free_fixed_coordinates();
    let labels = plan.free_fixed_coordinate_labels();
    let mut centered = Vec::new();
    for column in mean_columns(plan, design)? {
        let Some(theta) = free.iter().position(|id| *id == column.coefficient) else {
            continue;
        };
        if column.intercept {
            let reference = plan
                .mu_reference
                .of_population(&column.coefficient)
                .ok_or_else(|| MantraError::Numerical("a mu-reference disappeared".into()))?;
            let on_chart = reference
                .chart
                .forward(parameter_value(plan, &column.coefficient)?);
            let scale = on_chart.abs().max(coordinates[theta].abs()).max(1.0);
            if (on_chart - coordinates[theta]).abs() > 1e-12 * scale {
                continue;
            }
        }
        centered.push(mantra_information::louis::CenteredCoordinate {
            theta,
            effect: column.effect,
            values: column.values,
            name: labels[theta].clone(),
        });
    }
    Ok(mantra_information::louis::LatentCentering {
        coordinates: centered,
    })
}

/// The closed-form M-step at `plan` (the point the statistics were formed at), with `design`'s
/// regressors, summing over subjects under `order`.
pub fn closed_form_m_step(
    plan: &ExecutableModelPlan,
    stats: &SufficientStatistics,
    design: &MuDesign,
    order: ReductionOrder,
) -> Result<ClosedFormUpdate> {
    closed_form_m_step_with_prior(plan, stats, design, order, None, None)
}

/// [`closed_form_m_step`] maximizing the expected complete-data log-likelihood plus a fit's
/// population prior (issue #202, `docs/population-priors.md` section 11): the conditional
/// maximization of a MAP-EM step. A prior on a mu-referenced coefficient joins its GLS (exactly,
/// for a Gaussian on its chart coordinate, by Newton otherwise), each other coefficient held
/// where it is; an inverse-Wishart on a group of Omega's free effects gives that group's moments
/// the conjugate update `(N S + Psi) / (N + nu + q + 1)`.
///
/// `unmoved_share` is a caller's declared floor under how far a variance may fall in one step
/// (SAEM's annealing): a whitened coordinate whose second moment is exactly zero, because no chain
/// has moved along it yet, takes that share of its present variance and no correlation. Without one
/// such a coordinate leaves the moments with no factor, and the step is refused.
pub(crate) fn closed_form_m_step_with_prior(
    plan: &ExecutableModelPlan,
    stats: &SufficientStatistics,
    design: &MuDesign,
    order: ReductionOrder,
    prior: Option<&crate::population_prior::BoundPopulationPrior>,
    unmoved_share: Option<f64>,
) -> Result<ClosedFormUpdate> {
    let block = &stats.blocks[0];
    let basis = &block.basis;
    let q = basis.len();
    let subjects = stats.subjects;
    let n = subjects as f64;
    if design.covariates.len() != subjects || block.subject_first.len() != subjects {
        return Err(MantraError::Validation(
            "an M-step design over another population than its statistics".into(),
        ));
    }

    // The GLS in the whitened basis (`MeanRegression`).
    let regression = MeanRegression::new(plan, design, basis, &block.subject_first, order)?;
    let columns = &regression.columns;
    let k = columns.len();
    let delta: Vec<f64> = if k == 0 {
        Vec::new()
    } else {
        match prior {
            Some(prior) => {
                penalized_regression(plan, columns, &regression.gram, &regression.rhs, prior)?
            }
            None => {
                let gram_factor =
                    cholesky(&regression.gram).map_err(|e| no_factor("mean regression", e))?;
                mantra_engine::solve_cholesky(&gram_factor, &regression.rhs)?
            }
        }
    };
    // Each subject's whitened shift d_i = X_i delta.
    let all: Vec<usize> = (0..k).collect();
    let shift = regression.shift(&all, &delta, subjects);

    // The second moments centered at the new means:
    // (1/N) [sum w z z' + C - sum_i (zbar_i d_i' + d_i zbar_i' - d_i d_i')].
    let mut correction = Accumulator::matrix(order, q, q);
    for i in 0..subjects {
        let (m, d) = (&block.subject_first[i], &shift[i]);
        let term: Vec<Vec<f64>> = (0..q)
            .map(|r| {
                (0..q)
                    .map(|c| m[r] * d[c] + d[r] * m[c] - d[r] * d[c])
                    .collect()
            })
            .collect();
        correction.add(&term);
    }
    let correction = correction.finish();
    let mut centered = vec![vec![0.0; q]; q];
    for r in 0..q {
        for c in 0..q {
            centered[r][c] = (block.second[r][c] - correction[r][c]) / n;
        }
    }

    let free = plan.omega_free_indices();
    let free_basis = sub(basis, &free, &free);
    let mut free_moments = sub(&centered, &free, &free);
    if let Some(prior) = prior {
        conjugate_inverse_wishart(plan, &free_basis, &mut free_moments, n, prior)?;
    }
    let mut unmoved = Vec::new();
    if let Some(share) = unmoved_share {
        for i in 0..free.len() {
            // Whitened, the present variance is one.
            if free_moments[i].iter().all(|v| *v == 0.0) {
                free_moments[i][i] = share;
                unmoved.push(i);
            }
        }
    }
    let free_factor = if !plan.omega_held_cells.is_empty() {
        if !plan.omega_replicas.is_empty() {
            return Err(MantraError::Unsupported(
                "a held covariance cell beside a `same` replica has no derived joint M-step \
                 (issue #209)"
                    .into(),
            ));
        }
        // The constrained maximizer of a held interior cell has no closed form: it is solved on
        // the held chart (issue #209), with the structure's cross-group moments left out as above.
        if let Some(groups) = plan.free_omega_structure() {
            let mut group_of = vec![0usize; free.len()];
            for (g, members) in groups.iter().enumerate() {
                for &position in members {
                    group_of[position] = g;
                }
            }
            for (i, row) in free_moments.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    if group_of[i] != group_of[j] {
                        *cell = 0.0;
                    }
                }
            }
        }
        let pattern = mantra_manifolds::covariance_chart::free_omega_pattern(plan)?
            .ok_or_else(|| MantraError::Validation("a held cell has no chart".into()))?;
        use mantra_manifolds::CovarianceChart;
        super::held_cell::held_cell_factor(
            &pattern,
            &plan.free_omega_chart_point()?,
            &congruence(&free_basis, &free_moments),
        )?
    } else if plan.omega_replicas.is_empty() {
        // The constrained maximizer of a block-diagonal structure is each group's own average: the
        // cross-group moments are not part of it.
        if let Some(groups) = plan.free_omega_structure() {
            let mut group_of = vec![0usize; free.len()];
            for (g, members) in groups.iter().enumerate() {
                for &position in members {
                    group_of[position] = g;
                }
            }
            for (i, row) in free_moments.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    if group_of[i] != group_of[j] {
                        *cell = 0.0;
                    }
                }
            }
        }
        let root = cholesky(&free_moments).map_err(|e| no_factor("second-moment matrix", e))?;
        product_lower(&free_basis, &root)
    } else {
        replica_free_factor(plan, basis, &centered, &free, &free_basis, &free_moments)?
    };

    // The new population values: an intercept on its population parameter's chart, a regressed
    // coefficient on its own (real) value.
    let mut moves = Vec::new();
    let mut values: Vec<(SemanticId, f64)> = Vec::new();
    for (column, d) in columns.iter().zip(&delta) {
        let from = parameter_value(plan, &column.coefficient)?;
        let to = if column.intercept {
            let reference = plan
                .mu_reference
                .of_population(&column.coefficient)
                .ok_or_else(|| MantraError::Numerical("a mu-reference disappeared".into()))?;
            reference.chart.inverse(reference.chart.forward(from) + d)
        } else {
            from + d
        };
        if !to.is_finite() {
            return Err(MantraError::Numerical(format!(
                "the closed-form update of {} left its chart ({from} by {d})",
                column.coefficient.0
            )));
        }
        moves.push(PopulationMove {
            population: column.coefficient.clone(),
            effect: plan.eta_ids[column.effect].clone(),
            from,
            to,
        });
        values.push((column.coefficient.clone(), to));
    }
    let with_values = with_fixed_values(plan, &values)?;
    let updated = with_values.with_free_omega_factor(&free_factor)?;
    Ok(ClosedFormUpdate {
        plan: updated,
        base: with_values,
        shift,
        moves,
        unmoved,
        values,
        free_factor,
    })
}

/// Omega's free factor where `same` replicas tie a principal sub-block of the free effects to
/// replica blocks uncorrelated with everything else. With the source ordered first in its group,
/// `p(eta_s) p(eta_o | eta_s)` separates the complete-data likelihood into
/// `Omega_ss = (S_ss + sum_r S_rr) / (1 + R)`, `B = S_os S_ss^-1` and
/// `Omega_o|s = S_oo - S_os S_ss^-1 S_so`, all in latent units; the new free matrix is assembled
/// from them and factored once (the free block's structure kept).
fn replica_free_factor(
    plan: &ExecutableModelPlan,
    basis: &[Vec<f64>],
    centered: &[Vec<f64>],
    free: &[usize],
    free_basis: &[Vec<f64>],
    free_moments: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let latent_free = congruence(free_basis, free_moments);
    let m = free.len();
    let groups: Vec<Vec<usize>> = plan
        .free_omega_structure()
        .unwrap_or_else(|| vec![(0..m).collect()]);
    let mut omega = vec![vec![0.0; m]; m];
    // The replicas of each source, in the source's order (one compiled replica per block).
    let mut sources: Vec<(Vec<usize>, Vec<Vec<usize>>)> = Vec::new();
    for replica in &plan.omega_replicas {
        match sources
            .iter_mut()
            .find(|(source, _)| *source == replica.source_indices)
        {
            Some((_, blocks)) => blocks.push(replica.replica_indices.clone()),
            None => sources.push((
                replica.source_indices.clone(),
                vec![replica.replica_indices.clone()],
            )),
        }
    }
    let mut done = vec![false; groups.len()];
    for (source_indices, replicas) in &sources {
        let source: Vec<usize> = source_indices
            .iter()
            .map(|index| {
                free.iter().position(|f| f == index).ok_or_else(|| {
                    MantraError::Validation("a covariance replica's source is not free".into())
                })
            })
            .collect::<Result<_>>()?;
        let g = groups
            .iter()
            .position(|members| members.contains(&source[0]))
            .ok_or_else(|| {
                MantraError::Validation("a replica source outside every group".into())
            })?;
        if done[g] || !source.iter().all(|p| groups[g].contains(p)) {
            return Err(MantraError::Unsupported(
                "replica sources that share a group or span groups have no derived joint update \
(issue #307)"
                    .into(),
            ));
        }
        done[g] = true;
        let others: Vec<usize> = groups[g]
            .iter()
            .copied()
            .filter(|p| !source.contains(p))
            .collect();
        // Every replica block of this source, in latent units, in the source's order.
        let mut pooled = sub(&latent_free, &source, &source);
        for indices in replicas {
            let local_basis = sub(basis, indices, indices);
            let local = congruence(&local_basis, &sub(centered, indices, indices));
            for (a, row) in pooled.iter_mut().enumerate() {
                for (b, cell) in row.iter_mut().enumerate() {
                    *cell += local[a][b];
                }
            }
        }
        let count = 1.0 + replicas.len() as f64;
        for row in pooled.iter_mut() {
            for cell in row.iter_mut() {
                *cell /= count;
            }
        }
        let s_ss = sub(&latent_free, &source, &source);
        let s_os = sub(&latent_free, &others, &source);
        let s_oo = sub(&latent_free, &others, &others);
        let ss_factor = cholesky(&s_ss).map_err(|e| no_factor("source moment block", e))?;
        // B = S_os S_ss^-1, row by row.
        let b: Vec<Vec<f64>> = s_os
            .iter()
            .map(|row| mantra_engine::solve_cholesky(&ss_factor, row))
            .collect::<Result<_>>()?;
        // Omega_os = B Omega_ss; Omega_oo = Omega_o|s + B Omega_ss B^T with
        // Omega_o|s = S_oo - B S_so.
        let o = others.len();
        let s = source.len();
        for (a, &pa) in source.iter().enumerate() {
            for (c, &pc) in source.iter().enumerate() {
                omega[pa][pc] = pooled[a][c];
            }
        }
        for i in 0..o {
            for (c, &pc) in source.iter().enumerate() {
                let value: f64 = (0..s).map(|a| b[i][a] * pooled[a][c]).sum();
                omega[others[i]][pc] = value;
                omega[pc][others[i]] = value;
            }
            for j in 0..o {
                let conditional = s_oo[i][j] - (0..s).map(|a| b[i][a] * s_os[j][a]).sum::<f64>();
                let explained: f64 = (0..s)
                    .flat_map(|a| (0..s).map(move |c| (a, c)))
                    .map(|(a, c)| b[i][a] * pooled[a][c] * b[j][c])
                    .sum();
                omega[others[i]][others[j]] = conditional + explained;
            }
        }
    }
    for (g, members) in groups.iter().enumerate() {
        if done[g] {
            continue;
        }
        for &i in members {
            for &j in members {
                omega[i][j] = latent_free[i][j];
            }
        }
    }
    cholesky(&omega).map_err(|e| no_factor("replica-tied Omega", e))
}

fn parameter_value(plan: &ExecutableModelPlan, id: &SemanticId) -> Result<f64> {
    plan.model
        .parameters
        .iter()
        .find(|p| p.id == *id)
        .map(|p| p.value)
        .ok_or_else(|| MantraError::Validation(format!("no population parameter {}", id.0)))
}

/// The plan with the given structural parameters at the given natural values, every other free
/// fixed effect where it is.
pub(crate) fn with_fixed_values(
    plan: &ExecutableModelPlan,
    values: &[(SemanticId, f64)],
) -> Result<ExecutableModelPlan> {
    if values.is_empty() {
        return Ok(plan.clone());
    }
    let free = plan.free_fixed_parameter_ids();
    let mut coordinates = plan.free_fixed_coordinates();
    for (id, value) in values {
        let position = free.iter().position(|f| f == id).ok_or_else(|| {
            MantraError::Validation(format!("{} is not a free fixed effect", id.0))
        })?;
        let domain = plan
            .model
            .parameters
            .iter()
            .find(|p| p.id == *id)
            .map(|p| p.domain)
            .ok_or_else(|| MantraError::Validation(format!("no population parameter {}", id.0)))?;
        coordinates[position] = domain.to_coordinate(*value)?;
    }
    plan.with_free_fixed_coordinates(&coordinates)
}

/// The GLS `gram delta = rhs` with the population prior added at the plan's point moved by
/// `delta` along each column's chart coordinate (the mu chart is the fit chart, and a regressed
/// coefficient's is its value): Newton on `1/2 d'Gd - d'r - log pi`, with the prior's positive
/// semidefinite metric in place of its Hessian where the sum is not positive definite, and a
/// backtracking test on the objective. A Gaussian on the coordinates is one exact step.
fn penalized_regression(
    plan: &ExecutableModelPlan,
    columns: &[Column],
    gram: &[Vec<f64>],
    rhs: &[f64],
    prior: &crate::population_prior::BoundPopulationPrior,
) -> Result<Vec<f64>> {
    let point = crate::read_coordinates(plan)?;
    let fixed = point.layout().range(crate::ParameterBlockKind::Fixed);
    let free_ids = plan.free_fixed_parameter_ids();
    let index: Vec<usize> = columns
        .iter()
        .map(|column| {
            free_ids
                .iter()
                .position(|id| *id == column.coefficient)
                .map(|offset| fixed.start + offset)
                .ok_or_else(|| {
                    MantraError::Numerical(format!(
                        "the mu-referenced coefficient {} has no free coordinate",
                        column.coefficient.0
                    ))
                })
        })
        .collect::<Result<_>>()?;
    let x0 = point.to_vec();
    let k = columns.len();
    let at = |delta: &[f64]| -> Vec<f64> {
        let mut x = x0.clone();
        for (c, &i) in index.iter().enumerate() {
            x[i] += delta[c];
        }
        x
    };
    let objective = |delta: &[f64]| -> Result<f64> {
        let quadratic: f64 = (0..k)
            .map(|c| {
                0.5 * delta[c] * (0..k).map(|d| gram[c][d] * delta[d]).sum::<f64>()
                    - delta[c] * rhs[c]
            })
            .sum();
        Ok(quadratic + prior.value(&at(delta))?)
    };
    let mut delta = vec![0.0; k];
    let mut value = objective(&delta)?;
    for _ in 0..100 {
        let x = at(&delta);
        let term = prior.term(&x)?;
        let gradient: Vec<f64> = (0..k)
            .map(|c| {
                (0..k).map(|d| gram[c][d] * delta[d]).sum::<f64>() - rhs[c]
                    + term.gradient[index[c]]
            })
            .collect();
        let with = |matrix: &[Vec<f64>]| -> Vec<Vec<f64>> {
            (0..k)
                .map(|c| {
                    (0..k)
                        .map(|d| gram[c][d] + matrix[index[c]][index[d]])
                        .collect()
                })
                .collect()
        };
        let factor = match cholesky(&with(&term.hessian)) {
            Ok(factor) => factor,
            Err(_) => {
                let mut metric = vec![vec![0.0; x.len()]; x.len()];
                prior.add_metric(&x, &mut metric)?;
                cholesky(&with(&metric)).map_err(|e| no_factor("penalized mean regression", e))?
            }
        };
        let step: Vec<f64> = mantra_engine::solve_cholesky(&factor, &gradient)?
            .into_iter()
            .map(|g| -g)
            .collect();
        let mut alpha = 1.0;
        let mut accepted = None;
        for _ in 0..40 {
            let trial: Vec<f64> = delta
                .iter()
                .zip(&step)
                .map(|(d, s)| d + alpha * s)
                .collect();
            if let Ok(trial_value) = objective(&trial) {
                if trial_value.is_finite() && trial_value <= value {
                    accepted = Some((trial, trial_value));
                    break;
                }
            }
            alpha *= 0.5;
        }
        let Some((next, next_value)) = accepted else {
            break;
        };
        let size = step.iter().map(|s| (alpha * s).abs()).fold(0.0, f64::max);
        let scale = next.iter().map(|d| d.abs()).fold(1.0, f64::max);
        delta = next;
        value = next_value;
        if size <= 1e-14 * scale {
            break;
        }
    }
    Ok(delta)
}

/// The conjugate update of each Omega group an inverse-Wishart covers: its whitened moments
/// `S_w` become `(N S_w + B^-1 Psi B^-T) / (N + nu + q + 1)`, `B` the group's block of the free
/// factor the statistics are whitened by, which is `(N S + Psi) / (N + nu + q + 1)` in latent
/// units.
fn conjugate_inverse_wishart(
    plan: &ExecutableModelPlan,
    free_basis: &[Vec<f64>],
    free_moments: &mut [Vec<f64>],
    n: f64,
    prior: &crate::population_prior::BoundPopulationPrior,
) -> Result<()> {
    use crate::population_prior::resolve::{BlockKey, ResolvedFactor};
    for factor in &prior.resolved_factors() {
        let ResolvedFactor::InverseWishart {
            level,
            positions,
            density,
            ..
        } = factor
        else {
            continue;
        };
        if *level != BlockKey::Omega {
            continue;
        }
        if !plan.omega_replicas.is_empty() {
            return Err(MantraError::Validation(
                "iterative-two-stage: an inverse-Wishart on Omega with `same` replicas has no \
                 conjugate M-step (the replicas are further observations of a sub-block of the \
                 unit); fit it with a marginal optimizer"
                    .into(),
            ));
        }
        let q = positions.len();
        let block = sub(free_basis, positions, positions);
        // B^-1 Psi B^-T, column by column through triangular solves.
        let scale = &density.scale;
        let mut half = vec![vec![0.0; q]; q];
        for j in 0..q {
            let column: Vec<f64> = (0..q).map(|i| scale[i][j]).collect();
            let solved = solve_cholesky_forward_substitution(&block, &column)?;
            for i in 0..q {
                half[i][j] = solved[i];
            }
        }
        let mut whitened = vec![vec![0.0; q]; q];
        for i in 0..q {
            let row = half[i].clone();
            let solved = solve_cholesky_forward_substitution(&block, &row)?;
            whitened[i][..q].copy_from_slice(&solved[..q]);
        }
        let denominator = n + density.nu + q as f64 + 1.0;
        for (a, &i) in positions.iter().enumerate() {
            for (b, &j) in positions.iter().enumerate() {
                free_moments[i][j] = (n * free_moments[i][j]
                    + 0.5 * (whitened[a][b] + whitened[b][a]))
                    / denominator;
            }
        }
    }
    Ok(())
}
