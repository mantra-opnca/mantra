//! What the first-order Gaussian law at `eta = 0` reads beside `J Omega J^T + diag(Var)`
//! (issue #494), each exact in the parameters:
//!
//! - [`LeafFold`]: an expression that reads a free `omega` cell or a residual parameter. The read
//!   moves the mean, `J` and the residual variance, so it is differentiated as a fixed coordinate of
//!   its own and folded onto the coordinate it reads, `T' s` for the score and `T' F T` for the Fisher
//!   information. A Fisher information has no term in the reads' own curvature: it multiplies the
//!   expected score, which is zero.
//! - [`joint_prior`] and [`covariate_records`]: a FREM plan's continuous baseline covariates. The
//!   first-order law of the records and the observed covariates' coordinates is one Gaussian with
//!   covariance `J_+ S J_+^T + R`, `S` the joint covariance of effects and coordinates: an observed
//!   covariate is a record that reads its own coordinate with no residual, and a missing one is left
//!   out, which is its marginalization.
//! - [`process_noise_law`]: a plan whose process noise has an exact Kalman law. Given the effects the
//!   records are jointly Gaussian with a dense covariance `C(theta)`, which takes the place of the
//!   diagonal `R`.

use mantra_data::SubjectEvents;
use mantra_model::frem::CompiledFremBlock;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::first_order_marginal::{Layout, RecordJets, RecordTerms};
use crate::population_conditional_nll_closure::OmegaPrecomputedDerivatives;
use crate::OmegaCellFold;

/// A plan whose free `omega` and `sigma` reads are fixed coordinates of their own, and how each of
/// its law's coordinates moves with the original plan's.
pub(crate) struct LeafFold {
    pub(crate) plan: ExecutableModelPlan,
    /// Per coordinate of `plan`'s law: the original coordinates it moves with, and its derivative in
    /// each. Empty for a read of a held parameter.
    rows: Vec<Vec<(usize, f64)>>,
    dimension: usize,
}

impl LeafFold {
    /// `None` for a plan that reads no free leaf.
    pub(crate) fn new(model: &ExecutableModelPlan) -> Result<Option<Self>> {
        if model.free_omega_sigma_reads().is_empty() {
            return Ok(None);
        }
        let original = Layout::of(model)?;
        let (p, residual) = (original.p(), original.free_residual.len());
        let mut rows: Vec<Vec<(usize, f64)>> = (0..p).map(|a| vec![(a, 1.0)]).collect();
        let cells = OmegaCellFold::new(model, &OmegaPrecomputedDerivatives::for_omega(model)?)?;
        if let Some(cells) = &cells {
            for row in cells.cell_jacobian() {
                let moved = row.iter().enumerate().filter(|(_, d)| **d != 0.0);
                rows.push(moved.map(|(c, &d)| (p + residual + c, d)).collect());
            }
        }
        let plan = cells.map_or_else(|| model.clone(), |cells| cells.plan);
        let plan = match plan.with_structural_sigma_coordinates() {
            None => plan,
            Some(shadow) => {
                // A shadow is on its own residual parameter's chart.
                rows.extend(shadow.residual_indices.iter().map(|&index| {
                    if original.slot_rows.is_empty() {
                        let own = original.free_residual.iter().position(|&ri| ri == index);
                        own.map(|c| (p + c, 1.0)).into_iter().collect()
                    } else {
                        let rate = original.chart_rate(index);
                        let slot = original.slot_rows[index].iter();
                        slot.map(|&(c, d)| (p + c, d / rate)).collect()
                    }
                }));
                shadow.plan
            }
        };
        rows.extend((p..original.dimension).map(|a| vec![(a, 1.0)]));
        Ok(Some(Self {
            plan,
            rows,
            dimension: original.dimension,
        }))
    }

    /// `T' s`.
    pub(crate) fn vector(&self, extended: &[f64]) -> Result<Vec<f64>> {
        if extended.len() != self.rows.len() {
            return Err(MantraError::Validation(format!(
                "the first-order law has {} coordinates where its leaf reads give {}",
                extended.len(),
                self.rows.len()
            )));
        }
        let mut out = vec![0.0; self.dimension];
        for (value, row) in extended.iter().zip(&self.rows) {
            for &(c, derivative) in row {
                out[c] += value * derivative;
            }
        }
        Ok(out)
    }

    /// `T' F T`.
    pub(crate) fn matrix(&self, extended: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        let columns = extended
            .iter()
            .map(|row| self.vector(row))
            .collect::<Result<Vec<_>>>()?;
        let folded = (0..self.dimension)
            .map(|c| self.vector(&columns.iter().map(|row| row[c]).collect::<Vec<_>>()))
            .collect::<Result<Vec<_>>>()?;
        // The two sums of a symmetric pair differ in their order.
        Ok((0..self.dimension)
            .map(|i| {
                (0..self.dimension)
                    .map(|j| folded[i.max(j)][i.min(j)])
                    .collect()
            })
            .collect())
    }
}

/// The joint covariance `S` of `[eta; z]` of a FREM plan and its derivatives, over Omega's chart
/// coordinates (`omega_derivatives`, the response block's own) and then the FREM block's.
pub(crate) struct JointPrior {
    pub(crate) covariance: Vec<Vec<f64>>,
    pub(crate) derivatives: Vec<Vec<Vec<f64>>>,
}

/// `dL` of `L L^T = W` along a symmetric `dW`: `L Phi(L^-1 dW L^-T)`, `Phi` the lower triangle with
/// half the diagonal.
fn factor_derivative(lower: &[Vec<f64>], dw: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let q = lower.len();
    let forward = |b: Vec<f64>| -> Vec<f64> {
        let mut y = b;
        for i in 0..q {
            let known: f64 = (0..i).map(|k| lower[i][k] * y[k]).sum();
            y[i] = (y[i] - known) / lower[i][i];
        }
        y
    };
    // Rows of `L^-1 dW` transposed, then the other side.
    let half: Vec<Vec<f64>> = (0..q)
        .map(|c| forward(dw.iter().map(|row| row[c]).collect()))
        .collect();
    let whitened: Vec<Vec<f64>> = (0..q)
        .map(|i| forward(half.iter().map(|column| column[i]).collect()))
        .collect();
    let phi = |i: usize, j: usize| match i.cmp(&j) {
        std::cmp::Ordering::Greater => whitened[i][j],
        std::cmp::Ordering::Equal => 0.5 * whitened[i][i],
        std::cmp::Ordering::Less => 0.0,
    };
    (0..q)
        .map(|i| {
            (0..q)
                .map(|j| (j..=i).map(|k| lower[i][k] * phi(k, j)).sum())
                .collect()
        })
        .collect()
}

pub(crate) fn joint_prior(
    plan: &ExecutableModelPlan,
    block: &CompiledFremBlock,
    omega_derivatives: &[Vec<Vec<f64>>],
) -> Result<JointPrior> {
    let (q, k) = (block.response_dimension, block.dimension());
    if let Some(kind) = if block.categories.is_some() {
        Some("a categorical covariate, whose cells make the records' law a mixture")
    } else {
        (0..k)
            .any(|row| block.is_ordinal(row))
            .then_some("an ordinal covariate, seen as an interval of its latent coordinate")
    } {
        return Err(MantraError::Unsupported(format!(
            "the first-order Gaussian law covers a FREM plan's continuous baseline covariates; this \
             plan has {kind}, and no Gaussian law of the records and the covariates has that term"
        )));
    }
    let n = q + k;
    let lee = plan.omega_lower()?;
    let mut factor = vec![vec![0.0; n]; n];
    for i in 0..q {
        factor[i][..q].copy_from_slice(&lee[i]);
    }
    for (row, entries) in block.rows.iter().enumerate() {
        factor[q + row].copy_from_slice(entries);
    }
    let covariance = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i < q && j < q {
                        plan.omega[i][j]
                    } else {
                        (0..=i.min(j)).map(|c| factor[i][c] * factor[j][c]).sum()
                    }
                })
                .collect()
        })
        .collect();
    let mut derivatives =
        Vec::with_capacity(omega_derivatives.len() + block.coordinate_dimension());
    for dw in omega_derivatives {
        let mut derivative = vec![vec![0.0; n]; n];
        for i in 0..q {
            derivative[i][..q].copy_from_slice(&dw[i]);
        }
        // The covariate rows of the factor are held, so the cross block moves with `Lee`.
        let dl = factor_derivative(lee, dw);
        for (row, entries) in block.rows.iter().enumerate() {
            for (i, moved) in dl.iter().enumerate() {
                let value: f64 = (0..q).map(|c| entries[c] * moved[c]).sum();
                derivative[q + row][i] = value;
                derivative[i][q + row] = value;
            }
        }
        derivatives.push(derivative);
    }
    for _ in block.free_means() {
        derivatives.push(vec![vec![0.0; n]; n]);
    }
    for &(i, j) in &block.factor_entries {
        let rate = if i == j { factor[i][i] } else { 1.0 };
        let mut derivative = vec![vec![0.0; n]; n];
        for (b, row) in factor.iter().enumerate() {
            derivative[i][b] += rate * row[j];
            derivative[b][i] += rate * row[j];
        }
        derivatives.push(derivative);
    }
    Ok(JointPrior {
        covariance,
        derivatives,
    })
}

/// Widens a FREM subject's records' terms over the joint latent vector and adds its observed
/// covariates' records and residuals; the covariates' term of `-ln p` for the recorded values'
/// scale.
pub(crate) fn covariate_records(
    plan: &ExecutableModelPlan,
    block: &CompiledFremBlock,
    layout: &Layout,
    terms: &mut Vec<RecordTerms<f64>>,
    residuals: &mut Vec<f64>,
) -> Result<f64> {
    let (q, d) = (layout.q, layout.dimension);
    for term in terms.iter_mut() {
        term.j.resize(q, 0.0);
        for row in term.dj.iter_mut().flatten() {
            row.resize(q, 0.0);
        }
    }
    let binding = plan.frem_binding().ok_or_else(|| {
        MantraError::Validation("the subject's FREM covariates were not bound".into())
    })?;
    let means = block.free_means();
    for (&row, &z) in binding.observed.iter().zip(&binding.coordinates) {
        let mut j = vec![0.0; q];
        j[block.response_dimension + row] = 1.0;
        let mut dmu = vec![0.0; d];
        if let Some(m) = means.iter().position(|&k| k == row) {
            dmu[layout.covariate_means.start + m] = 1.0;
        }
        terms.push(RecordTerms {
            mean: block.means[row],
            dmu,
            j,
            dj: (0..d)
                .map(|a| (a < layout.p()).then(|| vec![0.0; q]))
                .collect(),
            var: 0.0,
            dvar: vec![0.0; d],
        });
        residuals.push(z - block.means[row]);
    }
    Ok(-binding.log_jacobian)
}

/// The records' covariance given the random effects and its derivatives over the law's coordinates,
/// over the first records of the law.
pub(crate) struct RecordsCovariance {
    pub(crate) covariance: Vec<Vec<f64>>,
    pub(crate) derivatives: Vec<Vec<Vec<f64>>>,
}

/// The records of a plan with process noise at `eta = 0`: their terms, whose own variances are zero,
/// and their covariance given the effects. `model` is not bound: the law binds it.
pub(crate) fn process_noise_law(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    layout: &Layout,
    jets: &[RecordJets<f64>],
) -> Result<(Vec<RecordTerms<f64>>, RecordsCovariance)> {
    let q = model.eta_dimension();
    let law = mantra_engine::sde_kalman::records_law(model, subject, &vec![0.0; q])?;
    if law.mean.len() != jets.len() {
        return Err(MantraError::Validation(format!(
            "the records' law has {} records where the subject has {} observed ones",
            law.mean.len(),
            jets.len()
        )));
    }
    let (p, p_full, d) = (
        layout.p(),
        model.fixed_parameter_ids.len(),
        layout.dimension,
    );
    let eta = p_full + model.residual_parameter_count();
    // Where a coordinate of the law sits in `[fixed; residual; eta]`.
    let source = |a: usize| -> Option<usize> {
        if a < p {
            Some(layout.free_fixed[a])
        } else {
            layout.free_residual.get(a - p).map(|ri| p_full + ri)
        }
    };
    let terms = jets
        .iter()
        .zip(law.mean.iter().zip(&law.mean_jacobian))
        .map(|(record, (&mean, jacobian))| RecordTerms {
            mean,
            dmu: (0..d)
                .map(|a| source(a).map_or(0.0, |c| jacobian[c]))
                .collect(),
            j: jacobian[eta..].to_vec(),
            dj: (0..d)
                .map(|a| (a < p).then(|| record.fixed_eta_row(layout.free_fixed[a], p_full)))
                .collect(),
            var: 0.0,
            dvar: vec![0.0; d],
        })
        .collect();
    let n = law.mean.len();
    let derivatives = (0..d)
        .map(|a| {
            source(a).map_or_else(
                || vec![vec![0.0; n]; n],
                |c| law.covariance_derivatives[c].clone(),
            )
        })
        .collect();
    Ok((
        terms,
        RecordsCovariance {
            covariance: law.covariance,
            derivatives,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::factor_derivative;

    /// `dL L^T + L dL^T = dW` with `dL` lower triangular, which has one solution.
    #[test]
    fn the_factors_derivative_gives_the_matrixs_back() {
        let lower = [
            vec![0.7, 0.0, 0.0],
            vec![-0.4, 1.3, 0.0],
            vec![2.0, 0.1, 0.05],
        ];
        let dw = [
            vec![0.3, 0.2, -1.0],
            vec![0.2, 0.0, 0.6],
            vec![-1.0, 0.6, 4.0],
        ];
        let dl = factor_derivative(&lower, &dw);
        for i in 0..3 {
            for j in 0..3 {
                if j > i {
                    assert_eq!(dl[i][j], 0.0);
                }
                let back: f64 = (0..3)
                    .map(|k| dl[i][k] * lower[j][k] + lower[i][k] * dl[j][k])
                    .sum();
                assert!((back - dw[i][j]).abs() < 1e-12, "[{i}][{j}] {back}");
            }
        }
    }
}
