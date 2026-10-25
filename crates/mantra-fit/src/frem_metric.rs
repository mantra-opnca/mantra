//! The metric block of a FREM plan's covariate coordinates (issue #212).
//!
//! The FREM block's chart coordinates are the covariate means and the joint factor's covariate
//! rows `[Lze Lzz]`. Given the response effects' latent coordinates `w` (`eta = Lee w`), a
//! subject's observed covariate coordinates are `z_O | w ~ N(mu_O + Lze_O w, S_OO)` with
//! `S = Lzz Lzz'`. The block is the Fisher information that density carries about the
//! coordinates with `w` taken as observed, `w ~ N(0, I)` (`E[w w'] = I`), summed over the
//! subjects' observed patterns: the analogue of the Omega block's rule that a coordinate takes
//! the information its random effects would carry if they were observed
//! (`metric_blocks::random_effect_information_diagonal`). With `T T' = S_OO`,
//!
//! ```text
//! I_ab = (T^-1 dmu_a)'(T^-1 dmu_b) + sum_j (T^-1 dLze_a e_j)'(T^-1 dLze_b e_j)
//!        + 0.5 <T^-1 dS_a T^-T, T^-1 dS_b T^-T>,
//! ```
//!
//! every product a triangular solve. It shapes a fitter's step and trust region; nothing
//! reports it as an information about the population.
//!
//! A shift of a covariate coordinate by a categorical level (issue #302) moves the mean of the
//! subjects in the cells its term matches, so its tangent is a mean tangent there and zero
//! elsewhere. A subject is taken in its observed cell, or, where a category is missing, in each
//! cell its observed categories allow, weighted by the cell probabilities renormalized over them:
//! the complete-data information with the missing category's expectation taken.

use mantra_data::SegmentedPopulation;
use mantra_model::frem::CompiledFremBlock;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

/// `x` with `T x = y`.
fn forward(lower: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; y.len()];
    for i in 0..y.len() {
        let partial: f64 = (0..i).map(|k| lower[i][k] * x[k]).sum();
        x[i] = (y[i] - partial) / lower[i][i];
    }
    x
}

/// One coordinate's derivatives of `mu_O`, `Lze_O` (`|O| x q`) and `S_OO` at a pattern.
/// A tangent whitened by `T`: the mean, `Lze`'s columns and `T^-1 dS T^-T`.
type Whitened = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>);

struct Tangent {
    mean: Vec<f64>,
    cross: Vec<Vec<f64>>,
    covariance: Vec<Vec<f64>>,
}

fn tangents(block: &CompiledFremBlock, observed: &[usize], class: Option<usize>) -> Vec<Tangent> {
    let q = block.response_dimension;
    let k = block.dimension();
    let p = observed.len();
    let lzz = block.covariate_factor();
    let position = |row: usize| observed.iter().position(|&o| o == row);
    let mut out = Vec::with_capacity(block.coordinate_dimension());
    for &index in &block.free_means() {
        let mut mean = vec![0.0; p];
        if let Some(at) = position(index) {
            mean[at] = 1.0;
        }
        out.push(Tangent {
            mean,
            cross: vec![vec![0.0; q]; p],
            covariance: vec![vec![0.0; p]; p],
        });
    }
    if let Some(categories) = &block.categories {
        for index in block.free_shifts() {
            let shift = &categories.shifts[index];
            let mut mean = vec![0.0; p];
            if let mantra_model::frem_categorical::ShiftTarget::Coordinate(row) = shift.target {
                if let (Some(at), Some(class)) = (position(row), class) {
                    if categories.matches(&shift.term, class) {
                        mean[at] = 1.0;
                    }
                }
            }
            out.push(Tangent {
                mean,
                cross: vec![vec![0.0; q]; p],
                covariance: vec![vec![0.0; p]; p],
            });
        }
    }
    for &(i, j) in &block.factor_entries {
        let row = i - q;
        let mut cross = vec![vec![0.0; q]; p];
        let mut covariance = vec![vec![0.0; p]; p];
        if j < q {
            if let Some(at) = position(row) {
                cross[at][j] = 1.0;
            }
        } else {
            // dLzz = rate E_(row, column); dS = dLzz Lzz' + Lzz dLzz'.
            let column = j - q;
            let rate = if i == j { lzz[row][column] } else { 1.0 };
            let mut d_lzz = vec![vec![0.0; k]; k];
            d_lzz[row][column] = rate;
            for (a, &oa) in observed.iter().enumerate() {
                for (b, &ob) in observed.iter().enumerate() {
                    covariance[a][b] = (0..k)
                        .map(|c| d_lzz[oa][c] * lzz[ob][c] + lzz[oa][c] * d_lzz[ob][c])
                        .sum();
                }
            }
        }
        out.push(Tangent {
            mean: vec![0.0; p],
            cross,
            covariance,
        });
    }
    out
}

/// The FREM block's complete-data metric over the population (see the module documentation);
/// empty for a plan without FREM. The plan must be bound to the population's declarations.
pub(crate) fn frem_complete_data_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<Vec<Vec<f64>>> {
    let Some(block) = model.frem() else {
        return Ok(Vec::new());
    };
    let n = block.coordinate_dimension();
    let q = block.response_dimension;
    let mut metric = vec![vec![0.0; n]; n];
    // Subjects share an observed pattern's block in a cell; it is computed once per pattern and
    // cell, with the subjects' summed weight.
    let mut patterns: std::collections::BTreeMap<(Vec<usize>, Option<usize>), f64> =
        Default::default();
    let weights = model
        .population_mixture
        .as_ref()
        .map(|mixture| mixture.weights.values().to_vec());
    for subject in &population.subjects {
        let binding = mantra_engine::frem::subject_frem_binding(model, subject)?
            .ok_or_else(|| MantraError::Validation("a FREM plan without a FREM block".into()))?;
        match (&block.categories, &weights) {
            (Some(_), Some(weights)) => {
                let admissible = mantra_engine::frem::admissible_classes(model, subject)?;
                let total: f64 = admissible.iter().map(|&k| weights[k]).sum();
                for k in admissible {
                    *patterns
                        .entry((binding.observed.clone(), Some(k)))
                        .or_default() += weights[k] / total;
                }
            }
            _ => *patterns.entry((binding.observed, None)).or_default() += 1.0,
        }
    }
    for ((observed, class), count) in patterns {
        if observed.is_empty() {
            continue;
        }
        let lower = block.conditional_factor(&observed)?;
        let p = observed.len();
        let whitened: Vec<Whitened> = tangents(block, &observed, class)
            .into_iter()
            .map(|tangent| {
                let mean = forward(&lower, &tangent.mean);
                let cross: Vec<Vec<f64>> = (0..q)
                    .map(|j| {
                        let column: Vec<f64> = (0..p).map(|a| tangent.cross[a][j]).collect();
                        forward(&lower, &column)
                    })
                    .collect();
                // W = T^-1 dS T^-T: solve columns, then rows.
                let half: Vec<Vec<f64>> = (0..p)
                    .map(|b| {
                        let column: Vec<f64> = (0..p).map(|a| tangent.covariance[a][b]).collect();
                        forward(&lower, &column)
                    })
                    .collect();
                let covariance: Vec<Vec<f64>> = (0..p)
                    .map(|a| {
                        let row: Vec<f64> = (0..p).map(|b| half[b][a]).collect();
                        forward(&lower, &row)
                    })
                    .collect();
                (mean, cross, covariance)
            })
            .collect();
        for a in 0..n {
            for b in 0..=a {
                let (ma, ca, sa) = &whitened[a];
                let (mb, cb, sb) = &whitened[b];
                let mut value: f64 = ma.iter().zip(mb).map(|(x, y)| x * y).sum();
                for j in 0..q {
                    value += ca[j].iter().zip(&cb[j]).map(|(x, y)| x * y).sum::<f64>();
                }
                value += 0.5
                    * sa.iter()
                        .flatten()
                        .zip(sb.iter().flatten())
                        .map(|(x, y)| x * y)
                        .sum::<f64>();
                metric[a][b] += count * value;
                metric[b][a] = metric[a][b];
            }
        }
    }
    Ok(metric)
}
