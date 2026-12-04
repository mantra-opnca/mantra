//! The sparse solvers on the least-squares surrogate: sequentially thresholded least squares and
//! the LASSO path, each giving one support per setting, and the unpenalized fit of a support.
//!
//! Every routine reads a list of row indices, so a fold or a bootstrap resample is the same code
//! on another list. Thresholds and penalties act on scaled coefficients; what is reported is
//! always the unpenalized fit in the columns' own units.

#![allow(clippy::needless_range_loop)]

use crate::library::CompiledLibrary;
use crate::request::{ColumnScale, SolverSpec};
use mantra_engine::prior_whitening::inverse_from_cholesky;
use mantra_fit::group_lasso::solver::{
    proximal_newton, GroupPenalty, SmoothEvaluation, SmoothObjective,
};
use mantra_types::math;

/// The regression's data: one column per library term.
#[derive(Debug, Clone, Copy)]
pub struct Regression<'a> {
    pub columns: &'a [Vec<f64>],
    pub y: &'a [f64],
    pub weights: &'a [f64],
    /// Each row's teacher variance (`teacher_sd^2`); not a number where the row carries none.
    pub teacher_variance: &'a [f64],
    /// The terms a search reads: every term whose column repeats no earlier term's.
    pub active: &'a [usize],
}

/// The unpenalized weighted least-squares fit of a support, with an intercept.
#[derive(Debug, Clone, PartialEq)]
pub struct SupportFit {
    pub support: Vec<usize>,
    pub intercept: f64,
    /// One per support term, in the columns' own units.
    pub coefficients: Vec<f64>,
    pub weighted_rss: f64,
    pub rows: usize,
    /// The surrogate's standard errors (intercept, then coefficients); none without a residual
    /// degree of freedom.
    pub standard_errors: Option<(f64, Vec<f64>)>,
}

impl SupportFit {
    /// The fitted value at a row's term values.
    pub fn predict(&self, values: impl Fn(usize) -> f64) -> f64 {
        self.intercept
            + self
                .support
                .iter()
                .zip(&self.coefficients)
                .map(|(&k, b)| b * values(k))
                .sum::<f64>()
    }
}

/// Weighted moments of the rows: the total weight, each column's mean and the output's.
struct Moments {
    total: f64,
    means: Vec<f64>,
    y_mean: f64,
}

fn moments(reg: &Regression, rows: &[usize], terms: &[usize]) -> Moments {
    let total: f64 = rows.iter().map(|&i| reg.weights[i]).sum();
    let mean = |v: &[f64]| rows.iter().map(|&i| reg.weights[i] * v[i]).sum::<f64>() / total;
    Moments {
        total,
        means: terms.iter().map(|&k| mean(&reg.columns[k])).collect(),
        y_mean: mean(reg.y),
    }
}

/// Each column's scale over the rows: its weighted standard deviation, or one. A column that is
/// constant over the rows is named.
pub fn scales(
    reg: &Regression,
    rows: &[usize],
    rule: ColumnScale,
) -> std::result::Result<Vec<f64>, String> {
    let all: Vec<usize> = (0..reg.columns.len()).collect();
    let m = moments(reg, rows, &all);
    (0..reg.columns.len())
        .map(|k| {
            let variance = rows
                .iter()
                .map(|&i| reg.weights[i] * (reg.columns[k][i] - m.means[k]).powi(2))
                .sum::<f64>()
                / m.total;
            if variance <= 0.0 {
                return Err(format!("term {k} is constant over the rows"));
            }
            Ok(match rule {
                ColumnScale::PerColumnSd => variance.sqrt(),
                ColumnScale::None => 1.0,
            })
        })
        .collect()
}

/// The centred, scaled normal equations of `terms`, each divided by the total weight: the Gram
/// matrix, the moment with the output, and the output's centred second moment.
struct Normal {
    gram: Vec<Vec<f64>>,
    moment: Vec<f64>,
    yy: f64,
    moments: Moments,
}

fn normal(reg: &Regression, rows: &[usize], terms: &[usize], scale: &[f64]) -> Normal {
    let m = moments(reg, rows, terms);
    let p = terms.len();
    let z = |a: usize, i: usize| (reg.columns[terms[a]][i] - m.means[a]) / scale[terms[a]];
    let mut gram = vec![vec![0.0; p]; p];
    let mut moment = vec![0.0; p];
    let mut yy = 0.0;
    for &i in rows {
        let w = reg.weights[i] / m.total;
        let r = reg.y[i] - m.y_mean;
        yy += w * r * r;
        for a in 0..p {
            let za = z(a, i);
            moment[a] += w * za * r;
            for b in 0..=a {
                gram[a][b] += w * za * z(b, i);
            }
        }
    }
    for a in 0..p {
        for b in 0..a {
            gram[b][a] = gram[a][b];
        }
    }
    Normal {
        gram,
        moment,
        yy,
        moments: m,
    }
}

/// Corrections of a support's normal-equation solution by its own residual.
const REFINEMENTS: usize = 2;

/// The unpenalized fit of `support` on `rows`; an error names why there is none.
pub fn fit_support(
    reg: &Regression,
    rows: &[usize],
    support: &[usize],
    scale: &[f64],
) -> std::result::Result<SupportFit, String> {
    let n = normal(reg, rows, support, scale);
    let p = support.len();
    let (scaled, inverse) = if p == 0 {
        (Vec::new(), Vec::new())
    } else {
        let lower = mantra_model::cholesky(&n.gram)
            .map_err(|_| "the support's columns are collinear over the rows".to_string())?;
        let mut scaled =
            mantra_engine::solve_cholesky(&lower, &n.moment).map_err(|e| e.to_string())?;
        // The Gram matrix squares the columns' condition number. Correcting the solution by the
        // residual taken from the columns themselves (the corrected seminormal equations)
        // returns the digits a factorization of the columns would keep.
        for _ in 0..REFINEMENTS {
            let m = &n.moments;
            let mut gradient = vec![0.0; p];
            for &i in rows {
                let z = |a: usize| (reg.columns[support[a]][i] - m.means[a]) / scale[support[a]];
                let fitted: f64 = (0..p).map(|a| z(a) * scaled[a]).sum();
                let r = reg.weights[i] / m.total * (reg.y[i] - m.y_mean - fitted);
                for (a, g) in gradient.iter_mut().enumerate() {
                    *g += z(a) * r;
                }
            }
            let step =
                mantra_engine::solve_cholesky(&lower, &gradient).map_err(|e| e.to_string())?;
            for (b, d) in scaled.iter_mut().zip(step) {
                *b += d;
            }
        }
        let inverse = inverse_from_cholesky(&lower).map_err(|e| e.to_string())?;
        (scaled, inverse)
    };
    let coefficients: Vec<f64> = (0..p).map(|a| scaled[a] / scale[support[a]]).collect();
    let intercept = n.moments.y_mean
        - coefficients
            .iter()
            .zip(&n.moments.means)
            .map(|(b, m)| b * m)
            .sum::<f64>();
    let mut fit = SupportFit {
        support: support.to_vec(),
        intercept,
        coefficients,
        weighted_rss: 0.0,
        rows: rows.len(),
        standard_errors: None,
    };
    fit.weighted_rss = rows
        .iter()
        .map(|&i| reg.weights[i] * (reg.y[i] - fit.predict(|k| reg.columns[k][i])).powi(2))
        .sum();
    if rows.len() > p + 1 {
        // sigma^2 (X'WX)^-1 with X'WX = total * gram in the scaled, centred columns.
        let sigma2 = fit.weighted_rss / (rows.len() - p - 1) as f64;
        let per = sigma2 / n.moments.total;
        let scaled_means: Vec<f64> = (0..p)
            .map(|a| n.moments.means[a] / scale[support[a]])
            .collect();
        let quadratic: f64 = (0..p)
            .map(|a| scaled_means[a] * (0..p).map(|b| inverse[a][b] * scaled_means[b]).sum::<f64>())
            .sum();
        let intercept_se = (per * (1.0 + quadratic)).sqrt();
        let ses = (0..p)
            .map(|a| (per * inverse[a][a]).sqrt() / scale[support[a]])
            .collect();
        fit.standard_errors = Some((intercept_se, ses));
    }
    Ok(fit)
}

/// One setting of a solver's path: its support, or why it has none.
#[derive(Debug, Clone, PartialEq)]
pub struct PathPoint {
    pub setting: f64,
    pub support: std::result::Result<Vec<usize>, String>,
}

/// Sequentially thresholded least squares at one threshold, from the full library.
fn stlsq_at(
    reg: &Regression,
    rows: &[usize],
    scale: &[f64],
    library: &CompiledLibrary,
    threshold: f64,
    ridge: f64,
    max_iterations: usize,
) -> std::result::Result<Vec<usize>, String> {
    let mut support: Vec<usize> = reg.active.to_vec();
    for _ in 0..max_iterations {
        if support.is_empty() {
            return Ok(support);
        }
        let mut n = normal(reg, rows, &support, scale);
        for (a, row) in n.gram.iter_mut().enumerate() {
            row[a] += ridge;
        }
        let lower = mantra_model::cholesky(&n.gram).map_err(|_| {
            "the library's columns are collinear over the rows and the ridge is zero".to_string()
        })?;
        let scaled = mantra_engine::solve_cholesky(&lower, &n.moment).map_err(|e| e.to_string())?;
        let mut kept: Vec<usize> = support
            .iter()
            .zip(&scaled)
            .filter(|(_, b)| b.abs() >= threshold)
            .map(|(&k, _)| k)
            .collect();
        library.enforce_heredity(&mut kept);
        if kept == support {
            return Ok(support);
        }
        support = kept;
    }
    Err(format!(
        "the thresholding iteration did not reach a fixed support in {max_iterations} iterations"
    ))
}

/// The least-squares loss `(1/2) mean w (y - z b)^2` in the scaled, centred columns.
struct LeastSquares {
    gram: Vec<Vec<f64>>,
    moment: Vec<f64>,
    yy: f64,
}

impl SmoothObjective for LeastSquares {
    fn evaluate(&self, x: &[f64]) -> std::result::Result<SmoothEvaluation, String> {
        let p = x.len();
        let gx: Vec<f64> = (0..p)
            .map(|a| (0..p).map(|b| self.gram[a][b] * x[b]).sum())
            .collect();
        let value = 0.5 * self.yy - (0..p).map(|a| self.moment[a] * x[a]).sum::<f64>()
            + 0.5 * (0..p).map(|a| x[a] * gx[a]).sum::<f64>();
        Ok(SmoothEvaluation {
            value,
            gradient: (0..p).map(|a| gx[a] - self.moment[a]).collect(),
            hessian: self.gram.clone(),
        })
    }
}

/// The LASSO penalties of a path: log-spaced from the smallest penalty that empties the support
/// on `rows` down to `min_ratio` of it.
pub fn lasso_penalties(
    reg: &Regression,
    rows: &[usize],
    scale: &[f64],
    lambdas: usize,
    min_ratio: f64,
) -> Vec<f64> {
    let n = normal(reg, rows, reg.active, scale);
    let top = n.moment.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    (0..lambdas)
        .map(|k| top * math::exp(math::ln(min_ratio) * k as f64 / (lambdas - 1) as f64))
        .collect()
}

fn lasso_path(
    reg: &Regression,
    rows: &[usize],
    scale: &[f64],
    library: &CompiledLibrary,
    penalties: &[f64],
    max_iterations: usize,
) -> Vec<PathPoint> {
    let p = reg.active.len();
    let n = normal(reg, rows, reg.active, scale);
    let objective = LeastSquares {
        gram: n.gram,
        moment: n.moment,
        yy: n.yy,
    };
    let penalty = GroupPenalty {
        blocks: (0..p).map(|k| vec![k]).collect(),
        weights: vec![1.0; p],
    };
    let units = vec![1.0; p];
    let mut start = vec![0.0; p];
    penalties
        .iter()
        .map(|&lambda| {
            let support =
                match proximal_newton(&objective, &units, &penalty, lambda, &start, max_iterations)
                {
                    Ok(fit) => {
                        let mut support: Vec<usize> = (0..p)
                            .filter(|&a| fit.x[a] != 0.0)
                            .map(|a| reg.active[a])
                            .collect();
                        library.enforce_heredity(&mut support);
                        start = fit.x;
                        Ok(support)
                    }
                    Err(failure) => Err(failure.to_string()),
                };
            PathPoint {
                setting: lambda,
                support,
            }
        })
        .collect()
}

/// A solver's settings: the request's thresholds, or the penalties computed once on the full
/// rows so that a fold or a resample reads the same grid.
pub fn settings(solver: &SolverSpec, reg: &Regression, rows: &[usize], scale: &[f64]) -> Vec<f64> {
    match solver {
        SolverSpec::Stlsq { thresholds, .. } => thresholds.clone(),
        SolverSpec::Lasso {
            lambdas, min_ratio, ..
        } => lasso_penalties(reg, rows, scale, *lambdas, *min_ratio),
    }
}

/// The solver's path on `rows` at `settings`: one support per setting.
pub fn path(
    solver: &SolverSpec,
    reg: &Regression,
    rows: &[usize],
    scale: &[f64],
    library: &CompiledLibrary,
    settings: &[f64],
) -> Vec<PathPoint> {
    match solver {
        SolverSpec::Stlsq {
            ridge,
            max_iterations,
            ..
        } => settings
            .iter()
            .map(|&threshold| PathPoint {
                setting: threshold,
                support: stlsq_at(
                    reg,
                    rows,
                    scale,
                    library,
                    threshold,
                    *ridge,
                    *max_iterations,
                ),
            })
            .collect(),
        SolverSpec::Lasso { max_iterations, .. } => {
            lasso_path(reg, rows, scale, library, settings, *max_iterations)
        }
    }
}
