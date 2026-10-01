//! Variance-based and derivative-based global sensitivity estimators (issue #65, stage 3).
//!
//! These are pure functions of already-evaluated points, so the same code is exercised against
//! closed-form Ishigami / Sobol-G indices in tests and against the real `LaplaceContinuous`
//! surface in `run.rs`.

use crate::report::{AxisIndex, FailureIndicatorIndices};

/// Per-replicate Saltelli pick-freeze estimates over the rows where every point exists.
pub struct ReplicateIndices {
    pub rows_complete: usize,
    pub variance: f64,
    pub first_order: Vec<f64>,
    pub total: Vec<f64>,
}

/// `a[j]`, `b[j]` and `ab[i][j]` are the outputs at the `A`, `B` and `AB_i` points of row `j`;
/// `None` is a point with no output. A row is used only if all `d + 2` of its points exist, so the
/// result is an estimate *conditional on evaluation success* (the caller labels it so).
///
/// First order: Saltelli (2010) `mean(f(B)(f(AB_i) - f(A))) / V`. Total: Jansen
/// `mean((f(A) - f(AB_i))^2) / (2V)`. `V` is the sample variance of the pooled `A` and `B`
/// outputs. Returns `None` when fewer than two rows are complete or the output is constant.
pub fn pick_freeze(
    a: &[Option<f64>],
    b: &[Option<f64>],
    ab: &[Vec<Option<f64>>],
) -> Option<ReplicateIndices> {
    let d = ab.len();
    let rows: Vec<usize> = (0..a.len())
        .filter(|&j| a[j].is_some() && b[j].is_some() && ab.iter().all(|c| c[j].is_some()))
        .collect();
    let n = rows.len();
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let mean = rows
        .iter()
        .map(|&j| a[j].unwrap() + b[j].unwrap())
        .sum::<f64>()
        / (2.0 * nf);
    let variance = rows
        .iter()
        .map(|&j| (a[j].unwrap() - mean).powi(2) + (b[j].unwrap() - mean).powi(2))
        .sum::<f64>()
        / (2.0 * nf - 1.0);
    if !(variance.is_finite() && variance > 0.0) {
        return None;
    }
    let mut first_order = Vec::with_capacity(d);
    let mut total = Vec::with_capacity(d);
    for c in ab {
        let vi = rows
            .iter()
            .map(|&j| b[j].unwrap() * (c[j].unwrap() - a[j].unwrap()))
            .sum::<f64>()
            / nf;
        let vt = rows
            .iter()
            .map(|&j| (a[j].unwrap() - c[j].unwrap()).powi(2))
            .sum::<f64>()
            / (2.0 * nf);
        first_order.push(vi / variance);
        total.push(vt / variance);
    }
    Some(ReplicateIndices {
        rows_complete: n,
        variance,
        first_order,
        total,
    })
}

fn mean_sd(values: &[f64]) -> (Option<f64>, Option<f64>) {
    if values.is_empty() {
        return (None, None);
    }
    let m = values.iter().sum::<f64>() / values.len() as f64;
    let sd = (values.len() > 1).then(|| {
        (values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64).sqrt()
    });
    (Some(m), sd)
}

/// Combines replicate estimates: the reported index is the replicate mean (raw, unclipped) with a
/// clipped copy and a flag, and the replicate SD as the sampling-uncertainty measure.
pub fn aggregate(
    coordinates: &[String],
    replicates: &[Option<ReplicateIndices>],
) -> Vec<AxisIndex> {
    let used: Vec<&ReplicateIndices> = replicates.iter().flatten().collect();
    coordinates
        .iter()
        .enumerate()
        .map(|(i, coordinate)| {
            let first: Vec<f64> = used.iter().map(|r| r.first_order[i]).collect();
            let total: Vec<f64> = used.iter().map(|r| r.total[i]).collect();
            let (first_mean, first_sd) = mean_sd(&first);
            let (total_mean, total_sd) = mean_sd(&total);
            let clip = |v: Option<f64>| v.map(|v| v.clamp(0.0, 1.0));
            let (fc, tc) = (clip(first_mean), clip(total_mean));
            AxisIndex {
                coordinate: coordinate.clone(),
                first_order: first_mean,
                total: total_mean,
                first_order_clipped: fc,
                total_clipped: tc,
                clipped: fc != first_mean || tc != total_mean,
                first_order_replicate_sd: first_sd,
                total_replicate_sd: total_sd,
            }
        })
        .collect()
}

pub fn mean_variance(replicates: &[Option<ReplicateIndices>]) -> Option<f64> {
    let v: Vec<f64> = replicates.iter().flatten().map(|r| r.variance).collect();
    mean_sd(&v).0
}

/// Indices of the indicator `1[point has no output]` over every row (no selection).
pub fn failure_indicator(
    coordinates: &[String],
    a: &[Option<f64>],
    b: &[Option<f64>],
    ab: &[Vec<Option<f64>>],
    per_replicate_rows: usize,
) -> FailureIndicatorIndices {
    let ind = |v: &Option<f64>| Some(if v.is_some() { 0.0 } else { 1.0 });
    let map = |v: &[Option<f64>]| -> Vec<Option<f64>> { v.iter().map(ind).collect() };
    let (ga, gb): (Vec<_>, Vec<_>) = (map(a), map(b));
    let gab: Vec<Vec<Option<f64>>> = ab.iter().map(|c| map(c)).collect();
    let total_points = a.len() * (ab.len() + 2);
    let failures = a.iter().chain(b.iter()).filter(|v| v.is_none()).count()
        + ab.iter().flatten().filter(|v| v.is_none()).count();
    let n = per_replicate_rows.max(1);
    let reps: Vec<Option<ReplicateIndices>> = (0..a.len() / n)
        .map(|r| {
            let s = r * n..(r + 1) * n;
            let sub: Vec<Vec<Option<f64>>> = gab.iter().map(|c| c[s.clone()].to_vec()).collect();
            pick_freeze(&ga[s.clone()], &gb[s], &sub)
        })
        .collect();
    FailureIndicatorIndices {
        failure_probability: failures as f64 / total_points.max(1) as f64,
        rows_used: a.len(),
        indices: (failures > 0).then(|| aggregate(coordinates, &reps)),
    }
}
