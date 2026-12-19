//! Binless checks (issue #87; `docs/vpc.md`, "Binless checks"): each percentile a smooth
//! function of x, by kernel-weighted quantiles or by additive quantile regression, formed for the
//! observed records and for each replicate, then summarized across replicates at grid points.

use crate::records::{CheckRecord, RecordKey, SimulatedValue};
use crate::vpc::{
    apply_variability, quantile_of, sorted, variability_ratios, Bandwidth, BinlessMethod,
    CensoredFraction, Correction, ExcludedRecord, Lambda, LambdaScore, ObservedQuantile,
    QuantileLambda, SimulatedQuantile, Smoothing, VpcBin, VpcInputs, VpcPoint, VpcRequest,
};
use mantra_engine::PredictionRecordState;
use mantra_types::math;
use mantra_types::quantile::QuantileType;
use std::collections::BTreeMap;

/// A binless stratum: its grid points, its compared records, its smoothing and denominators.
pub(crate) struct StratumOut {
    pub bins: Vec<VpcBin>,
    pub points: Vec<VpcPoint>,
    pub smoothing: Smoothing,
    pub simulated_absent: usize,
    pub simulated_unfollowed: usize,
    pub simulated_undefined: usize,
    pub without_variability: usize,
}

// --- Kernel quantiles ---------------------------------------------------------------------------

/// How near a percentile must be to a value's position to be that value's.
pub const POSITION_TOLERANCE: f64 = 1e-12;

/// The weighted quantile of `pairs` (value, weight), sorted by value with zero weights left out:
/// the weighted analogue of Hyndman-Fan type 5, each value at the midpoint of its weight's share
/// of the cumulative weight, linear between, the extreme values beyond. A value it interpolates
/// into that is not finite (a censored record) leaves it undefined.
pub fn weighted_quantile(pairs: &[(f64, f64)], p: f64) -> Option<f64> {
    let total: f64 = pairs.iter().map(|(_, w)| w).sum();
    if pairs.is_empty() || total <= 0.0 {
        return None;
    }
    let mut cumulative = 0.0;
    let positions: Vec<f64> = pairs
        .iter()
        .map(|(_, w)| {
            cumulative += w;
            (cumulative - 0.5 * w) / total
        })
        .collect();
    let finite = |v: f64| v.is_finite().then_some(v);
    if p <= positions[0] {
        return finite(pairs[0].0);
    }
    let last = pairs.len() - 1;
    if p >= positions[last] {
        return finite(pairs[last].0);
    }
    // On a value's position (within rounding of the cumulative weights: equal weights put a
    // percentile exactly there) the quantile is that value.
    if let Some(k) = positions
        .iter()
        .position(|q| (q - p).abs() <= POSITION_TOLERANCE)
    {
        return finite(pairs[k].0);
    }
    let k = positions.partition_point(|q| *q <= p) - 1;
    let (a, b) = (positions[k], positions[k + 1]);
    let t = (p - a) / (b - a);
    let (lo, hi) = (pairs[k].0, pairs[k + 1].0);
    if !(lo.is_finite() && hi.is_finite()) {
        return None;
    }
    finite(lo + t * (hi - lo))
}

pub(crate) fn gaussian(x: f64, at: f64, h: f64) -> f64 {
    let z = (x - at) / h;
    math::exp(-0.5 * z * z)
}

/// Silverman's rule of thumb on `xs`: `0.9 min(sd, IQR / 1.34) n^(-1/5)`, the IQR by type 7; the
/// SD alone where the IQR is zero.
pub fn silverman(xs: &[f64]) -> Result<f64, String> {
    let n = xs.len() as f64;
    if xs.len() < 2 {
        return Err("Silverman's bandwidth needs at least two x values".into());
    }
    let mean = xs.iter().sum::<f64>() / n;
    let sd = (xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)).sqrt();
    let s = sorted(xs.to_vec());
    let iqr = quantile_of(&s, 0.75, QuantileType::Type7).unwrap_or(0.0)
        - quantile_of(&s, 0.25, QuantileType::Type7).unwrap_or(0.0);
    let spread = if iqr > 0.0 { sd.min(iqr / 1.34) } else { sd };
    if spread.is_nan() || spread <= 0.0 {
        return Err("Silverman's bandwidth is zero: every x is the same; declare one".into());
    }
    Ok(0.9 * spread * math::powf(n, -0.2))
}

/// `(value, weight)` pairs sorted by value (ties in record order), zero weights left out.
fn weighted(values: &[Option<f64>], weights: &[f64]) -> Vec<(f64, f64)> {
    let mut pairs: Vec<(usize, f64, f64)> = values
        .iter()
        .zip(weights)
        .enumerate()
        .filter_map(|(i, (v, w))| v.filter(|_| *w > 0.0).map(|v| (i, v, *w)))
        .collect();
    pairs.sort_by(|a, b| a.1.partial_cmp(&b.1).expect("no NaN").then(a.0.cmp(&b.0)));
    pairs.into_iter().map(|(_, v, w)| (v, w)).collect()
}

/// Kish's effective number of records of `weights` over the records present.
fn effective(values: &[Option<f64>], weights: &[f64]) -> f64 {
    let (s, s2) = values
        .iter()
        .zip(weights)
        .filter(|(v, _)| v.is_some())
        .fold((0.0, 0.0), |(s, s2), (_, w)| (s + w, s2 + w * w));
    if s2 > 0.0 {
        s * s / s2
    } else {
        0.0
    }
}

// --- Additive quantile regression ---------------------------------------------------------------

/// A piecewise-linear quantile fit: its knots (the distinct x) and values there.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantileFit {
    pub knots: Vec<f64>,
    pub values: Vec<f64>,
    /// The check loss of the records at the fit.
    pub loss: f64,
    /// The minimized objective: the check loss plus half `lambda` times the slope's total
    /// variation.
    pub objective: f64,
    /// The records the fit interpolates (residual within `1e-6 max(1, max |y|)`).
    pub interpolated: usize,
}

impl QuantileFit {
    /// The fit at `x`, linear between knots; `None` outside them (and at a NaN `x`).
    pub fn at(&self, x: f64) -> Option<f64> {
        let (first, last) = (self.knots[0], *self.knots.last()?);
        if !(first..=last).contains(&x) {
            return None;
        }
        // `first <= x`, so at least the first knot is at or before `x`.
        let k = self.knots.partition_point(|k| *k <= x);
        if k == self.knots.len() || self.knots[k - 1] == x {
            return Some(self.values[k - 1]);
        }
        let (a, b) = (self.knots[k - 1], self.knots[k]);
        let t = (x - a) / (b - a);
        Some(self.values[k - 1] + t * (self.values[k] - self.values[k - 1]))
    }

    /// quantreg's `AIC.rqss`: `-2 n (ln(tau (1 - tau)) - 1 - ln(loss / n)) + 2 edf`; undefined
    /// where no check loss is left.
    pub fn aic(&self, tau: f64, n: usize) -> Option<f64> {
        if self.loss <= 0.0 {
            return None;
        }
        let n = n as f64;
        let log_likelihood = n * (math::ln(tau * (1.0 - tau)) - 1.0 - math::ln(self.loss / n));
        Some(-2.0 * log_likelihood + 2.0 * self.interpolated as f64)
    }
}

/// The `tau` quantile regression of `ys` on `xs` with knots at the distinct x: the piecewise-
/// linear `g` minimizing `sum rho_tau(y_i - g(x_i)) + lambda sum_j rho_(1/2)(s_(j+1) - s_j)`, half
/// `lambda` times the total variation of its slope `s`, solved as a linear program. The penalty
/// is quantreg's (`rqss(y ~ qss(x, lambda))`, whose penalty rows take the median's check loss), so
/// a `lambda` means what it means to `rqss` and tidyvpc; `validation/vpc` holds the two to it.
pub fn quantile_spline(
    xs: &[f64],
    ys: &[f64],
    tau: f64,
    lambda: f64,
) -> Result<QuantileFit, String> {
    use microlp::{ComparisonOp, OptimizationDirection, Problem};
    if xs.is_empty() {
        return Err("a quantile regression needs records".into());
    }
    let mut knots = sorted(xs.to_vec());
    knots.dedup();
    let mut problem = Problem::new(OptimizationDirection::Minimize);
    let g: Vec<_> = knots
        .iter()
        .map(|_| problem.add_var(0.0, (f64::NEG_INFINITY, f64::INFINITY)))
        .collect();
    let mut residuals = Vec::with_capacity(xs.len());
    for (x, y) in xs.iter().zip(ys) {
        let k = knots.partition_point(|v| v < x);
        let up = problem.add_var(tau, (0.0, f64::INFINITY));
        let down = problem.add_var(1.0 - tau, (0.0, f64::INFINITY));
        problem.add_constraint([(g[k], 1.0), (up, 1.0), (down, -1.0)], ComparisonOp::Eq, *y);
        residuals.push(k);
    }
    if lambda > 0.0 {
        for j in 0..knots.len().saturating_sub(2) {
            let (d0, d1) = (knots[j + 1] - knots[j], knots[j + 2] - knots[j + 1]);
            let up = problem.add_var(0.5 * lambda, (0.0, f64::INFINITY));
            let down = problem.add_var(0.5 * lambda, (0.0, f64::INFINITY));
            problem.add_constraint(
                [
                    (g[j], 1.0 / d0),
                    (g[j + 1], -1.0 / d0 - 1.0 / d1),
                    (g[j + 2], 1.0 / d1),
                    (up, -1.0),
                    (down, 1.0),
                ],
                ComparisonOp::Eq,
                0.0,
            );
        }
    }
    let solution = problem
        .solve()
        .map_err(|e| format!("the quantile regression's linear program failed: {e}"))?
        .into_solution()
        .map_err(|_| "the quantile regression's linear program was interrupted".to_string())?;
    let values: Vec<f64> = g.iter().map(|v| solution.var_value(*v)).collect();
    let scale = ys.iter().fold(1.0_f64, |m, y| m.max(y.abs()));
    let mut loss = 0.0;
    let mut interpolated = 0;
    for (k, y) in residuals.iter().zip(ys) {
        let r = y - values[*k];
        loss += if r >= 0.0 { tau * r } else { (tau - 1.0) * r };
        if r.abs() <= 1e-6 * scale {
            interpolated += 1;
        }
    }
    let variation: f64 = (0..knots.len().saturating_sub(2))
        .map(|j| {
            let s0 = (values[j + 1] - values[j]) / (knots[j + 1] - knots[j]);
            let s1 = (values[j + 2] - values[j + 1]) / (knots[j + 2] - knots[j + 1]);
            (s1 - s0).abs()
        })
        .sum();
    Ok(QuantileFit {
        objective: loss + 0.5 * lambda * variation,
        knots,
        values,
        loss,
        interpolated,
    })
}

/// The smoothing parameter of a percentile: declared, or the AIC's choice on `(xs, ys)`.
fn choose_lambda(
    lambda: &Lambda,
    xs: &[f64],
    ys: &[f64],
    tau: f64,
) -> Result<(f64, Vec<LambdaScore>), String> {
    match lambda {
        Lambda::Value { lambda } => Ok((*lambda, Vec::new())),
        Lambda::Aic { candidates } => {
            let mut scores = Vec::new();
            let mut best: Option<(f64, f64)> = None;
            for &candidate in candidates {
                let aic = quantile_spline(xs, ys, tau, candidate)?.aic(tau, ys.len());
                scores.push(LambdaScore {
                    lambda: candidate,
                    aic,
                });
                if let Some(a) = aic {
                    if best.is_none_or(|(_, b)| a < b) {
                        best = Some((candidate, a));
                    }
                }
            }
            let (chosen, _) = best.ok_or_else(|| {
                format!(
                    "no candidate smoothing parameter of the {tau} quantile has an AIC (each fit \
                     interpolates every record)"
                )
            })?;
            Ok((chosen, scores))
        }
    }
}

// --- The stratum --------------------------------------------------------------------------------

/// A simulated value on the check's scale: a value, minus infinity below a limit, plus infinity
/// above, or `None` where absent.
fn simulated_on_scale(
    value: SimulatedValue,
    lloq: Option<f64>,
    correct: impl Fn(f64) -> f64,
) -> Option<f64> {
    match value {
        SimulatedValue::Value(y) if lloq.is_some_and(|l| y < l) => Some(f64::NEG_INFINITY),
        SimulatedValue::Value(y) => Some(correct(y)),
        SimulatedValue::Censored => Some(f64::NEG_INFINITY),
        SimulatedValue::CensoredAbove | SimulatedValue::CensoredAt(_) => Some(f64::INFINITY),
        SimulatedValue::Absent | SimulatedValue::Unfollowed | SimulatedValue::Undefined => None,
    }
}

pub(crate) fn stratum(
    request: &VpcRequest,
    method: &BinlessMethod,
    grid_points: usize,
    records: &[&CheckRecord],
    inputs: &VpcInputs,
    excluded: &mut Vec<ExcludedRecord>,
) -> Result<StratumOut, String> {
    let kind = request.quantile_type;
    let x_of = |r: &CheckRecord| inputs.x[&r.key()];
    let all_x: Vec<f64> = records.iter().map(|r| x_of(r)).collect();
    let bandwidth = match method {
        BinlessMethod::KernelQuantile {
            bandwidth: Bandwidth::Value { h },
        } => Some(*h),
        BinlessMethod::KernelQuantile {
            bandwidth: Bandwidth::Silverman,
        } => Some(silverman(&all_x)?),
        BinlessMethod::AdditiveQuantileRegression { .. } => None,
    };
    let censoring = records
        .iter()
        .any(|r| r.state == PredictionRecordState::Censored);
    if let BinlessMethod::AdditiveQuantileRegression { .. } = method {
        if records
            .iter()
            .any(|r| r.state == PredictionRecordState::Censored && r.lloq.is_none())
        {
            return Err(
                "binless additive quantile regression takes records censored below a limit only; \
                 a record censored above one is refused (use kernel_quantile)"
                    .into(),
            );
        }
        if censoring && !matches!(request.correction, Correction::None) {
            return Err(format!(
                "binless additive quantile regression with censored records is defined for an \
                 uncorrected check, not a {} (use kernel_quantile)",
                request.correction.name()
            ));
        }
    }
    // The population predictions' median at each record's x (prediction correction).
    let mut prediction_lambda = None;
    let pred_median: BTreeMap<RecordKey, f64> = match (&request.correction, method) {
        (Correction::Prediction { .. }, BinlessMethod::KernelQuantile { .. }) => {
            let h = bandwidth.expect("kernel");
            records
                .iter()
                .map(|r| {
                    let weights: Vec<f64> =
                        all_x.iter().map(|x| gaussian(*x, x_of(r), h)).collect();
                    let preds: Vec<Option<f64>> = records
                        .iter()
                        .map(|q| q.pred.filter(|p| p.is_finite()))
                        .collect();
                    let m = weighted_quantile(&weighted(&preds, &weights), 0.5).unwrap_or(f64::NAN);
                    (r.key(), m)
                })
                .collect()
        }
        (Correction::Prediction { .. }, BinlessMethod::AdditiveQuantileRegression { lambda }) => {
            let preds: Vec<f64> = records
                .iter()
                .map(|r| r.pred.expect("a prediction-corrected check carries PRED"))
                .collect();
            let (l, _) = choose_lambda(lambda, &all_x, &preds, 0.5)?;
            prediction_lambda = Some(l);
            let fit = quantile_spline(&all_x, &preds, 0.5, l)?;
            records
                .iter()
                .map(|r| (r.key(), fit.at(x_of(r)).unwrap_or(f64::NAN)))
                .collect()
        }
        _ => BTreeMap::new(),
    };
    let correct = |y: f64, r: &CheckRecord| -> Option<f64> {
        match &request.correction {
            Correction::None => Some(y),
            Correction::Prediction { lower_bound: lb } => {
                let d = r.pred? - lb;
                let m = pred_median.get(&r.key()).copied().unwrap_or(f64::NAN);
                (d.is_finite() && d > 0.0 && m.is_finite()).then(|| lb + (y - lb) * (m - lb) / d)
            }
            Correction::Reference { .. } => {
                let r_ref = inputs.reference_pred?.get(&r.key()).copied()?;
                let pred = r.pred?;
                (pred.is_finite() && pred > 0.0 && r_ref.is_finite()).then(|| y * r_ref / pred)
            }
        }
    };
    let mut kept: Vec<&CheckRecord> = Vec::new();
    for r in records {
        if correct(1.0, r).is_none() {
            excluded.push(ExcludedRecord {
                subject: r.subject.clone(),
                source_row: r.source_row,
                reason: format!(
                    "no valid {} correction (PRED {})",
                    request.correction.name(),
                    crate::vpc::pred_text(r.pred)
                ),
            });
            continue;
        }
        kept.push(r);
    }
    let variability = matches!(
        request.correction,
        Correction::Reference {
            variability: true,
            ..
        }
    );
    let ratios = if variability {
        variability_ratios(request, &kept, inputs, |x, r, pred_ref| {
            let pred = r.pred?;
            (pred > 0.0).then(|| x * pred_ref / pred)
        })
    } else {
        BTreeMap::new()
    };
    let without_variability = if variability {
        kept.len() - ratios.len()
    } else {
        0
    };
    let on_scale = |y: f64, r: &CheckRecord| {
        apply_variability(&ratios, r, correct(y, r).expect("checked above"))
    };
    let xs: Vec<f64> = kept.iter().map(|r| x_of(r)).collect();
    // The observed records on the check's scale (censored below at minus infinity).
    let mut points = Vec::new();
    let observed: Vec<Option<f64>> = kept
        .iter()
        .map(|r| {
            let value = match (r.state, r.value) {
                (PredictionRecordState::Observed, Some(y)) => on_scale(y, r),
                _ if r.lloq.is_none() && r.uloq.is_some() => f64::INFINITY,
                _ => f64::NEG_INFINITY,
            };
            points.push(VpcPoint {
                subject: r.subject.clone(),
                source_row: r.source_row,
                x: x_of(r),
                value: value.is_finite().then_some(value),
                censored: !value.is_finite(),
            });
            Some(value)
        })
        .collect();
    let censored_count = observed
        .iter()
        .filter(|v| v.is_some_and(|v| !v.is_finite()))
        .count();
    // Each replicate's values, record by record.
    let replicates: Vec<Vec<Option<f64>>> = (0..inputs.replicates)
        .map(|k| {
            kept.iter()
                .map(|r| {
                    simulated_on_scale(inputs.simulated[&r.key()][k], request.simulated_lloq, |y| {
                        on_scale(y, r)
                    })
                })
                .collect()
        })
        .collect();
    let simulated_unfollowed: usize = kept
        .iter()
        .map(|r| {
            inputs.simulated[&r.key()]
                .iter()
                .filter(|v| **v == SimulatedValue::Unfollowed)
                .count()
        })
        .sum();
    let simulated_undefined: usize = kept
        .iter()
        .map(|r| {
            inputs.simulated[&r.key()]
                .iter()
                .filter(|v| **v == SimulatedValue::Undefined)
                .count()
        })
        .sum();
    let absent: Vec<usize> = (0..inputs.replicates)
        .map(|k| {
            kept.iter()
                .filter(|r| inputs.simulated[&r.key()][k] == SimulatedValue::Absent)
                .count()
        })
        .collect();
    let simulated_absent: usize = absent.iter().sum();
    let replicates_with_absent = absent.iter().filter(|a| **a > 0).count();
    let (lo, hi) = xs
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
            (a.min(*x), b.max(*x))
        });
    let grid: Vec<f64> = if xs.is_empty() {
        Vec::new()
    } else if lo == hi {
        vec![lo]
    } else {
        (0..grid_points)
            .map(|i| lo + (hi - lo) * i as f64 / (grid_points - 1) as f64)
            .collect()
    };
    let p_count = request.quantiles.len();
    let lower_p = (1.0 - request.interval) / 2.0;
    // observed[p][grid], simulated[replicate][p][grid], per grid point: effective records and the
    // censored fractions (kernel only).
    let mut observed_curves: Vec<Vec<Option<f64>>> = vec![vec![None; grid.len()]; p_count];
    let mut observed_reasons: Vec<Vec<Option<String>>> = vec![vec![None; grid.len()]; p_count];
    let mut simulated_curves: Vec<Vec<Vec<Option<f64>>>> =
        vec![vec![vec![None; grid.len()]; p_count]; inputs.replicates];
    let mut effective_records = vec![None; grid.len()];
    let mut fractions: Vec<Option<(f64, Vec<f64>)>> = vec![None; grid.len()];
    let mut atoms_at: Vec<Vec<crate::vpc::AtomFraction>> = vec![Vec::new(); grid.len()];
    let mut lambdas = Vec::new();
    match method {
        BinlessMethod::KernelQuantile { .. } => {
            let h = bandwidth.expect("kernel");
            for (g, at) in grid.iter().enumerate() {
                let weights: Vec<f64> = xs.iter().map(|x| gaussian(*x, *at, h)).collect();
                let n_eff = effective(&observed, &weights);
                effective_records[g] = Some(n_eff);
                let pairs = weighted(&observed, &weights);
                for (i, p) in request.quantiles.iter().enumerate() {
                    if n_eff < request.minimum_records as f64 {
                        observed_reasons[i][g] = Some(format!(
                            "fewer than {} effective records",
                            request.minimum_records
                        ));
                    } else {
                        observed_curves[i][g] = weighted_quantile(&pairs, *p);
                        if observed_curves[i][g].is_none() {
                            observed_reasons[i][g] = Some("falls among censored records".into());
                        }
                    }
                }
                let below = |values: &[Option<f64>]| -> Option<f64> {
                    let (mut w_below, mut w_all) = (0.0, 0.0);
                    for (v, w) in values.iter().zip(&weights) {
                        if let Some(v) = v {
                            w_all += w;
                            if *v == f64::NEG_INFINITY {
                                w_below += w;
                            }
                        }
                    }
                    (w_all > 0.0).then(|| w_below / w_all)
                };
                let mut simulated_fractions = Vec::new();
                for (k, values) in replicates.iter().enumerate() {
                    if let Some(f) = below(values) {
                        simulated_fractions.push(f);
                    }
                    if effective(values, &weights) < request.minimum_records as f64 {
                        continue;
                    }
                    let pairs = weighted(values, &weights);
                    for (i, p) in request.quantiles.iter().enumerate() {
                        simulated_curves[k][i][g] = weighted_quantile(&pairs, *p);
                    }
                }
                fractions[g] = below(&observed).map(|f| (f, simulated_fractions));
                atoms_at[g] = crate::vpc::atom_fractions(
                    inputs.atoms,
                    &kept,
                    inputs.simulated,
                    inputs.replicates,
                    Some(&weights),
                    kind,
                    request.interval,
                );
            }
        }
        BinlessMethod::AdditiveQuantileRegression { lambda } => {
            // Censored records enter at their limit; a percentile at or below the limit is not
            // identified by them, and is undefined. A value censored below a limit no one declares,
            // or above a limit (a simulation of other events than the records'), is refused.
            let limit = request.simulated_lloq;
            let entered = |values: &[Option<f64>],
                           own: &dyn Fn(usize) -> Option<f64>,
                           replicate: Option<usize>|
             -> Result<(Vec<f64>, Vec<f64>), String> {
                let mut x = Vec::new();
                let mut y = Vec::new();
                for (i, v) in values.iter().enumerate() {
                    let at = || match replicate {
                        None => format!(
                            "the observed value of subject {} source row {}",
                            kept[i].subject, kept[i].source_row
                        ),
                        Some(k) => format!(
                            "the simulated value of subject {} source row {} in replicate {k}",
                            kept[i].subject, kept[i].source_row
                        ),
                    };
                    match v {
                        Some(v) if v.is_finite() => {
                            x.push(xs[i]);
                            y.push(*v);
                        }
                        Some(v) if *v == f64::NEG_INFINITY => {
                            let l = own(i).ok_or_else(|| {
                                format!(
                                    "{} is censored below a limit that neither the record nor the \
                                     request (simulated_lloq) declares",
                                    at()
                                )
                            })?;
                            x.push(xs[i]);
                            y.push(l);
                        }
                        Some(_) => {
                            return Err(format!(
                                "{} is censored above a limit; binless additive \
                                 quantile regression takes records censored below a limit only \
                                 (use kernel_quantile)",
                                at()
                            ))
                        }
                        None => {}
                    }
                }
                Ok((x, y))
            };
            let observed_limit = |i: usize| kept[i].lloq.or(limit);
            let simulated_limit = |i: usize| limit.or(kept[i].lloq);
            let (ox, oy) = entered(&observed, &observed_limit, None)?;
            let undefined_at = |v: f64| censoring && limit.is_some_and(|l| v <= l);
            for (i, p) in request.quantiles.iter().enumerate() {
                let (l, criterion) = choose_lambda(lambda, &ox, &oy, *p)?;
                let mut record = QuantileLambda {
                    probability: *p,
                    lambda: l,
                    criterion,
                    observed_objective: None,
                    replicate_objectives: Vec::new(),
                };
                if oy.len() < request.minimum_records {
                    for reason in observed_reasons[i].iter_mut() {
                        *reason = Some(format!("fewer than {} records", request.minimum_records));
                    }
                } else {
                    let fit = quantile_spline(&ox, &oy, *p, l)?;
                    record.observed_objective = Some(fit.objective);
                    for (g, at) in grid.iter().enumerate() {
                        match fit.at(*at) {
                            Some(v) if undefined_at(v) => {
                                observed_reasons[i][g] =
                                    Some("at or below the limit of the censored records".into())
                            }
                            v => observed_curves[i][g] = v,
                        }
                    }
                }
                for (k, values) in replicates.iter().enumerate() {
                    let (sx, sy) = entered(values, &simulated_limit, Some(k))?;
                    if sy.len() < request.minimum_records {
                        record.replicate_objectives.push(None);
                        continue;
                    }
                    let fit = quantile_spline(&sx, &sy, *p, l)?;
                    record.replicate_objectives.push(Some(fit.objective));
                    for (g, at) in grid.iter().enumerate() {
                        simulated_curves[k][i][g] = fit.at(*at).filter(|v| !undefined_at(*v));
                    }
                }
                lambdas.push(record);
            }
        }
    }
    let mut bins = Vec::new();
    for (g, at) in grid.iter().enumerate() {
        let observed = request
            .quantiles
            .iter()
            .enumerate()
            .map(|(i, p)| ObservedQuantile {
                probability: *p,
                value: observed_curves[i][g],
                undefined: observed_curves[i][g].is_none().then(|| {
                    observed_reasons[i][g]
                        .clone()
                        .unwrap_or_else(|| "outside the records' x".into())
                }),
            })
            .collect();
        let simulated = request
            .quantiles
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let s = sorted(
                    simulated_curves
                        .iter()
                        .filter_map(|curves| curves[i][g])
                        .collect(),
                );
                SimulatedQuantile {
                    probability: *p,
                    median: quantile_of(&s, 0.5, kind),
                    lower: quantile_of(&s, lower_p, kind),
                    upper: quantile_of(&s, 1.0 - lower_p, kind),
                    defined_replicates: s.len(),
                }
            })
            .collect();
        let censored_fraction = fractions[g].as_ref().and_then(|(observed, simulated)| {
            (censored_count > 0 || simulated.iter().any(|f| *f > 0.0)).then(|| {
                let f = sorted(simulated.clone());
                CensoredFraction {
                    observed: *observed,
                    simulated_median: quantile_of(&f, 0.5, kind).unwrap_or(f64::NAN),
                    simulated_lower: quantile_of(&f, lower_p, kind).unwrap_or(f64::NAN),
                    simulated_upper: quantile_of(&f, 1.0 - lower_p, kind).unwrap_or(f64::NAN),
                }
            })
        });
        bins.push(VpcBin {
            lower: *at,
            upper: *at,
            x: *at,
            records: kept.len(),
            effective_records: effective_records[g],
            observed_censored: censored_count,
            observed,
            simulated,
            censored_fraction,
            atom_fractions: std::mem::take(&mut atoms_at[g]),
            simulated_expected: kept.len() * inputs.replicates,
            simulated_absent,
            replicates_with_absent_values: replicates_with_absent,
            simulated_unfollowed: 0,
            simulated_undefined: 0,
        });
    }
    Ok(StratumOut {
        bins,
        points,
        smoothing: Smoothing {
            method: match method {
                BinlessMethod::KernelQuantile { .. } => "kernel_quantile",
                BinlessMethod::AdditiveQuantileRegression { .. } => "additive_quantile_regression",
            }
            .into(),
            bandwidth,
            lambdas,
            prediction_lambda,
        },
        simulated_absent,
        simulated_unfollowed,
        simulated_undefined,
        without_variability,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_weights_give_the_type_5_quantile() {
        // Type 5 of 1..=4: positions 1/8, 3/8, 5/8, 7/8.
        let pairs: Vec<(f64, f64)> = (1..=4).map(|v| (v as f64, 1.0)).collect();
        assert_eq!(weighted_quantile(&pairs, 0.5), Some(2.5));
        assert_eq!(weighted_quantile(&pairs, 0.375), Some(2.0));
        assert_eq!(weighted_quantile(&pairs, 0.05), Some(1.0));
        assert_eq!(weighted_quantile(&pairs, 0.95), Some(4.0));
        let r = mantra_types::quantile::quantile_sorted(
            &[1.0, 2.0, 3.0, 4.0],
            0.3,
            QuantileType::Type5,
        );
        assert_eq!(weighted_quantile(&pairs, 0.3), r);
    }

    #[test]
    fn a_heavier_value_pulls_the_quantile_and_a_censored_one_leaves_it_undefined() {
        // Weights 1, 3: positions 1/8 and 5/8; the median is 1/4 of the way past 1/8 ... 5/8.
        let pairs = [(0.0, 1.0), (4.0, 3.0)];
        assert_eq!(weighted_quantile(&pairs, 0.5), Some(3.0));
        let censored = [(f64::NEG_INFINITY, 1.0), (4.0, 3.0)];
        assert_eq!(weighted_quantile(&censored, 0.5), None);
        assert_eq!(weighted_quantile(&censored, 0.625), Some(4.0));
    }

    #[test]
    fn without_a_penalty_the_regression_is_each_knots_sample_quantile() {
        // Two records at each of three x: with lambda 0 each knot takes a median of its records
        // (any value between them minimizes the loss), and the loss is their half-range sum.
        let xs = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
        let ys = [1.0, 3.0, 2.0, 2.0, 5.0, 9.0];
        let fit = quantile_spline(&xs, &ys, 0.5, 0.0).unwrap();
        assert_eq!(fit.knots, vec![1.0, 2.0, 3.0]);
        assert!(
            (fit.loss - 0.5 * (2.0 + 0.0 + 4.0)).abs() < 1e-7,
            "{}",
            fit.loss
        );
        assert!(fit.values[0] >= 1.0 - 1e-7 && fit.values[0] <= 3.0 + 1e-7);
        assert!((fit.values[1] - 2.0).abs() < 1e-7);
        // The 0.75 quantile of {1, 3} by the check loss is 3 (any value in [3, 3]).
        let upper = quantile_spline(&xs, &ys, 0.75, 0.0).unwrap();
        assert!((upper.values[0] - 3.0).abs() < 1e-7, "{:?}", upper.values);
        assert!((upper.values[2] - 9.0).abs() < 1e-7, "{:?}", upper.values);
    }

    #[test]
    fn a_large_penalty_makes_the_regression_a_line() {
        let xs: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let ys: Vec<f64> = xs
            .iter()
            .map(|x| 2.0 + 0.5 * x + if (*x as i64) % 3 == 0 { 1.0 } else { -0.5 })
            .collect();
        let fit = quantile_spline(&xs, &ys, 0.5, 1e6).unwrap();
        let slopes: Vec<f64> = fit.values.windows(2).map(|w| w[1] - w[0]).collect();
        for s in &slopes {
            assert!((s - slopes[0]).abs() < 1e-6, "{slopes:?}");
        }
        assert!((slopes[0] - 0.5).abs() < 1e-6);
        // The fit is linear between knots and absent outside them.
        assert_eq!(fit.at(-1.0), None);
        assert_eq!(fit.at(f64::NAN), None);
        assert_eq!(fit.at(fit.knots[0]), Some(fit.values[0]));
        let mid = fit.at(2.5).unwrap();
        assert!((mid - 0.5 * (fit.values[2] + fit.values[3])).abs() < 1e-12);
    }

    #[test]
    fn the_aic_counts_interpolated_records_and_is_undefined_without_loss() {
        let xs = [1.0, 2.0, 3.0];
        let ys = [1.0, 4.0, 2.0];
        let exact = quantile_spline(&xs, &ys, 0.5, 0.0).unwrap();
        assert_eq!(exact.interpolated, 3);
        assert_eq!(exact.aic(0.5, 3), None);
        let line = quantile_spline(&xs, &ys, 0.5, 1e6).unwrap();
        assert!(line.loss > 0.0);
        let n = 3.0;
        let want = -2.0 * n * (math::ln(0.25) - 1.0 - math::ln(line.loss / n))
            + 2.0 * line.interpolated as f64;
        assert!((line.aic(0.5, 3).unwrap() - want).abs() < 1e-12);
    }

    #[test]
    fn silverman_is_the_rule_of_thumb() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
        // sd = sqrt(2.5), IQR (type 7) = 2: min(1.5811, 1.4925) = 1.4925.
        let h = silverman(&xs).unwrap();
        assert!((h - 0.9 * (2.0 / 1.34) * math::powf(5.0, -0.2)).abs() < 1e-12);
        assert!(silverman(&[2.0, 2.0]).unwrap_err().contains("declare one"));
    }
}
