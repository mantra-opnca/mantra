//! Informative censoring (issue #338): a declared logistic dropout model on the observed history,
//! stabilized inverse-probability-of-censoring weights on every row the nuisance models are fit
//! to, and the declared tipping-point sensitivity.
//!
//! Dropout at the end of interval `k` is the subject's follow-up ending there before the horizon
//! without an event. Its probability given the row's features is `p_k`; the marginal proportion
//! `pbar_k` among the rows at risk stabilizes the weight. A row of interval `k` is observed only
//! if the subject stayed through the ends of intervals `1..k-1`, so its weight is
//! `prod_{j<k} (1 - pbar_j) / (1 - p_j)`.
//!
//! The tipping point is a selection model: a subject whose next interval holds the event drops
//! out with log-odds shifted by `delta`, `p_j(delta) = expit(logit p_j + delta 1{event at j+1})`,
//! which the observed rows evaluate from their own events. `delta = 0` is the declared model;
//! the results over the declared range are reported together, never one of them alone.

use crate::gcomp::FittedModel;
use crate::nuisance::fit::{fit, FitMetric, Fitted, Model, NuisanceRow};
use crate::report::WeightSummary;
use crate::run::NUISANCE_MAX_ITERATIONS;
use crate::table::Table;
use mantra_types::math;
use mantra_types::{MantraError, ReductionOrder, Result};

pub const WEIGHT_STATEMENT: &str = "the censoring weights are estimated and then held: their own \
estimation error is not in the nuisance fits' sandwich covariances, and only the subject bootstrap \
carries it";

/// The rows of the censoring model: every at-risk row, the response one where the subject's
/// follow-up ended at the row's end before the horizon without an event.
pub fn rows(table: &Table, model: &Model) -> (Vec<NuisanceRow>, usize) {
    let mut out = Vec::new();
    let mut excluded = 0;
    for subject in &table.subjects {
        for (k, _) in subject.rows.iter().enumerate() {
            let features = table.features(subject, k);
            if model
                .predictor
                .features
                .iter()
                .any(|f| !features.contains_key(f))
            {
                excluded += 1;
                continue;
            }
            let dropped = subject.censored && k + 1 == subject.rows.len();
            out.push(NuisanceRow {
                subject: subject.index,
                features,
                response: f64::from(u8::from(dropped)),
                weight: 1.0,
            });
        }
    }
    (out, excluded)
}

/// Fits the censoring model.
pub fn fit_model(
    model: &Model,
    rows: &[NuisanceRow],
    order: ReductionOrder,
    metric: FitMetric,
) -> Result<Fitted> {
    let dropouts = rows.iter().filter(|r| r.response == 1.0).count();
    if dropouts == 0 {
        return Err(MantraError::Validation(
            "the request declares informative censoring, but no subject dropped out before the \
horizon without an event: the censoring model has no event to fit; declare \
administrative_non_informative censoring"
                .into(),
        ));
    }
    fit(model, rows, order, metric, NUISANCE_MAX_ITERATIONS)
}

/// Writes every row's stabilized weight into `table` at the dropout log-odds shift `delta`.
pub fn weigh(table: &mut Table, fitted: &FittedModel, delta: f64) -> Result<WeightSummary> {
    let n = table.grid.intervals();
    // The marginal dropout proportion per interval among the rows at risk.
    let mut at_risk = vec![0usize; n];
    let mut dropped = vec![0usize; n];
    for subject in &table.subjects {
        for (k, _) in subject.rows.iter().enumerate() {
            at_risk[k] += 1;
            if subject.censored && k + 1 == subject.rows.len() {
                dropped[k] += 1;
            }
        }
    }
    let marginal: Vec<f64> = (0..n)
        .map(|k| {
            if at_risk[k] == 0 {
                0.0
            } else {
                dropped[k] as f64 / at_risk[k] as f64
            }
        })
        .collect();
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut sum = 0.0;
    let mut count = 0usize;
    for s in 0..table.subjects.len() {
        let mut cumulative = 1.0;
        let rows = table.subjects[s].rows.len();
        #[allow(clippy::needless_range_loop)]
        for k in 0..rows {
            table.subjects[s].rows[k].weight = cumulative;
            min = min.min(cumulative);
            max = max.max(cumulative);
            sum += cumulative;
            count += 1;
            if k + 1 < rows {
                let features = table.features(&table.subjects[s], k);
                let p = match fitted.model.predictor.value(&fitted.theta, &features) {
                    Ok(logit) => {
                        let shift = if table.subjects[s].rows[k + 1].event.is_primary() {
                            delta
                        } else {
                            0.0
                        };
                        1.0 / (1.0 + math::exp(-(logit + shift)))
                    }
                    Err(_) => marginal[k],
                };
                if p >= 1.0 {
                    return Err(MantraError::Numerical(format!(
                        "subject {} interval {}: the fitted dropout probability is one, so the row \
after it has no finite censoring weight",
                        table.subjects[s].id,
                        k + 1
                    )));
                }
                cumulative *= (1.0 - marginal[k]) / (1.0 - p);
            }
        }
    }
    Ok(WeightSummary {
        stabilized: true,
        min,
        max,
        mean: if count == 0 { 1.0 } else { sum / count as f64 },
        statement: WEIGHT_STATEMENT.into(),
    })
}
