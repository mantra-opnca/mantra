//! Positivity diagnostics tied to the interventions the g-formula actually simulates.
//!
//! For each arm and interval `i`, the first mediator's values as the g-formula draws them under
//! the arm are cut into quantile strata (`mantra_types::quantile`, type 7), and the observed
//! at-risk rows of that interval with an exposure within the bandwidth of the arm's exposure are
//! counted in each stratum. A constant level's exposure is the level; a dynamic regime's (issue
//! #338) is what it assigned per draw, so the rows compared are those within the bandwidth of the
//! central 95% of the assigned exposures, and the range checked is that interval. An arm outside
//! the interval's observed exposure range is `extrapolation_dominated`; an empty stratum
//! `unsupported`; one below `min_rows` `sparse`. With no mediator (the joint route) there is one
//! stratum. This is an ordinary support count, never an information matrix.

use crate::gcomp::SubjectPaths;
use crate::report::{PositivityInterval, PositivityLevel, SupportStratum, SupportVerdict};
use crate::request::{Arm, PositivityRequest};
use crate::table::Table;
use mantra_types::quantile::{quantile_sorted, QuantileType};

pub fn diagnose(
    table: &Table,
    paths: &[SubjectPaths],
    arms: &[Arm],
    request: &PositivityRequest,
) -> Vec<PositivityLevel> {
    let n = table.grid.intervals();
    arms.iter()
        .enumerate()
        .map(|(l, arm)| {
            let intervals: Vec<PositivityInterval> = (0..n)
                .map(|i| {
                    // The exposure range the arm's rows are compared against.
                    let assigned_range = match arm {
                        Arm::Level(_) => None,
                        Arm::Regime(_) => {
                            let mut assigned: Vec<f64> = paths
                                .iter()
                                .flat_map(|p| p.assigned_exposure[l][i].iter().copied())
                                .collect();
                            assigned.sort_by(f64::total_cmp);
                            let q = |p: f64| quantile_sorted(&assigned, p, QuantileType::Type7);
                            match (q(0.025), q(0.975)) {
                                (Some(a), Some(b)) => Some((a, b)),
                                _ => None,
                            }
                        }
                    };
                    let (arm_low, arm_high) = match (arm, assigned_range) {
                        (Arm::Level(level), _) => (*level, *level),
                        (Arm::Regime(_), Some(range)) => range,
                        (Arm::Regime(_), None) => (f64::NAN, f64::NAN),
                    };
                    let observed: Vec<(f64, f64)> = table
                        .subjects
                        .iter()
                        .filter_map(|s| s.rows.get(i))
                        .filter_map(|row| match (&row.exposure, row.mediators.first()) {
                            (Ok(e), Some(Some(b))) => Some((*e, *b)),
                            (Ok(e), None) => Some((*e, 0.0)),
                            _ => None,
                        })
                        .collect();
                    let (low, high) = observed
                        .iter()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), (e, _)| {
                            (a.min(*e), b.max(*e))
                        });
                    let near: Vec<f64> = observed
                        .iter()
                        .filter(|(e, _)| {
                            *e >= arm_low - request.bandwidth && *e <= arm_high + request.bandwidth
                        })
                        .map(|(_, b)| *b)
                        .collect();
                    let mut simulated: Vec<f64> = paths
                        .iter()
                        .flat_map(|p| p.first_mediator[l][i].iter().copied())
                        .collect();
                    simulated.sort_by(f64::total_cmp);
                    let s = request.mediator_strata;
                    let cuts: Vec<f64> = (0..=s)
                        .filter_map(|j| {
                            quantile_sorted(&simulated, j as f64 / s as f64, QuantileType::Type7)
                        })
                        .collect();
                    let strata: Vec<SupportStratum> = if table.mediators.is_empty() {
                        vec![SupportStratum {
                            lower: f64::NEG_INFINITY,
                            upper: f64::INFINITY,
                            rows_within_bandwidth: near.len(),
                        }]
                    } else {
                        cuts.windows(2)
                            .enumerate()
                            .map(|(j, w)| SupportStratum {
                                lower: w[0],
                                upper: w[1],
                                rows_within_bandwidth: near
                                    .iter()
                                    .filter(|b| {
                                        **b >= w[0]
                                            && (**b < w[1] || (j + 2 == cuts.len() && **b <= w[1]))
                                    })
                                    .count(),
                            })
                            .collect()
                    };
                    let verdict = if observed.is_empty() || !(arm_low >= low && arm_high <= high) {
                        SupportVerdict::ExtrapolationDominated
                    } else if strata.is_empty()
                        || strata.iter().any(|st| st.rows_within_bandwidth == 0)
                    {
                        SupportVerdict::Unsupported
                    } else if strata
                        .iter()
                        .any(|st| st.rows_within_bandwidth < request.min_rows)
                    {
                        SupportVerdict::Sparse
                    } else {
                        SupportVerdict::Supported
                    };
                    PositivityInterval {
                        interval: i + 1,
                        at_risk_rows: observed.len(),
                        rows_within_bandwidth: near.len(),
                        observed_exposure_range: (low, high),
                        assigned_exposure_range: assigned_range,
                        strata,
                        verdict,
                    }
                })
                .collect();
            let mut interval_verdicts = std::collections::BTreeMap::new();
            for interval in &intervals {
                let name = serde_json::to_value(interval.verdict)
                    .ok()
                    .and_then(|v| v.as_str().map(String::from))
                    .unwrap_or_default();
                *interval_verdicts.entry(name).or_insert(0) += 1;
            }
            PositivityLevel {
                level: match arm {
                    Arm::Level(level) => Some(*level),
                    Arm::Regime(_) => None,
                },
                regime: match arm {
                    Arm::Level(_) => None,
                    Arm::Regime(id) => Some(id.clone()),
                },
                interval_verdicts,
                verdict: intervals
                    .iter()
                    .map(|i| i.verdict)
                    .max()
                    .unwrap_or(SupportVerdict::Supported),
                intervals,
            }
        })
        .collect()
}
