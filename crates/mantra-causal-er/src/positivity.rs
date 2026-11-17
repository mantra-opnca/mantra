//! Positivity diagnostics tied to the interventions the g-formula actually simulates.
//!
//! For each level `e` and interval `i`, the first mediator's values as the g-formula draws them
//! under `e` are cut into quantile strata (`mantra_types::quantile`, type 7), and the observed
//! at-risk rows of that interval with an exposure within the bandwidth of `e` are counted in each
//! stratum. A level outside the interval's observed exposure range is `extrapolation_dominated`;
//! an empty stratum `unsupported`; one below `min_rows` `sparse`. This is an ordinary support
//! count, never an information matrix.

use crate::gcomp::SubjectPaths;
use crate::report::{PositivityInterval, PositivityLevel, SupportStratum, SupportVerdict};
use crate::request::PositivityRequest;
use crate::table::Table;
use mantra_types::quantile::{quantile_sorted, QuantileType};

pub fn diagnose(
    table: &Table,
    paths: &[SubjectPaths],
    levels: &[f64],
    request: &PositivityRequest,
) -> Vec<PositivityLevel> {
    let n = table.grid.intervals();
    levels
        .iter()
        .enumerate()
        .map(|(l, &level)| {
            let intervals: Vec<PositivityInterval> = (0..n)
                .map(|i| {
                    let observed: Vec<(f64, f64)> = table
                        .subjects
                        .iter()
                        .filter_map(|s| s.rows.get(i))
                        .filter_map(|row| match (&row.exposure, row.mediators.first()) {
                            (Ok(e), Some(Some(b))) => Some((*e, *b)),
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
                        .filter(|(e, _)| (e - level).abs() <= request.bandwidth)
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
                    let strata: Vec<SupportStratum> = cuts
                        .windows(2)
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
                        .collect();
                    let verdict = if observed.is_empty() || level < low || level > high {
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
                level,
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
