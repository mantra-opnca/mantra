//! The summary of a benchmark's arms (issue #86): medians, speedup against the one-thread arm,
//! parallel efficiency, and `not_comparable` wherever the work differs.

use crate::report::*;
use mantra_types::quantile::{quantile_sorted, QuantileType};
use mantra_types::NumericalMode;

/// The relative objective difference a relaxed run is held to across thread counts. Relaxed mode
/// reduces in a different fixed order, so last bits differ; a larger difference is a defect.
pub const RELAXED_OBJECTIVE_RELATIVE_TOLERANCE: f64 = 1e-8;

/// Sample quantile definition behind every spread.
pub const QUANTILE_TYPE: QuantileType = QuantileType::Type7;

fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(|a, b| a.total_cmp(b));
    values
}

pub(crate) fn median(values: &[f64]) -> Option<f64> {
    quantile_sorted(&sorted(values.to_vec()), 0.5, QUANTILE_TYPE)
}

fn spread(values: &[f64]) -> Option<Spread> {
    let values = sorted(values.to_vec());
    let at = |p| quantile_sorted(&values, p, QUANTILE_TYPE);
    Some(Spread {
        min: *values.first()?,
        q1: at(0.25)?,
        median: at(0.5)?,
        q3: at(0.75)?,
        max: *values.last()?,
    })
}

/// An arm that gives measurements a comparison may use: it completed, reported at least one
/// attempt, and no subject failed.
pub(crate) fn usable(arm: &ArmRecord) -> bool {
    arm.status == ArmStatus::Completed
        && arm.attempt_count.is_some_and(|count| count > 0)
        && arm.subjects_failed.unwrap_or(0) == 0
}

fn included_seconds(arm: &ArmRecord) -> Vec<f64> {
    arm.attempts
        .iter()
        .flatten()
        .filter(|attempt| !attempt.excluded_from_summary)
        .map(|attempt| attempt.seconds)
        .collect()
}

fn status_sequence(arm: &ArmRecord) -> Vec<&str> {
    arm.attempts
        .iter()
        .flatten()
        .map(|attempt| attempt.status.as_str())
        .collect()
}

/// Why `arm` is not comparable with `baseline`, if it is not.
fn not_comparable(baseline: &ArmRecord, arm: &ArmRecord, strict: bool) -> Option<String> {
    if baseline.attempt_count != arm.attempt_count {
        return Some(format!(
            "{} attempts against the one-thread arm's {}",
            arm.attempt_count.unwrap_or(0),
            baseline.attempt_count.unwrap_or(0)
        ));
    }
    if status_sequence(baseline) != status_sequence(arm) {
        return Some("the attempts' outcomes differ from the one-thread arm's".into());
    }
    if strict {
        if baseline.work != arm.work {
            return Some("the evaluation counts of the attempts differ".into());
        }
        if baseline.objective_bits != arm.objective_bits
            || baseline.estimates_digest != arm.estimates_digest
        {
            return Some(
                "strict mode promises bitwise agreement and the objective or estimates differ"
                    .into(),
            );
        }
    }
    None
}

fn relative_difference(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1.0)
}

/// Summarizes `arms`, in the order requested, for the thread counts and mode given.
pub fn summarize(
    arms: &[ArmRecord],
    thread_counts: &[usize],
    repeats: usize,
    mode: NumericalMode,
) -> SummaryRecord {
    let strict = mode == NumericalMode::Strict;
    let baseline = arms.iter().find(|arm| arm.threads == 1 && usable(arm));
    // The one-thread arm's own summary: the median over its usable repeats of each repeat's
    // median, so the one-thread row is exactly 1.
    let baseline_median = median(
        &arms
            .iter()
            .filter(|arm| arm.threads == 1 && usable(arm))
            .filter_map(|arm| median(&included_seconds(arm)))
            .collect::<Vec<_>>(),
    );
    let mut per_threads = Vec::new();
    for &threads in thread_counts {
        let slots: Vec<&ArmRecord> = arms.iter().filter(|arm| arm.threads == threads).collect();
        let usable_slots: Vec<&ArmRecord> =
            slots.iter().copied().filter(|arm| usable(arm)).collect();
        let repeat_medians: Vec<f64> = usable_slots
            .iter()
            .filter_map(|arm| median(&included_seconds(arm)))
            .collect();
        let all_attempts: Vec<f64> = usable_slots
            .iter()
            .flat_map(|arm| included_seconds(arm))
            .collect();
        let median_seconds = median(&repeat_medians);
        let comparability = match (baseline, usable_slots.is_empty()) {
            (_, true) => Comparability::NotComparable {
                reason: "no usable repeat at this thread count".into(),
            },
            (None, false) => Comparability::NotComparable {
                reason: "no usable one-thread arm to compare with".into(),
            },
            (Some(base), false) => usable_slots
                .iter()
                .filter(|arm| !std::ptr::eq(**arm, base))
                .find_map(|arm| not_comparable(base, arm, strict))
                .map_or(Comparability::Comparable, |reason| {
                    Comparability::NotComparable { reason }
                }),
        };
        let comparable = comparability == Comparability::Comparable;
        let speedup = match (comparable, baseline_median, median_seconds) {
            (true, Some(base), Some(this)) if this > 0.0 => Some(base / this),
            _ => None,
        };
        per_threads.push(ThreadSummary {
            threads,
            repeats_requested: repeats,
            repeats_usable: usable_slots.len(),
            median_attempt_seconds: median_seconds,
            attempt_spread: spread(&all_attempts),
            repeat_median_spread: spread(&repeat_medians),
            speedup_vs_one_thread: speedup,
            parallel_efficiency: speedup.map(|s| s / threads as f64),
            comparability,
        });
    }
    SummaryRecord {
        label: SUMMARY_LABEL.to_string(),
        baseline_threads: baseline.map(|arm| arm.threads),
        per_threads,
        agreement: agreement(arms, mode),
        limits: LIMITS.to_string(),
    }
}

fn agreement(arms: &[ArmRecord], mode: NumericalMode) -> Option<AgreementRecord> {
    let usable_arms: Vec<&ArmRecord> = arms.iter().filter(|arm| usable(arm)).collect();
    let first = usable_arms.first()?;
    let bitwise = usable_arms.iter().all(|arm| {
        arm.objective_bits == first.objective_bits && arm.estimates_digest == first.estimates_digest
    });
    let max_difference = usable_arms
        .iter()
        .filter_map(|arm| Some(relative_difference(first.objective?, arm.objective?)))
        .fold(None, |acc: Option<f64>, d| {
            Some(acc.map_or(d, |a| a.max(d)))
        });
    let strict = mode == NumericalMode::Strict;
    Some(AgreementRecord {
        numerical_mode: if strict { "strict" } else { "relaxed" }.to_string(),
        bitwise_identical_objective_and_estimates: bitwise,
        max_relative_objective_difference: max_difference,
        declared_tolerance: (!strict).then_some(RELAXED_OBJECTIVE_RELATIVE_TOLERANCE),
        within_contract: if strict {
            bitwise
        } else {
            max_difference.is_none_or(|d| d <= RELAXED_OBJECTIVE_RELATIVE_TOLERANCE)
        },
    })
}
