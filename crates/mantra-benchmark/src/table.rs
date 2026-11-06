//! The concise table the command prints beside its report (issue #86).

use crate::report::*;

fn seconds(value: Option<f64>) -> String {
    value.map_or("-".into(), |v| format!("{v:.4}"))
}

/// The report as a table: what was timed, then one row per requested thread count. A figure that
/// does not exist prints `-`, never a zero.
pub fn render_table(report: &FitBenchmarkReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "mantra benchmark-fit: {SUMMARY_LABEL} (not a prediction of convergence or of total fit time)\n"
    ));
    if let Some(fit) = &report.fit {
        out.push_str(&format!(
            "objective {} | optimizer {} | structure {} | numerical mode {} | budget {} attempted iteration(s)\n",
            fit.objective,
            fit.optimizer,
            fit.latent_structure,
            fit.numerical_mode,
            fit.attempted_iteration_budget
        ));
    }
    if let Some(data) = &report.data {
        out.push_str(&format!(
            "data {} | {} subject(s), {} record(s) | detected logical parallelism {} ({} {})\n",
            data.mode,
            data.subjects,
            data.records,
            report.hardware.logical_parallelism,
            report.hardware.os,
            report.hardware.arch
        ));
    }
    if let Some(preflight) = &report.preflight {
        out.push_str(&format!(
            "identifiability check at the generating truth ({}): {:?}{}\n",
            preflight.operator,
            preflight.verdict,
            if preflight.labelled_identifiable {
                " (local, not global or practical)"
            } else {
                ""
            }
        ));
    }
    for refusal in &report.refusals {
        out.push_str(&format!(
            "refused [{}]: {}\n",
            refusal.code, refusal.message
        ));
    }
    if let Some(summary) = &report.summary {
        out.push_str(&format!(
            "{:>7} {:>8} {:>9} {:>14} {:>8} {:>10}  {}\n",
            "threads", "repeats", "attempts", "median s/att", "speedup", "efficiency", "comparison"
        ));
        for row in &summary.per_threads {
            let attempts = report
                .arms
                .iter()
                .filter(|arm| arm.threads == row.threads)
                .filter_map(|arm| arm.attempt_count)
                .map(|count| count.to_string())
                .collect::<Vec<_>>()
                .join("/");
            let comparison = match &row.comparability {
                Comparability::Comparable => "comparable".to_string(),
                Comparability::NotComparable { reason } => format!("not_comparable: {reason}"),
            };
            out.push_str(&format!(
                "{:>7} {:>8} {:>9} {:>14} {:>8} {:>10}  {}\n",
                row.threads,
                format!("{}/{}", row.repeats_usable, row.repeats_requested),
                if attempts.is_empty() {
                    "-".into()
                } else {
                    attempts
                },
                seconds(row.median_attempt_seconds),
                row.speedup_vs_one_thread
                    .map_or("-".into(), |s| format!("{s:.2}x")),
                row.parallel_efficiency
                    .map_or("-".into(), |e| format!("{:.0}%", e * 100.0)),
                comparison
            ));
        }
        if let Some(agreement) = &summary.agreement {
            out.push_str(&format!(
                "numerical agreement across arms ({}): {}\n",
                agreement.numerical_mode,
                if agreement.within_contract {
                    "within contract"
                } else {
                    "OUTSIDE CONTRACT"
                }
            ));
        }
    }
    for arm in report
        .arms
        .iter()
        .filter(|arm| arm.status != ArmStatus::Completed)
    {
        out.push_str(&format!(
            "arm repeat {} threads {}: {:?}: {}\n",
            arm.repeat,
            arm.threads,
            arm.status,
            arm.reason.as_deref().unwrap_or("")
        ));
    }
    out.push_str(&format!("status: {:?}\n", report.status));
    out
}
