//! Choosing one support from a solver's path by the declared complexity rule, and repeating the
//! whole selection on bootstrap resamples of the units.

use crate::library::{CompiledLibrary, Design};
use crate::request::{ColumnScale, ComplexityRule, SolverSpec};
use crate::solve::{fit_support, path, scales, PathPoint, Regression};
use mantra_engine::rng::KeyedRng;
use mantra_types::math;
use std::collections::BTreeSet;

/// One setting of the path as the rule read it.
#[derive(Debug, Clone, PartialEq)]
pub struct PathEntry {
    /// The threshold or penalty; none for the constant-only support every path starts with.
    pub setting: Option<f64>,
    pub support: Option<Vec<usize>>,
    pub failure: Option<String>,
    /// The rule's criterion: the held-out weighted mean squared error, or the BIC.
    pub criterion: Option<f64>,
    /// `teacher_discrepancy_at_design`: the mean squared residual at the design points, which
    /// were not fitted.
    pub design_criterion: Option<f64>,
    /// `one_se`: the standard error of the paired difference from the path's minimum.
    pub standard_error: Option<f64>,
    /// Whether the rule admits the entry (within one standard error; every scored entry under
    /// `bic`).
    pub admissible: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub path: Vec<PathEntry>,
    pub chosen: usize,
    pub support: Vec<usize>,
    /// Whether the chosen support meets the rule. `teacher_discrepancy` chooses the closest
    /// support where none is within the teacher's uncertainty, and says so here.
    pub rule_met: bool,
}

/// The design points `teacher_discrepancy_at_design` scores a support at: the same ones for the
/// full rows and every resample.
#[derive(Debug, Clone, PartialEq)]
pub struct DesignPoints {
    /// Every term's value, per point.
    pub values: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    /// The points' mean teacher variance.
    pub teacher_variance: f64,
}

/// What a selection reads besides the rows.
#[derive(Debug, Clone, Copy)]
pub struct Rules<'a> {
    pub library: &'a CompiledLibrary,
    pub solver: &'a SolverSpec,
    /// The solver's settings, fixed on the full rows.
    pub settings: &'a [f64],
    pub column_scale: ColumnScale,
    pub complexity: ComplexityRule,
    /// Given exactly where the rule reads design points.
    pub design: Option<&'a DesignPoints>,
}

/// A path entry before the rule reads it: its setting and its support or failure.
type RawEntry = (Option<f64>, std::result::Result<Vec<usize>, String>);

fn with_null(points: Vec<PathPoint>) -> Vec<RawEntry> {
    std::iter::once((None, Ok(Vec::new())))
        .chain(points.into_iter().map(|p| (Some(p.setting), p.support)))
        .collect()
}

/// The units of `rows` dealt into folds: sorted, shuffled by a draw keyed by the seed and the
/// resample, and dealt round robin. Copies of one unit in a resample share its fold.
fn folds(
    unit: &[usize],
    rows: &[usize],
    folds: usize,
    seed: u64,
    resample: usize,
) -> Vec<(usize, usize)> {
    let mut units: Vec<usize> = rows
        .iter()
        .map(|&i| unit[i])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut rng = KeyedRng::new(seed, None, resample, "", "effect_discovery.folds");
    for i in (1..units.len()).rev() {
        let j = (rng.sample_uniform() * (i + 1) as f64).floor() as usize;
        units.swap(i, j.min(i));
    }
    units
        .into_iter()
        .enumerate()
        .map(|(index, u)| (u, index % folds))
        .collect()
}

/// The declared selection on `rows` (positions in the design; a resample repeats them).
/// `resample` keys the fold draw: zero is the full sample.
pub fn select(
    reg: &Regression,
    unit: &[usize],
    rows: &[usize],
    rules: &Rules,
    resample: usize,
) -> std::result::Result<Selection, String> {
    let scale = scales(reg, rows, rules.column_scale)?;
    let full = with_null(path(
        rules.solver,
        reg,
        rows,
        &scale,
        rules.library,
        rules.settings,
    ));
    let mut entries: Vec<PathEntry> = full
        .iter()
        .map(|(setting, support)| PathEntry {
            setting: *setting,
            support: support.as_ref().ok().cloned(),
            failure: support.as_ref().err().cloned(),
            criterion: None,
            design_criterion: None,
            standard_error: None,
            admissible: false,
        })
        .collect();
    // A support with no unpenalized fit on the rows cannot be chosen.
    for entry in &mut entries {
        if let Some(support) = &entry.support {
            if let Err(why) = fit_support(reg, rows, support, &scale) {
                entry.failure = Some(why);
            }
        }
    }
    // Per entry, its worse score as a multiple of its limit: `teacher_discrepancy_at_design`.
    let mut worst = vec![f64::INFINITY; entries.len()];
    match rules.complexity {
        ComplexityRule::Bic => {
            let n = rows.len() as f64;
            for entry in &mut entries {
                if entry.failure.is_some() {
                    continue;
                }
                let support = entry.support.as_ref().expect("no failure");
                let fit = fit_support(reg, rows, support, &scale).expect("fitted above");
                entry.criterion = Some(
                    n * math::ln((fit.weighted_rss / n).max(f64::MIN_POSITIVE))
                        + math::ln(n) * support.len() as f64,
                );
                entry.admissible = true;
            }
        }
        ComplexityRule::TeacherDiscrepancy { factor }
        | ComplexityRule::TeacherDiscrepancyAtDesign { factor, .. } => {
            let design = match rules.complexity {
                ComplexityRule::TeacherDiscrepancyAtDesign { design_factor, .. } => Some((
                    rules.design.ok_or(
                        "the teacher_discrepancy_at_design rule was given no design point",
                    )?,
                    design_factor,
                )),
                _ => None,
            };
            let total: f64 = rows.iter().map(|&i| reg.weights[i]).sum();
            let variance: f64 = rows
                .iter()
                .map(|&i| reg.weights[i] * reg.teacher_variance[i])
                .sum::<f64>()
                / total;
            if !variance.is_finite() {
                return Err(
                    "the teacher-discrepancy rules need a teacher_sd on every fitted row".into(),
                );
            }
            for (entry, worst) in entries.iter_mut().zip(&mut worst) {
                if entry.failure.is_some() {
                    continue;
                }
                let support = entry.support.as_ref().expect("no failure");
                let fit = fit_support(reg, rows, support, &scale).expect("fitted above");
                let discrepancy = fit.weighted_rss / total;
                entry.criterion = Some(discrepancy);
                entry.admissible = discrepancy <= factor * variance;
                if let Some((points, design_factor)) = design {
                    let at_design = points
                        .values
                        .iter()
                        .zip(&points.y)
                        .map(|(values, y)| (y - fit.predict(|c| values[c])).powi(2))
                        .sum::<f64>()
                        / points.y.len() as f64;
                    let limit = design_factor * points.teacher_variance;
                    entry.design_criterion = Some(at_design);
                    entry.admissible &= at_design <= limit;
                    *worst = (discrepancy / (factor * variance)).max(at_design / limit);
                }
            }
        }
        ComplexityRule::OneSe { folds: k, seed } => {
            let assignment = folds(unit, rows, k, seed, resample);
            if assignment.len() < k {
                return Err(format!(
                    "{} resampling units cannot be dealt into {k} folds",
                    assignment.len()
                ));
            }
            let fold_of = |u: usize| {
                assignment
                    .iter()
                    .find(|(unit, _)| *unit == u)
                    .expect("every unit is dealt")
                    .1
            };
            let unit_slot = |u: usize| {
                assignment
                    .iter()
                    .position(|(unit, _)| *unit == u)
                    .expect("every unit is dealt")
            };
            // loss[entry][unit]: the unit's held-out weighted squared error.
            let mut loss = vec![vec![0.0; assignment.len()]; entries.len()];
            let mut scored = vec![true; entries.len()];
            for fold in 0..k {
                let train: Vec<usize> = rows
                    .iter()
                    .copied()
                    .filter(|&i| fold_of(unit[i]) != fold)
                    .collect();
                let test: Vec<usize> = rows
                    .iter()
                    .copied()
                    .filter(|&i| fold_of(unit[i]) == fold)
                    .collect();
                let fold_scale = scales(reg, &train, rules.column_scale)
                    .map_err(|why| format!("fold {fold}: {why}"))?;
                let fold_path = with_null(path(
                    rules.solver,
                    reg,
                    &train,
                    &fold_scale,
                    rules.library,
                    rules.settings,
                ));
                for (e, (_, support)) in fold_path.iter().enumerate() {
                    let fit = support
                        .as_ref()
                        .ok()
                        .and_then(|s| fit_support(reg, &train, s, &fold_scale).ok());
                    let Some(fit) = fit else {
                        scored[e] = false;
                        continue;
                    };
                    for &i in &test {
                        let residual = reg.y[i] - fit.predict(|c| reg.columns[c][i]);
                        loss[e][unit_slot(unit[i])] += reg.weights[i] * residual * residual;
                    }
                }
            }
            let total: f64 = rows.iter().map(|&i| reg.weights[i]).sum();
            let mean = |e: usize| loss[e].iter().sum::<f64>() / total;
            let eligible: Vec<usize> = (0..entries.len())
                .filter(|&e| scored[e] && entries[e].failure.is_none())
                .collect();
            let Some(&best) = eligible
                .iter()
                .min_by(|&&a, &&b| mean(a).total_cmp(&mean(b)))
            else {
                return Err("no support of the path could be scored on every fold".into());
            };
            let units = assignment.len() as f64;
            for &e in &eligible {
                let differences: Vec<f64> = (0..assignment.len())
                    .map(|u| loss[e][u] - loss[best][u])
                    .collect();
                let centre = differences.iter().sum::<f64>() / units;
                let variance = differences
                    .iter()
                    .map(|d| (d - centre).powi(2))
                    .sum::<f64>()
                    / (units - 1.0).max(1.0);
                let se = (units * variance).sqrt() / total;
                entries[e].criterion = Some(mean(e));
                entries[e].standard_error = Some(se);
                entries[e].admissible = mean(e) - mean(best) <= se;
            }
        }
    }
    // Where no support is within the teacher's uncertainty, the closest one is chosen.
    let rule_met = entries.iter().any(|e| e.admissible);
    let eligible = |e: usize| {
        entries[e].admissible
            || (!rule_met
                && matches!(
                    rules.complexity,
                    ComplexityRule::TeacherDiscrepancy { .. }
                        | ComplexityRule::TeacherDiscrepancyAtDesign { .. }
                )
                && entries[e].criterion.is_some())
    };
    let chosen = (0..entries.len())
        .filter(|&e| eligible(e))
        .min_by(|&a, &b| {
            let size = |e: usize| entries[e].support.as_ref().expect("scored").len();
            let criterion = |e: usize| entries[e].criterion.expect("scored");
            match rules.complexity {
                ComplexityRule::TeacherDiscrepancy { .. } if !rule_met => {
                    criterion(a).total_cmp(&criterion(b))
                }
                ComplexityRule::TeacherDiscrepancyAtDesign { .. } if !rule_met => {
                    worst[a].total_cmp(&worst[b])
                }
                // The smallest admissible support, then the better criterion.
                ComplexityRule::OneSe { .. }
                | ComplexityRule::TeacherDiscrepancy { .. }
                | ComplexityRule::TeacherDiscrepancyAtDesign { .. } => size(a)
                    .cmp(&size(b))
                    .then(criterion(a).total_cmp(&criterion(b))),
                ComplexityRule::Bic => criterion(a)
                    .total_cmp(&criterion(b))
                    .then(size(a).cmp(&size(b))),
            }
        })
        .ok_or_else(|| "no support of the path has an unpenalized fit".to_string())?;
    let support = entries[chosen].support.clone().expect("scored");
    Ok(Selection {
        path: entries,
        chosen,
        support,
        rule_met,
    })
}

/// The design's row positions of bootstrap resample `resample` (one or more): as many units as
/// the design has, drawn with replacement on a stream keyed by the seed and the resample, each
/// with all its rows.
pub fn bootstrap_rows(design: &Design, seed: u64, resample: usize) -> Vec<usize> {
    let n = design.units.len();
    let mut rng = KeyedRng::new(seed, None, resample, "", "effect_discovery.bootstrap");
    let mut rows = Vec::new();
    for _ in 0..n {
        let drawn = ((rng.sample_uniform() * n as f64).floor() as usize).min(n - 1);
        rows.extend((0..design.rows.len()).filter(|&i| design.unit[i] == drawn));
    }
    rows
}
