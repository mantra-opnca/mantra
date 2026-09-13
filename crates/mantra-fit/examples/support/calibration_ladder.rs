//! Helpers shared by the calibration-ladder harness (`calibration_ladder.rs`, issue #10), its
//! truth-vs-fit objective audit (`calibration_ladder_optimum_audit.rs`), and its design-scaling
//! sweep (`calibration_ladder_design_scaling.rs`, both issue #162), so all three see exactly the
//! same replicate populations and parameter naming.
//!
//! `#[path]`-included separately into each binary (not a shared library), so a helper unused by
//! one of the three (e.g. `calibration_ladder_optimum_audit.rs` doesn't need
//! `empirical_95_coverage`) would otherwise fail that binary's own dead-code lint — same pattern
//! as `support/synthetic_generic_ode.rs`.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{EventKind, SegmentedPopulation};
use mantra_engine::SimulationReport;
use mantra_model::ModelPackage;

/// Rebuilds a `SegmentedPopulation` with this replicate's simulated observation values
/// substituted in, keyed by `(subject, source_row)`. Subjects with no records for this replicate
/// (a captured simulation failure) are dropped from the returned population rather than left with
/// stale placeholder values; the caller compares the returned count against the truth
/// population's subject count to detect this rather than silently fitting on placeholder data.
pub fn population_from_simulated_replicate(
    population: &SegmentedPopulation,
    report: &SimulationReport,
    replicate: usize,
) -> (SegmentedPopulation, usize) {
    let mut values: BTreeMap<(String, usize), f64> = BTreeMap::new();
    let mut simulated_subjects: BTreeSet<String> = BTreeSet::new();
    for record in &report.records {
        if record.replicate != replicate {
            continue;
        }
        simulated_subjects.insert(record.subject.0.clone());
        if let Some(value) = record.simulated_observation {
            values.insert((record.subject.0.clone(), record.source_row), value);
        }
    }

    let mut replicate_population = population.clone();
    replicate_population
        .subjects
        .retain(|subject| simulated_subjects.contains(&subject.subject.0));
    replicate_population.total_records = replicate_population
        .subjects
        .iter()
        .map(|subject| subject.events.len())
        .sum();

    for subject in &mut replicate_population.subjects {
        for event in &mut subject.events {
            if let EventKind::Observation { value } = &mut event.event {
                if let Some(&simulated) = values.get(&(subject.subject.0.clone(), event.source_row))
                {
                    *value = simulated;
                }
            }
        }
    }

    let simulated_subject_count = replicate_population.subjects.len();
    (replicate_population, simulated_subject_count)
}

pub fn truth_natural_parameter_map(truth_pkg: &ModelPackage) -> BTreeMap<String, f64> {
    let mut map = BTreeMap::new();
    for parameter in &truth_pkg.scientific_model.parameters {
        map.insert(parameter.id.0.clone(), parameter.value);
    }
    for block in &truth_pkg.scientific_model.random_effects {
        for (row, eta_row) in block.effects.iter().enumerate() {
            for (col, eta_col) in block.effects.iter().enumerate() {
                if row == col {
                    map.insert(
                        format!("omega_variance[{}]", eta_row.0),
                        block.covariance[row][col],
                    );
                } else if row > col {
                    map.insert(
                        format!("omega_covariance[{},{}]", eta_row.0, eta_col.0),
                        block.covariance[row][col],
                    );
                }
            }
        }
    }
    map
}

/// Finds the two `quantiles` entries nearest probability 0.025 and 0.975 (the default
/// `quantile_probabilities`, but matched by value rather than a hardcoded index so this stays
/// correct if a caller ever requests a different set) and reports whether `truth` falls between
/// them. Returns `None` when `quantiles` is empty (draws not requested, or every draw failed to
/// produce a valid point for this parameter), so callers can fall back to the Wald-based check.
pub fn empirical_95_coverage(quantiles: &[mantra_fit::QuantileValue], truth: f64) -> Option<bool> {
    if quantiles.is_empty() {
        return None;
    }
    let lower = quantiles
        .iter()
        .min_by(|a, b| {
            (a.probability - 0.025)
                .abs()
                .total_cmp(&(b.probability - 0.025).abs())
        })?
        .value;
    let upper = quantiles
        .iter()
        .min_by(|a, b| {
            (a.probability - 0.975)
                .abs()
                .total_cmp(&(b.probability - 0.975).abs())
        })?
        .value;
    Some(lower <= truth && truth <= upper)
}
