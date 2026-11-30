//! Projection, search and selection (issue #318, `docs/postre.md` section 7), on the bank whose
//! subject terms carry one declared covariate map (`CL` by weight): the selection keeps that
//! group alone under both reference arms, the bounded beam finds what exhaustive search finds,
//! every structure keeps its draws and held-out failures in its record, and the report is the
//! same at 1 and 8 threads.

mod support;

use mantra_postre::request::PostreRequest;
use mantra_postre::select::{run_selection, subject_folds};
use serde_json::json;
use support::{base, signal, two_axis_bank};

fn request(arm: serde_json::Value, exhaustive_limit: usize) -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V"], "design": {"kind": "sobol_box", "points_per_scramble": 1,
                 "scrambles": 1, "diagnostic_scrambles": 0, "lower": [0, 0], "upper": [1, 1]},
                 "seed": 1},
        "surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
            {"individual_parameter": "CL_i", "covariate": "AGE", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 40.0}]},
            {"individual_parameter": "V_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]}
        ]},
        "reference": {"arm": arm, "seed": 5, "draws": 200},
        "selection": {"loss_tolerance": 2.0, "probability": 0.8, "folds": 4, "fold_seed": 9,
                      "cv_tolerance": 1.0, "fold_prior_scale": 2.0,
                      "exhaustive_limit": exhaustive_limit, "beam_width": 3}
    }))
    .unwrap()
}

fn gaussian() -> serde_json::Value {
    json!({"kind": "gaussian_map", "scale": 2.0, "starts": 2})
}

#[test]
fn the_selection_keeps_the_declared_group_alone() {
    let bank = signal(&two_axis_bank());
    let base = base();
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    for arm in [
        gaussian(),
        json!({"kind": "horseshoe", "global_scale": 0.5, "slab_scale": 2.0, "chains": 2,
               "warmup": 300}),
    ] {
        let report = run_selection(
            &bank,
            &base.fit.model,
            &base.population,
            &request(arm, 256),
            order,
            Some(1),
        )
        .unwrap();
        let selection = &report.selection;
        assert_eq!(selection.search, "exhaustive");
        assert_eq!(selection.structures.len(), 8);
        let selected = &selection.structures[selection.selected.expect("a structure is adequate")];
        assert_eq!(selected.label, "CL_i~WT:linear", "{selected:?}");
        // The base structure explains nothing; the full reference everything.
        let base_record = selection
            .structures
            .iter()
            .find(|r| r.label == "base")
            .unwrap();
        assert!(!base_record.adequate);
        assert!((base_record.mean_relative_loss.unwrap() - 1.0).abs() < 1e-12);
        let full = &selection.structures[selection.full_reference];
        assert!(full.mean_relative_loss.unwrap() < 1e-12);
        assert!(selection
            .note
            .contains("not an exact predictive KL projection"));
        // Predictive adequacy is judged against the reference refitted in the folds, by the
        // paired difference, never by a score's own standard error or against the best score.
        let reference = &selection.reference_held_out;
        let reference_score = reference.score.expect("the reference is scored");
        assert!(reference.failures.is_empty(), "{:?}", reference.failures);
        for record in &selection.structures {
            let (Some(score), Some(se)) = (record.held_out_score, record.held_out_difference_se)
            else {
                continue;
            };
            assert!(se < record.held_out_se.unwrap(), "{}", record.label);
            let within = score <= reference_score + f64::max(se, 1.0);
            let named = record
                .inadequate_because
                .iter()
                .any(|b| b.contains("above the reference's"));
            assert_eq!(
                within, !named,
                "{}: {score} vs {reference_score}",
                record.label
            );
        }
        // The ties are the other adequate structures of the selected size.
        for &k in &selection.near_equivalent {
            let tie = &selection.structures[k];
            assert!(tie.adequate && tie.coefficients == selected.coefficients);
        }
    }
}

#[test]
fn the_beam_finds_what_exhaustive_search_finds_and_threads_change_nothing() {
    let bank = signal(&two_axis_bank());
    let base = base();
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let exhaustive = run_selection(
        &bank,
        &base.fit.model,
        &base.population,
        &request(gaussian(), 256),
        order,
        Some(1),
    )
    .unwrap();
    let beam = run_selection(
        &bank,
        &base.fit.model,
        &base.population,
        &request(gaussian(), 1),
        order,
        Some(1),
    )
    .unwrap();
    assert!(beam.selection.search.starts_with("grouped_beam"));
    let label = |r: &mantra_postre::select::SelectionReport| {
        r.selection.structures[r.selection.selected.unwrap()]
            .label
            .clone()
    };
    assert_eq!(label(&exhaustive), label(&beam));
    let eight = run_selection(
        &bank,
        &base.fit.model,
        &base.population,
        &request(gaussian(), 256),
        order,
        Some(8),
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&exhaustive).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
}

#[test]
fn subject_folds_partition_the_subjects() {
    let folds = subject_folds(23, 4, 3);
    let mut all: Vec<usize> = folds.iter().flatten().copied().collect();
    all.sort_unstable();
    assert_eq!(all, (0..23).collect::<Vec<_>>());
    assert!(folds.iter().all(|f| f.len() == 5 || f.len() == 6));
    assert_eq!(folds, subject_folds(23, 4, 3));
    assert_ne!(folds, subject_folds(23, 4, 4));
}

/// The bank with subject `i`'s term centred on the anchor moved by noise unrelated to any
/// covariate: a null.
fn null_bank() -> mantra_postre::SurfaceBank {
    let mut bank = two_axis_bank();
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    for point in &mut bank.points {
        point.failures.clear();
        point.stopped_short.clear();
        let z = point.coordinates.clone();
        for (i, value) in point.nll.iter_mut().enumerate() {
            let noise = 0.08 * mantra_types::math::sin(12.9898 * (i as f64 + 1.0));
            let m = [anchor[0] + noise, anchor[1]];
            let h = [400.0, 40.0];
            *value = Some(
                0.5 * (h[0] * (z[0] - m[0]).powi(2) + h[1] * (z[1] - m[1]).powi(2)) + i as f64,
            );
        }
    }
    bank.digest = Some(mantra_postre::bank_digest(&bank).unwrap());
    bank
}

/// Projection presumes a reference that predicts better than the base structure. On a null the
/// reference fits the noise: the base fails by projection, and without the gate a covariate is
/// selected; with it (the default) the base is, the gate naming both held-out scores.
#[test]
fn a_reference_that_does_not_beat_the_base_out_of_sample_selects_the_base() {
    let bank = null_bank();
    let base = base();
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let mut ungated = request(
        json!({"kind": "gaussian_map", "scale": 20.0, "starts": 2}),
        256,
    );
    ungated.selection.as_mut().unwrap().reference_gate = false;
    let report = run_selection(
        &bank,
        &base.fit.model,
        &base.population,
        &ungated,
        order,
        Some(1),
    )
    .unwrap();
    let selection = &report.selection;
    assert!(selection.reference_gate.is_none());
    let base_record = selection
        .structures
        .iter()
        .position(|r| r.label == "base")
        .unwrap();
    assert!(
        !selection.structures[base_record].adequate,
        "{:?}",
        selection.structures[base_record].inadequate_because
    );
    assert_ne!(selection.selected, Some(base_record));
    let gated = request(
        json!({"kind": "gaussian_map", "scale": 20.0, "starts": 2}),
        256,
    );
    assert!(gated.selection.as_ref().unwrap().reference_gate);
    let report = run_selection(
        &bank,
        &base.fit.model,
        &base.population,
        &gated,
        order,
        Some(1),
    )
    .unwrap();
    let selection = &report.selection;
    let gate = selection.reference_gate.as_ref().unwrap();
    assert!(!gate.passed, "{gate:?}");
    let (b, r, m) = (
        gate.base_score.unwrap(),
        gate.reference_score.unwrap(),
        gate.margin.unwrap(),
    );
    assert!(r >= b - m, "{r} vs {b} - {m}");
    assert_eq!(selection.selected, Some(base_record));
    assert!(selection.near_equivalent.is_empty());
    // On the signal bank the reference beats the base and the gate passes.
    let report = run_selection(
        &signal(&two_axis_bank()),
        &base.fit.model,
        &base.population,
        &request(gaussian(), 256),
        order,
        Some(1),
    )
    .unwrap();
    assert!(report.selection.reference_gate.as_ref().unwrap().passed);
}
