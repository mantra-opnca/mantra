//! Issue #304 (NPAG): each subject's likelihood at each support point. Every entry is the
//! subject's own observation term at the point, to the bit; a point whose evaluation fails is
//! recorded with the first failing subject and never read; the matrix is the same bits at 1, 2
//! and 8 threads; and the initial grid is a nested Sobol' prefix inside its box.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::observation_nll_at_eta;
use mantra_engine::support_likelihood::{sobol_grid, support_log_likelihoods, SupportBox};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::json;

const LMM: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/design_information/fixtures/lmm.model.json"
);

/// The linear-Gaussian model: `y = (A + eta_A) + (B + eta_B) t`, the intercept an initial amount.
fn plan() -> ExecutableModelPlan {
    load_model_package(&std::fs::read(LMM).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0;
    for (i, shift) in [0.3, -0.8, 1.1].iter().enumerate() {
        for t in [0.5, 1.0, 2.0, 4.0] {
            records.push(json!({"subject": format!("s{i}"), "time": t, "order": null,
                "source_row": row, "kind": "observation", "value": 10.0 + shift + 0.5 * t}));
            row += 1;
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn points() -> Vec<Vec<f64>> {
    vec![
        vec![0.0, 0.0],
        vec![1.0, -0.1],
        // The intercept 10 - 30 is a negative initial amount: no prediction.
        vec![-30.0, 0.0],
        vec![-0.5, 0.2],
    ]
}

#[test]
fn every_entry_is_the_subjects_observation_term_and_a_failed_point_is_named() {
    let plan = plan();
    let population = population();
    let solver = GenericOdeSolverPolicy::default();
    let matrix = support_log_likelihoods(&plan, &population, &points(), solver).unwrap();
    assert_eq!((matrix.subjects(), matrix.points()), (3, 4));
    for (i, subject) in population.subjects.iter().enumerate() {
        for (k, eta) in points().iter().enumerate() {
            if k == 2 {
                continue;
            }
            let expected = -observation_nll_at_eta(&plan, subject, eta, solver).unwrap();
            assert_eq!(
                matrix.log_psi[i][k].to_bits(),
                expected.to_bits(),
                "{i} {k}"
            );
        }
    }
    let failed = matrix.failed[2].as_ref().unwrap();
    assert_eq!(failed.subject, "s0");
    assert!(matrix.log_psi.iter().all(|row| row[2].is_nan()));
    assert!(matrix
        .failed
        .iter()
        .enumerate()
        .all(|(k, f)| f.is_some() == (k == 2)));
    // A point of the wrong dimension is refused.
    assert!(support_log_likelihoods(&plan, &population, &[vec![0.0]], solver).is_err());
}

#[test]
fn the_matrix_is_the_same_bits_at_every_thread_count() {
    let plan = plan();
    let population = population();
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            let matrix = support_log_likelihoods(
                &plan,
                &population,
                &points(),
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            let bits: Vec<u64> = matrix
                .log_psi
                .iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect();
            (bits, matrix.failed)
        })
        .unwrap()
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
}

#[test]
fn the_initial_grid_is_a_nested_sobol_prefix_inside_its_box() {
    let region = SupportBox {
        lower: vec![-2.0, 0.5],
        upper: vec![1.0, 3.0],
    };
    region.validate(2).unwrap();
    let small = sobol_grid(&region, 64, 304).unwrap();
    let large = sobol_grid(&region, 256, 304).unwrap();
    assert_eq!(small, large[..64]);
    assert!(large.iter().all(|p| region.contains(p)));
    // Every quarter of each interval is reached by a low-discrepancy prefix.
    for d in 0..2 {
        let width = region.upper[d] - region.lower[d];
        for quarter in 0..4 {
            let lo = region.lower[d] + quarter as f64 * width / 4.0;
            let count = large
                .iter()
                .filter(|p| p[d] >= lo && p[d] < lo + width / 4.0)
                .count();
            assert_eq!(count, 64, "effect {d}, quarter {quarter}");
        }
    }
    assert_ne!(small, sobol_grid(&region, 64, 305).unwrap());
    assert!(SupportBox {
        lower: vec![0.0],
        upper: vec![0.0]
    }
    .validate(1)
    .is_err());
    assert!(region.validate(3).is_err());
    let wide = SupportBox {
        lower: vec![0.0; 21],
        upper: vec![1.0; 21],
    };
    assert!(sobol_grid(&wide, 4, 1).is_err());
}
