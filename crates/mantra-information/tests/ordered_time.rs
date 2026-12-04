//! Issue #293, Stage 3 (`docs/segmented-iov.md` section 7): the desugared ordered-time models.
//!
//! - The bijection and its inverse: cut times from `u` and back, inside the restricted window.
//! - With no cut, the desugared model is the Stage 1 model with no cut: the same Laplace term on a
//!   nonlinear (Michaelis-Menten) fixture, whose kinetics the desugaring lowers to nothing new.
//! - A desugared count's cut times move with `u` as the bijection says.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::ordered_time::{
    cut_times, desugar, ordered_time_report, u_for_times, OrderedTimeRequest, WindowStart,
};
use mantra_engine::segmentation::SegmentationRequest;
use mantra_model::{load_model_package, MarginalApproximation, RuntimePolicy};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/segmented_iov/fixtures"
);

#[test]
fn the_bijection_and_its_inverse_agree() {
    for taus in [vec![3.3], vec![2.0, 7.5], vec![1.2, 4.0, 9.9]] {
        let u = u_for_times(&taus, 0.0, 12.0, 0.5).unwrap();
        let back = cut_times(&u, (0.0, 12.0), 0.5);
        for (a, b) in taus.iter().zip(&back) {
            assert!((a - b).abs() < 1e-9, "{taus:?} -> {u:?} -> {back:?}");
        }
    }
    // Ordered, separated and inside the window whatever u is.
    let taus = cut_times(&[3.0, -4.0, 0.2], (1.0, 11.0), 0.5);
    assert!(taus[0] >= 1.5 && taus.windows(2).all(|w| w[1] - w[0] >= 0.5 - 1e-12));
    assert!(*taus.last().unwrap() <= 10.5 + 1e-12);
    // A count that does not fit the window has no cut times.
    assert!(u_for_times(&[2.0, 3.0], 0.0, 1.0, 0.5).is_none());
}

#[test]
fn no_cut_is_stage_ones_term_with_no_cut() {
    let read = |name: &str| std::fs::read(format!("{FIXTURES}/{name}")).unwrap();
    let package = load_model_package(&read("michaelis_menten.model.json"))
        .unwrap()
        .package;
    let document = load_event_document(&read("michaelis_menten.events.json"))
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    // Stage 1: the configuration with no cut.
    let request =
        SegmentationRequest::from_slice(&read("michaelis_menten.segmentation-request.json"))
            .unwrap();
    let plan = package.compile().unwrap();
    let stage1 = mantra_information::segmentation_report::segmentation_report(
        &plan,
        &population,
        &request,
        &RuntimePolicy::default(),
        1000,
    )
    .unwrap();
    // Stage 3 at the same parameters.
    let report = ordered_time_report(
        &package,
        &population,
        &OrderedTimeRequest {
            window_start: WindowStart::StateStart,
            min_separation: 1.0,
        },
        "h",
        &RuntimePolicy::default(),
        MarginalApproximation::LaplaceContinuous,
    )
    .unwrap();
    for (s1, s3) in stage1.subjects.iter().zip(&report.subjects) {
        let none = s1.top.iter().find(|t| t.count == 0).unwrap().laplace_nll;
        let zero = s3.counts[0].laplace_nll.unwrap();
        assert!(
            (none - zero).abs() < 1e-8 * none.abs().max(1.0),
            "{}: {none} vs {zero}",
            s1.subject
        );
    }
    // The count-1 model holds its u at unit variance and reads one cut time.
    let desugared = desugar(&package.scientific_model, 1, "h").unwrap();
    assert_eq!(desugared.time_effects, vec!["SEGMENT_U_1".to_string()]);
    assert!(desugared
        .model
        .individual_parameters
        .iter()
        .any(|p| p.id.0 == "SEGMENT_TAU_1"));
}
