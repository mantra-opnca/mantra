//! Issue #293: a simulation of an inferred occasion process draws each subject's segmentation from
//! its own prior over the segmentations the request admits on its design. Over many replicates the
//! drawn counts follow that prior (renormalized over the counts a subject admits), `K = 0` and
//! `K = Kmax` are both reached, and the draws are bitwise invariant to threads.

use mantra_engine::segmentation::SegmentationRequest;
use mantra_engine::simulate::simulate_population_segmented_stochastic;
use mantra_engine::SimulationConfig;
use mantra_model::RuntimePolicy;

const MODEL: &[u8] =
    include_bytes!("../../../fixtures/one_compartment_oral_segmented_iov.model.json");
const EVENTS: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral_iov.events.json");
const REQUEST: &[u8] = include_bytes!(
    "../../../fixtures/one_compartment_oral_segmented_iov.segmentation-request.json"
);

#[test]
fn simulated_segmentations_follow_each_subject_s_prior_and_ignore_threads() {
    let plan = mantra_model::load_model_package(MODEL)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population = mantra_data::compile_event_document(
        &mantra_data::load_event_document(EVENTS).unwrap().document,
    )
    .unwrap();
    let request = SegmentationRequest::from_slice(REQUEST).unwrap();
    let replicates = 2000;
    let config = SimulationConfig {
        seed: 11,
        replicates,
        ..SimulationConfig::default()
    };
    let at = |threads: usize| {
        simulate_population_segmented_stochastic(
            &plan,
            &population,
            &request.support,
            &config,
            &RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            },
            "hash",
        )
        .unwrap()
    };
    let one = at(1);
    let four = at(4);
    // The provenance records the threads a run was given; nothing else moves with them.
    assert!(one.records == four.records, "records differ across threads");
    assert_eq!(one.segmentations, four.segmentations);
    assert_eq!(one.failures.len(), four.failures.len());
    // The fixture's law is [0.6, 0.3, 0.1]; subject-1 admits every count, subject-2 no two-cut
    // set (renormalized to [2/3, 1/3]), subject-3 no cut at all.
    let expected = [
        ("subject-1", vec![0.6, 0.3, 0.1]),
        ("subject-2", vec![2.0 / 3.0, 1.0 / 3.0, 0.0]),
        ("subject-3", vec![1.0, 0.0, 0.0]),
    ];
    for (subject, probabilities) in expected {
        let mut counts = [0usize; 3];
        for drawn in one.segmentations.iter().filter(|s| s.subject == subject) {
            counts[drawn.count] += 1;
        }
        for (k, &p) in probabilities.iter().enumerate() {
            let frequency = counts[k] as f64 / replicates as f64;
            // Four binomial standard errors.
            let bound = 4.0 * (p * (1.0 - p) / replicates as f64).sqrt() + 1e-12;
            assert!(
                (frequency - p).abs() <= bound,
                "{subject} K = {k}: {frequency} vs {p}"
            );
        }
    }
    assert!(one.segmentations.iter().any(|s| s.count == 0));
    assert!(one.segmentations.iter().any(|s| s.count == 2));
    assert!(one.failures.is_empty());
}
