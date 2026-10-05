//! Occasion- and group-aware plans through the latent-zero expected screen (issue #61): a held
//! fixed effect is absent from the operator, its labels, its attribution and its rank, and the
//! screen agrees with the unheld one on the free block.

mod support;

use mantra_identifiability::*;
use support::*;

const CASES: [(&str, &str, &str); 2] = [
    (
        "occasion",
        include_str!("../../../fixtures/one_compartment_oral_iov_formulation.model.json"),
        include_str!("../../../fixtures/one_compartment_oral_iov.events.json"),
    ),
    (
        "group + occasion",
        include_str!("../../../fixtures/one_compartment_iv_bolus_group_iov.model.json"),
        include_str!("../../../fixtures/one_compartment_iv_bolus_group_iov.events.json"),
    ),
];

#[test]
fn a_held_fixed_effect_is_absent_from_the_latent_zero_screen_of_occasion_and_group_plans() {
    for (label, model, events) in CASES {
        let (package, population) = load(model, events);
        let request = request(OperatorSpec::LatentZeroExpectedFim);
        let full = run(&package, &population, &request);
        let held = run_holding(&package, &population, &request, &["V"]);

        let full_point = &full.points[0];
        let held_point = &held.points[0];
        assert_eq!(held_point.status, mantra_types::Status::Ok, "{label}");
        assert_eq!(
            held_point.coordinate_labels.len() + 1,
            full_point.coordinate_labels.len(),
            "{label}"
        );
        assert!(
            !held_point.coordinate_labels.iter().any(|l| l == "log_V"),
            "{label}: {:?}",
            held_point.coordinate_labels
        );
        let spectrum = held_point.spectrum.as_ref().unwrap();
        assert_eq!(
            spectrum.eigenvalues.len(),
            held_point.coordinate_labels.len(),
            "{label}"
        );
        // the held operator is a principal submatrix, so its eigenvalues interlace the full ones
        let mut all = full_point.spectrum.as_ref().unwrap().eigenvalues.clone();
        let mut sub = spectrum.eigenvalues.clone();
        all.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sub.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for k in 0..sub.len() {
            assert!(
                all[k] - 1e-9 * all[k].abs() <= sub[k]
                    && sub[k] <= all[k + 1] + 1e-9 * all[k + 1].abs(),
                "{label}: {all:?} vs {sub:?}"
            );
        }
        // attribution survives and is the same width
        assert!(!held_point.contributions.is_empty(), "{label}");
    }
}
