//! The augmentation loop (issue #318, Gate 1): a bank whose design covers too little of where the
//! reference's subject locations go is extended there, keyed and append-only, until the reference
//! stays inside support or the declared rounds run out; every round is reported.

mod support;

use mantra_model::RuntimePolicy;
use mantra_postre::augment::select_with_augmentation;
use mantra_postre::request::PostreRequest;
use mantra_postre::{check_bank, BankInputs};
use serde_json::json;
use support::{base, build};

fn request(max_rounds: usize) -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        // A narrow design: the reference's locations leave it.
        "bank": {"axes": ["CL", "V"], "seed": 318,
                 "design": {"kind": "sobol_covariance", "points_per_scramble": 16, "scrambles": 2,
                            "diagnostic_scrambles": 1, "inflation": 0.5}},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
            {"individual_parameter": "V_i", "covariate": "AGE", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 40.0}]}
        ]},
        "reference": {"arm": {"kind": "gaussian_map", "scale": 1.0, "starts": 1}, "seed": 5,
                      "draws": 100},
        "selection": {"loss_tolerance": 2.0, "probability": 0.8, "folds": 4, "fold_seed": 9,
                      "cv_tolerance": 1.0, "fold_prior_scale": 0.5},
        "augmentation_loop": {"max_rounds": max_rounds, "points_per_round": 24, "margin": 0.25}
    }))
    .unwrap()
}

#[test]
fn the_bank_grows_where_the_reference_leaves_support() {
    let base = base();
    let policy = RuntimePolicy::default();
    let start = build(&request(2), Some(1), None);
    let inputs = BankInputs {
        package: &base.package,
        fit: &base.fit,
        population: &base.population,
        policy: &policy,
        parent: None,
    };
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let (report, bank) =
        select_with_augmentation(&inputs, start.clone(), &request(4), order, Some(1)).unwrap();
    assert!(
        !report.augmentation.is_empty(),
        "the narrow design was never left"
    );
    let first = &report.augmentation[0];
    assert!(first.support_exits > 0);
    assert_eq!(
        bank.points.len(),
        start.points.len() + 24 * report.augmentation.len()
    );
    assert_eq!(bank.points[..start.points.len()], start.points[..]);
    assert_eq!(
        report.bank_digest,
        report.augmentation.last().unwrap().bank_digest
    );
    // The extended bank checks out against its parent chain's first bank.
    assert!(check_bank(&bank, None, &policy).unwrap().passed);
    // Each round's exits are no more than the round before.
    let exits: Vec<usize> = report
        .augmentation
        .iter()
        .map(|r| r.support_exits)
        .collect();
    assert!(exits.windows(2).all(|w| w[1] <= w[0]), "{exits:?}");
    // The rounds take the reference back inside support: a quarter of the first round's exits
    // or fewer remain, and the selection ran on its draws.
    assert!(
        report.reference.support_exits * 4 <= first.support_exits,
        "{:?}",
        report.augmentation
    );
    assert!(!report.reference.draws.is_empty());
    // The same rounds, bank and report at 8 threads.
    let (eight, eight_bank) =
        select_with_augmentation(&inputs, start.clone(), &request(4), order, Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
    assert_eq!(bank.digest, eight_bank.digest);
    // Zero rounds declared: the narrow bank is refused by name, untouched.
    let refused = select_with_augmentation(&inputs, start.clone(), &request(0), order, Some(1));
    assert!(refused.unwrap_err().to_string().contains("no draws"));
}
