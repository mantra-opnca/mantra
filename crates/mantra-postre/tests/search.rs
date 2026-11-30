//! The shared covariate search layer (`mantra-screening`'s `covariate_search`, issues #318 and
//! #365): one stepwise driver over two backends, the draw bank's recycled fits and exact
//! `LaplaceContinuous` refits. Each candidate's change in the objective on the bank is the exact
//! refit's within the importance estimand's distance from Laplace, and both end at one structure.

mod support;

use mantra_model::RuntimePolicy;
use mantra_postre::individual::build_individual_bank;
use mantra_postre::methods::prepare_individual;
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
use mantra_screening::covariate_search::direct::DirectFitter;
use mantra_screening::covariate_search::fitter::StructureFitter;
use mantra_screening::covariate_search::stepwise::{stepwise, StepwiseRequest};
use serde_json::json;
use support::base;

fn request() -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": 2000},
                 "seed": 318},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
            {"individual_parameter": "V_i", "covariate": "AGE", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 40.0}]}
        ]}
    }))
    .unwrap()
}

#[test]
fn one_stepwise_driver_runs_on_the_bank_and_on_exact_refits() {
    let base = base();
    let policy = RuntimePolicy::default();
    let bank = build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: &base.fit,
            population: &base.population,
            policy: &policy,
            parent: None,
        },
        &request(),
    )
    .unwrap();
    let prepared = prepare_individual(
        &bank,
        &base.fit.model,
        &base.population,
        &request(),
        "stepwise",
        mantra_types::ReductionOrder::OrderedLeftFold,
    )
    .unwrap();
    let direct = DirectFitter {
        base: &base.package,
        fit: &base.fit,
        population: &base.population,
        policy: &policy,
        dictionary: &prepared.dictionary,
    };
    assert_eq!(direct.objective_name(), "LaplaceContinuous");
    let settings: StepwiseRequest = serde_json::from_value(json!({})).unwrap();
    let on_bank = stepwise(&prepared, &settings, None).unwrap();
    let exact = stepwise(&direct, &settings, None).unwrap();
    assert!(on_bank.failure.is_none() && exact.failure.is_none());
    // The exact backend's base structure is the base fit.
    let base_structure = prepared.dictionary.forced_only();
    let refit = exact.fits[&base_structure].as_ref().unwrap();
    assert!(
        (refit.value - base.fit.objective).abs() < 1e-6,
        "{}",
        refit.value
    );
    // Each first-step candidate's change agrees between the backends.
    let first = |outcome: &mantra_screening::covariate_search::stepwise::StepwiseOutcome| {
        outcome.steps[0]
            .candidates
            .iter()
            .map(|c| (c.change.clone(), c.delta_ofv.unwrap()))
            .collect::<Vec<_>>()
    };
    let (recycled, refitted) = (first(&on_bank), first(&exact));
    assert_eq!(recycled.len(), 2);
    for ((change, a), (other, b)) in recycled.iter().zip(&refitted) {
        assert_eq!(change, other);
        eprintln!("{change}: bank {a:.4}, exact {b:.4}");
        assert!((a - b).abs() < 0.5, "{change}: {a} against {b}");
        assert!(
            *b >= -1e-6,
            "{change}: an added term cannot raise the exact optimum ({b})"
        );
    }
    assert_eq!(on_bank.current, exact.current);
    // A fit started from another structure's carries its coefficients.
    let with_wt = vec![1, 0];
    let from = exact.fits[&with_wt].as_ref().unwrap();
    let both = direct.fit(&[1, 1], Some((&with_wt, from)), 200).unwrap();
    assert!(both.value <= from.value + 1e-6);
    assert_eq!(both.coefficients.len(), 2);
}
