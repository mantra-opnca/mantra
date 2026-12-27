//! The exact refit (issue #318, `docs/postre.md` section 8), on the real bank of the simple
//! population (whose declared covariates the data do not depend on). Every structure the selection
//! names is written as a package and fitted twice under `LaplaceContinuous`, and the fits obey the
//! decomposition's ordering: the frozen-nuisance fit (Omega, Sigma and the non-axis parameters
//! held) ends no higher than where it started, and the refit, with those free, ends no higher than
//! the frozen fit, since the frozen fit is a constrained version of it.

mod support;

use mantra_model::RuntimePolicy;
use mantra_postre::refit::{frozen_held_ids, refit, RefitInputs};
use mantra_postre::request::PostreRequest;
use mantra_postre::select::run_selection;
use serde_json::json;
use support::{base, two_axis_bank};

#[test]
fn every_named_structure_is_refitted_and_the_fits_are_ordered() {
    let bank = two_axis_bank();
    let base = base();
    let request: PostreRequest = serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V"], "design": {"kind": "sobol_box", "points_per_scramble": 1,
                 "scrambles": 1, "diagnostic_scrambles": 0, "lower": [0, 0], "upper": [1, 1]},
                 "seed": 1},
        "surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
            {"individual_parameter": "V_i", "covariate": "AGE", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 40.0}]}
        ]},
        "reference": {"arm": {"kind": "gaussian_map", "scale": 0.5, "starts": 1}, "seed": 5,
                      "draws": 100},
        "selection": {"loss_tolerance": 2.0, "probability": 0.8, "folds": 4, "fold_seed": 9,
                      "cv_tolerance": 1.0, "fold_prior_scale": 0.5}
    }))
    .unwrap();
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let mut selection = run_selection(
        &bank,
        &base.fit.model,
        &base.population,
        &request,
        order,
        Some(1),
    )
    .unwrap();
    // The cap is tested on ties written in by hand: every structure holding no other role (the
    // fixture's data depend on no covariate, so its selection has few ties of its own).
    let roles = [
        selection.selection.selected,
        selection.selection.best_predictive,
        Some(selection.selection.full_reference),
    ];
    selection.selection.near_equivalent = (0..selection.selection.structures.len())
        .filter(|k| !roles.contains(&Some(*k)))
        .collect();
    let policy = RuntimePolicy::default();
    let report = refit(&RefitInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &base.population,
        policy: &policy,
        bank: &bank,
        selection: &selection,
        surface: request.surface.as_ref().unwrap(),
        refit: &Default::default(),
        threads: Some(1),
    })
    .unwrap();
    assert!(report
        .structures
        .iter()
        .any(|s| s.roles.iter().any(|r| r == "full_reference")));
    for structure in &report.structures {
        let frozen = &structure.frozen_fit;
        let full = &structure.refit;
        assert!(frozen.failure.is_none(), "{:?}", frozen.failure);
        assert!(full.failure.is_none(), "{:?}", full.failure);
        assert_eq!(frozen.objective_name, "FrozenNuisanceLaplaceContinuous");
        assert_eq!(full.objective_name, "LaplaceContinuous");
        let (start, frozen_end, refit_end) = (
            structure.frozen_objective_at_start.unwrap(),
            frozen.objective.unwrap(),
            full.objective.unwrap(),
        );
        assert!(
            frozen_end <= start + 1e-6,
            "{}: {frozen_end} > {start}",
            structure.label
        );
        assert!(
            refit_end <= frozen_end + 1e-6,
            "{}: {refit_end} > {frozen_end}",
            structure.label
        );
        // The frozen fit held Omega and Sigma: its nuisance values are the base fit's.
        let base_sigma = base
            .fit
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "SIGMA_ADD")
            .unwrap();
        let held_sigma = frozen
            .nuisance
            .iter()
            .find(|(id, _)| id == "SIGMA_ADD")
            .unwrap();
        assert_eq!(held_sigma.1, base_sigma.value);
    }
    // The near-equivalent structures holding no other role, refitted up to the default cap.
    let selection_roles = [
        selection.selection.selected,
        selection.selection.best_predictive,
        Some(selection.selection.full_reference),
    ];
    let others = selection
        .selection
        .near_equivalent
        .iter()
        .filter(|k| !selection_roles.contains(&Some(**k)))
        .count();
    assert!(others > 0, "a tie to cap");
    assert_eq!(report.near_equivalent.found, others);
    assert_eq!(report.near_equivalent.refitted, others.min(8));
    // With the cap at zero no structure is fitted for being near-equivalent alone, and the count
    // found is still reported.
    let capped = refit(&RefitInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &base.population,
        policy: &policy,
        bank: &bank,
        selection: &selection,
        surface: request.surface.as_ref().unwrap(),
        refit: &serde_json::from_value(json!({"max_near_equivalent": 0})).unwrap(),
        threads: Some(1),
    })
    .unwrap();
    assert_eq!(capped.near_equivalent.found, others);
    assert_eq!(capped.near_equivalent.refitted, 0);
    assert_eq!(
        capped.near_equivalent.could_reverse_not_refitted,
        capped.near_equivalent.could_reverse
    );
    assert!(
        report.near_equivalent.could_reverse_not_refitted <= report.near_equivalent.could_reverse
    );
    assert!(capped
        .structures
        .iter()
        .all(|s| s.roles.iter().any(|r| r != "near_equivalent")));
    assert_eq!(
        capped.structures.len(),
        report.structures.len() - report.near_equivalent.refitted
    );
    let held = frozen_held_ids(&base.fit, &bank, &["SCR1_1".into()]);
    assert!(held.iter().any(|id| id.0 == "Ka"));
    assert!(!held.iter().any(|id| id.0 == "CL" || id.0 == "SCR1_1"));
}
