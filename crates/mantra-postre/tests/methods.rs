//! Classical selection methods on the bank (issue #318, `docs/postre.md` section 7), on the bank
//! whose subject terms are exact quadratics carrying one covariate map (`CL` by weight):
//! recycled stepwise selection and the recycled group LASSO keep that group, their fits are what
//! closed forms and optimality conditions say they are, and their reports are the same at one
//! and eight threads.

mod support;

use mantra_postre::methods::{lasso, prepare, stepwise, Prepared};
use mantra_postre::objective::Recycled;
use mantra_postre::request::PostreRequest;
use serde_json::json;
use support::{base, signal, two_axis_bank};

fn request() -> PostreRequest {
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
        "stepwise": {},
        "lasso": {"fold_seed": 3, "lambdas": 12, "folds": 4}
    }))
    .unwrap()
}

fn prepare_on(threads: Option<usize>) -> (mantra_postre::SurfaceBank, Prepared) {
    let bank = signal(&two_axis_bank());
    let base = base();
    let prepared = prepare(
        &bank,
        &base.fit.model,
        &base.population,
        &request(),
        "stepwise",
        mantra_types::ReductionOrder::OrderedLeftFold,
        threads,
    )
    .unwrap();
    (bank, prepared)
}

#[test]
fn recycled_stepwise_keeps_the_declared_group_at_its_closed_form_fit() {
    let (_, prepared) = prepare_on(Some(1));
    let request = request();
    let report = stepwise(&prepared, request.stepwise.as_ref().unwrap(), Some(1)).unwrap();
    assert_eq!(
        report.selected_groups,
        vec!["CL_i~WT".to_string()],
        "{report:#?}"
    );
    assert_eq!(report.failed_fits, 0);
    let first = &report.steps[0];
    assert_eq!(first.phase, "forward");
    assert_eq!(first.chosen.as_deref(), Some("CL_i~WT:linear"));
    // Every subject term is `h/2 (z - m_i)^2` on the CL axis: the fit of `CL~WT` alone is the
    // least-squares slope of `m_i - anchor` on the column, and the decrease it buys is
    // `h (sum x r)^2 / sum x^2`, both in closed form.
    let dictionary = &prepared.dictionary;
    let wt = dictionary
        .groups
        .iter()
        .position(|g| g.id == "CL_i~WT")
        .unwrap();
    let x: Vec<f64> = dictionary.groups[wt].forms[0]
        .columns
        .iter()
        .map(|c| c[0])
        .collect();
    // `m_i - anchor` on the CL axis.
    let r: Vec<f64> = (0..x.len())
        .map(|i| support::BETA_WT * mantra_types::math::ln(support::covariates(i).0 / 70.0))
        .collect();
    let sxx: f64 = x.iter().map(|v| v * v).sum();
    let sxr: f64 = x.iter().zip(&r).map(|(a, b)| a * b).sum();
    let slope = sxr / sxx;
    let fit = report.fit.as_ref().unwrap();
    assert!(
        (fit.coefficients[0] - slope).abs() < 1e-4 * slope.abs().max(1.0),
        "{} vs {slope}",
        fit.coefficients[0]
    );
    let added = first
        .candidates
        .iter()
        .find(|c| c.change == "CL_i~WT:linear")
        .unwrap();
    let expected = 400.0 * sxr * sxr / sxx;
    assert!(
        (added.delta_ofv.unwrap() - expected).abs() < 1e-4 * expected,
        "{:?} vs {expected}",
        added.delta_ofv
    );
    assert!((added.threshold - 3.841_458_820_694_124).abs() < 1e-9);
    // The same report at eight threads.
    let (_, prepared8) = prepare_on(Some(8));
    let eight = stepwise(&prepared8, request.stepwise.as_ref().unwrap(), Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
}

#[test]
fn the_recycled_lasso_meets_its_optimality_conditions_and_keeps_the_declared_group() {
    let (bank, prepared) = prepare_on(Some(1));
    let request = request();
    let report = lasso(&bank, &prepared, request.lasso.as_ref().unwrap(), Some(1)).unwrap();
    assert!(report.failure.is_none(), "{:?}", report.failure);
    assert!(report.selected_groups.contains(&"CL_i~WT".to_string()));
    // At the largest penalty no group is in; at the smallest every one is.
    let first = report.path[0].point.as_ref().unwrap();
    assert!(first.active_groups.is_empty(), "{first:?}");
    // Each penalty's solution satisfies the group LASSO's conditions in standardized
    // coordinates: an inactive group's gradient within `lambda w_g`, an active one's equal to
    // `-lambda w_g gamma_g / |gamma_g|`.
    let full = prepared.dictionary.full();
    let recycled = Recycled::new(
        &prepared.dictionary,
        prepared.surfaces.as_ref().unwrap(),
        prepared.support.as_ref().unwrap(),
        &prepared.anchor,
        &full,
        prepared.order,
    );
    for entry in &report.path {
        let point = entry.point.as_ref().expect("every penalty has a fit");
        let at = recycled.evaluate(&point.coefficients).unwrap();
        for (k, unit) in report.units.iter().enumerate() {
            // Every group here has one column, so w_g = 1.
            let g = at.gradient[k] / unit;
            let gamma = point.coefficients[k] * unit;
            if gamma == 0.0 {
                assert!(
                    g.abs() <= entry.lambda * (1.0 + 1e-6),
                    "{k}: {g} > {}",
                    entry.lambda
                );
            } else {
                let residual = g + entry.lambda * gamma.signum();
                assert!(
                    residual.abs() <= 1e-5 * entry.lambda.max(1.0),
                    "{k} at {}: {residual}",
                    entry.lambda
                );
            }
        }
    }
    let (bank8, prepared8) = prepare_on(Some(8));
    let eight = lasso(&bank8, &prepared8, request.lasso.as_ref().unwrap(), Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&eight).unwrap()
    );
}
