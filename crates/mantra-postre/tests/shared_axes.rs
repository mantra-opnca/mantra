//! Shared axes (issue #318, `docs/postre.md` section 5): a bank whose points also move
//! coordinates every subject shares (a fixed effect that is not a location axis, an Omega
//! entry), so every method on the bank re-estimates them beside the covariate effects. The
//! anchor is the base fit, the recycled fit of the base structure returns the base fit's shared
//! values, and a recycled fit's objective is the exact one at the same point.

mod support;

use mantra_model::{CoordinateTarget, RuntimePolicy};
use mantra_postre::bank::AxisKind;
use mantra_postre::methods::{fit_structure, prepare, Prepared};
use mantra_postre::objective::frozen_nuisance_at;
use mantra_postre::request::PostreRequest;
use serde_json::json;
use support::{base, build};

fn request() -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V"],
                 "shared": {"coordinates": {"kind": "named",
                                            "targets": [{"kind": "parameter", "id": "Ka"},
                                                        {"kind": "variance", "effect": "ETA_CL"}]}},
                 "design": {"kind": "sobol_covariance", "points_per_scramble": 64,
                            "scrambles": 3, "diagnostic_scrambles": 1, "inflation": 4.0},
                 "seed": 318},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]}
        ]}
    }))
    .unwrap()
}

fn prepared() -> (mantra_postre::SurfaceBank, Prepared) {
    let bank = build(&request(), None, None);
    let base = base();
    let prepared = prepare(
        &bank,
        &base.fit.model,
        &base.population,
        &request(),
        "stepwise",
        mantra_types::ReductionOrder::OrderedLeftFold,
        None,
    )
    .unwrap();
    (bank, prepared)
}

#[test]
fn a_bank_with_shared_axes_moves_them_and_reproduces_the_base_fit_at_its_anchor() {
    let (bank, prepared) = prepared();
    assert!(bank.checks.passed, "{:#?}", bank.checks);
    let kinds: Vec<AxisKind> = bank.axes.iter().map(|axis| axis.kind).collect();
    assert_eq!(
        kinds,
        [
            AxisKind::Location,
            AxisKind::Location,
            AxisKind::Shared,
            AxisKind::Shared
        ]
    );
    assert_eq!(bank.axes[3].chart, "log_cholesky_diagonal");
    assert_eq!(prepared.shared, vec![2, 3]);
    // The Omega coordinate is ln sd of ETA_CL at the base fit.
    let variance = base().fit.model.random_effects[0].covariance[0][0];
    assert!((bank.axes[3].base - 0.5 * mantra_types::math::ln(variance)).abs() < 1e-12);
    // The points move the shared axes as well.
    let spread = |a: usize| {
        let values: Vec<f64> = bank.points.iter().map(|p| p.coordinates[a]).collect();
        values.iter().cloned().fold(f64::MIN, f64::max)
            - values.iter().cloned().fold(f64::MAX, f64::min)
    };
    assert!(spread(2) > 0.0 && spread(3) > 0.0);
}

#[test]
fn the_recycled_fit_of_the_base_structure_returns_the_base_fits_shared_values() {
    let (_, prepared) = prepared();
    let none = vec![0];
    let start = prepared.start(&none, None, &none);
    let fit = fit_structure(&prepared.recycled(&none), &start, 200, Some(&prepared)).unwrap();
    let report = base().fit.uncertainty.as_ref().unwrap();
    let summary = &report.coordinate_matrix_summary;
    for value in &fit.shared {
        let k = summary
            .parameters
            .iter()
            .position(|label| *label == value.coordinate)
            .unwrap();
        let se = summary.covariance.as_ref().unwrap()[k][k].sqrt();
        eprintln!(
            "{}: base {} recycled {} (se {se})",
            value.coordinate, value.base, value.value
        );
        assert!(
            (value.value - value.base).abs() < 0.2 * se,
            "{}: {} against {} (se {se})",
            value.coordinate,
            value.value,
            value.base
        );
    }
}

#[test]
fn a_recycled_fit_with_shared_axes_is_the_exact_objective_at_its_point() {
    let (_, prepared) = prepared();
    let base = base();
    let none = vec![0];
    let with_wt = vec![1];
    let start = prepared.start(&none, None, &with_wt);
    let fit = fit_structure(&prepared.recycled(&with_wt), &start, 200, Some(&prepared)).unwrap();
    let shared: Vec<(CoordinateTarget, f64)> = fit
        .shared
        .iter()
        .map(|v| (v.target.clone().unwrap(), v.value))
        .collect();
    let (exact, _) = frozen_nuisance_at(
        &base.package,
        &base.fit,
        &base.population,
        &RuntimePolicy::default(),
        &prepared.dictionary,
        &with_wt,
        &fit.coefficients,
        &shared,
    )
    .unwrap();
    let exact = exact.unwrap();
    eprintln!(
        "beta {:?} shared {:?} recycled {} exact {exact}",
        fit.coefficients, fit.shared, fit.value
    );
    assert!(
        (fit.value - exact).abs() < 0.05,
        "{} against {exact}",
        fit.value
    );
    // Moving the shared axes is not a no-op: with them held, the exact objective differs.
    let (held, _) = frozen_nuisance_at(
        &base.package,
        &base.fit,
        &base.population,
        &RuntimePolicy::default(),
        &prepared.dictionary,
        &with_wt,
        &fit.coefficients,
        &[],
    )
    .unwrap();
    assert!((held.unwrap() - exact).abs() > 1e-6);
}

/// A shared axis is named once, and its limits are an axis's: each refusal names the coordinate.
#[test]
fn a_repeated_shared_axis_or_a_limit_on_another_coordinate_is_refused() {
    let refused = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut document = serde_json::to_value(request()).unwrap();
        edit(&mut document["bank"]["shared"]);
        let request: PostreRequest = serde_json::from_value(document).unwrap();
        let base = base();
        let inputs = mantra_postre::BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &base.population,
            policy: &RuntimePolicy::default(),
            parent: None,
        };
        mantra_postre::bank::build_bank(&inputs, &request)
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    let ka = json!({"kind": "parameter", "id": "Ka"});
    let message = refused(&|shared| shared["coordinates"]["targets"] = json!([ka, ka]));
    assert!(
        message.contains("shared axis Ka is named twice"),
        "{message}"
    );
    let elsewhere = json!([{"target": {"kind": "covariance_factor", "effects": ["ETA_V", "ETA_V"]},
                            "range": {"chart": [-1.0, 1.0]}}]);
    let message = refused(&|shared| shared["limits"] = elsewhere.clone());
    assert!(message.contains("which is not a shared axis"), "{message}");
}
