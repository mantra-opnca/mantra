//! Issue #98: a parameter relation's dependents in the uncertainty report.
//!
//! A dependent owns no coordinate but is a reported parameter: it is tagged with its relation, its
//! natural value is the relation's, and its row of the coordinate-to-natural Jacobian, which the
//! delta method reads, is the chain rule through the relation. The row is checked against central
//! differences of the reported natural values over the coordinates (a row left at zero, or one
//! missing the auxiliary's column, fails), for an ordering, a vector factor and a chain; and the
//! natural values return the coordinates they came from.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::geometric_uncertainty::{
    ExperimentalMetricKind, ParameterDerivation, PopulationMetricField,
};
use mantra_model::parameter_relations::RelationKind;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

const MODEL: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");
const EVENTS: &str = include_str!("../../../fixtures/one_compartment_oral.events.json");

fn parameter(id: &str, value: f64, unit: &str, domain: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": "structural"})
}

/// `Ka` above `KA_MID` above `KA_REF` (two ratio gaps), and `[CL, V] = F [CL_REF, V_REF]`.
fn related() -> (ExecutableModelPlan, SegmentedPopulation) {
    let mut document: Value = serde_json::from_str(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().extend([
        parameter("KA_MID", 0.8, "1/h", "positive"),
        parameter("KA_REF", 0.5, "1/h", "positive"),
        parameter("D_TOP", 0.5, "1", "positive"),
        parameter("D_LOW", 0.6, "1", "nonnegative"),
        parameter("CL_REF", 2.0, "L/h", "positive"),
        parameter("V_REF", 10.0, "L", "positive"),
        parameter("F", 2.0, "1", "positive"),
    ]);
    model["parameter_relations"] = json!([
        {"id": "TOP", "kind": "gt", "dependent": ["Ka"], "source": ["KA_MID"],
         "auxiliary": "D_TOP", "form": "ratio"},
        {"id": "LOW", "kind": "ge", "dependent": ["KA_MID"], "source": ["KA_REF"],
         "auxiliary": "D_LOW", "form": "ratio"},
        {"id": "SCALE", "kind": "factor", "dependent": ["CL", "V"],
         "source": ["CL_REF", "V_REF"], "auxiliary": "F"}
    ]);
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population =
        compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap();
    (plan, population)
}

#[test]
fn a_dependent_is_reported_with_its_relation_and_chained_jacobian_row() {
    let (plan, population) = related();
    let policy = RuntimePolicy::default();
    let field = PopulationMetricField::new(
        &plan,
        &population,
        &policy,
        ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        0.0,
    )
    .unwrap();
    let descriptors = field.natural_parameter_descriptors().unwrap();
    let derivation = |id: &str| {
        descriptors
            .iter()
            .find(|d| d.parameter == id)
            .unwrap_or_else(|| panic!("{id} is reported"))
            .derivation
            .clone()
    };
    assert_eq!(
        derivation("Ka"),
        ParameterDerivation::Derived {
            relation: "TOP".into(),
            relation_kind: RelationKind::Gt,
            source_parameter: "KA_MID".into(),
            auxiliary_parameter: "D_TOP".into(),
        }
    );
    assert!(matches!(
        derivation("KA_MID"),
        ParameterDerivation::Derived { .. }
    ));
    assert!(matches!(
        derivation("V"),
        ParameterDerivation::Derived { .. }
    ));
    assert_eq!(derivation("KA_REF"), ParameterDerivation::Independent);
    assert_eq!(derivation("F"), ParameterDerivation::Independent);

    let start = field.coordinates().unwrap();
    // CL_REF, V_REF, KA_REF, D_TOP, D_LOW, F: the dependents own no coordinate.
    assert_eq!(plan.fixed_parameter_ids.len(), 6);
    let moved: Vec<f64> = start
        .iter()
        .enumerate()
        .map(|(i, c)| c + 0.05 * mantra_types::math::sin(1.0 + i as f64))
        .collect();
    let point = field.parameter_point_at(&moved).unwrap();
    assert_eq!(point.natural_values.len(), descriptors.len());
    let index = |id: &str| descriptors.iter().position(|d| d.parameter == id).unwrap();
    let h = 1e-6;
    for dependent in ["Ka", "KA_MID", "CL", "V"] {
        let row = &point.natural_jacobian[index(dependent)];
        assert!(
            row.iter().any(|v| *v != 0.0),
            "{dependent}'s row is not empty"
        );
        for (c, &analytic) in row.iter().enumerate() {
            let mut plus = moved.clone();
            plus[c] += h;
            let mut minus = moved.clone();
            minus[c] -= h;
            let fd = (field.parameter_point_at(&plus).unwrap().natural_values[index(dependent)]
                - field.parameter_point_at(&minus).unwrap().natural_values[index(dependent)])
                / (2.0 * h);
            assert!(
                (analytic - fd).abs() <= 1e-6 * fd.abs().max(1.0),
                "{dependent}, coordinate {c}: {analytic} vs {fd}"
            );
        }
    }
    // The natural values satisfy the relations at the moved point.
    let value = |id: &str| point.natural_values[index(id)];
    assert!((value("Ka") - value("KA_MID") * (1.0 + value("D_TOP"))).abs() < 1e-12);
    assert!((value("V") - value("V_REF") * value("F")).abs() < 1e-12);
    let back = field
        .coordinates_from_natural_values(&point.natural_values)
        .unwrap();
    assert_eq!(back.len(), moved.len());
    for (a, b) in back.iter().zip(&moved) {
        assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0), "{a} vs {b}");
    }
}

/// An occasion-level report lists a dependent after every coordinate's entry, with its relation
/// and its chained row; its square block is the coordinates' alone.
#[test]
fn an_occasion_report_appends_the_dependents_with_their_rows() {
    use mantra_fit::geometric_uncertainty_occasion::{
        OccasionExperimentalMetricKind, OccasionMetricField,
    };
    let mut document: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().extend([
        parameter("KA_REF", 0.8, "1/h", "positive"),
        parameter("D_KA", 0.5, "1", "positive"),
    ]);
    model["parameters"][2]["value"] = json!(1.2);
    model["parameter_relations"] = json!([{"id": "R", "kind": "gt", "dependent": ["Ka"],
        "source": ["KA_REF"], "auxiliary": "D_KA", "form": "ratio"}]);
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population = compile_event_document(
        &load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    let policy = RuntimePolicy::default();
    let field = OccasionMetricField::new(
        &plan,
        &population,
        &policy,
        OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
        1e-4,
        0.0,
    )
    .unwrap();
    let descriptors = field.natural_parameter_descriptors().unwrap();
    let last = descriptors.last().unwrap();
    assert_eq!(last.parameter, "Ka");
    assert!(matches!(
        last.derivation,
        Some(ParameterDerivation::Derived { .. })
    ));
    assert!(descriptors[..descriptors.len() - 1]
        .iter()
        .all(|d| d.derivation.is_none()));
    let start = field.coordinates().unwrap();
    let point = field.parameter_point_at(&start).unwrap();
    assert_eq!(point.natural_values.len(), start.len() + 1);
    let row = point.natural_jacobian.last().unwrap();
    let h = 1e-6;
    for (c, &analytic) in row.iter().enumerate() {
        let mut plus = start.clone();
        plus[c] += h;
        let mut minus = start.clone();
        minus[c] -= h;
        let fd = (field
            .parameter_point_at(&plus)
            .unwrap()
            .natural_values
            .last()
            .unwrap()
            - field
                .parameter_point_at(&minus)
                .unwrap()
                .natural_values
                .last()
                .unwrap())
            / (2.0 * h);
        assert!(
            (analytic - fd).abs() <= 1e-6 * fd.abs().max(1.0),
            "coordinate {c}: {analytic} vs {fd}"
        );
    }
    let back = field
        .coordinates_from_natural_values(&point.natural_values)
        .unwrap();
    for (a, b) in back.iter().zip(&start) {
        assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0));
    }
}

/// A relation between effects (issue #98): the dependent variance is reported at its declared
/// value `s Omega_CL`, tagged with its relation, and its row (the source cell's scaled, plus the
/// auxiliary's column) matches differences of the reported values.
#[test]
fn an_effect_relation_reports_the_declared_dependent_variance() {
    let mut document: Value = serde_json::from_str(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    model["random_effects"][0]["covariance"] =
        json!([[0.09, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.09 * 1.8]]);
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(parameter("F", 1.8, "1", "positive"));
    model["parameter_relations"] = json!([{"id": "R", "kind": "factor", "dependent": ["ETA_KA"],
        "source": ["ETA_CL"], "block": "IIV", "auxiliary": "F", "form": "variance"}]);
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population =
        compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap();
    let policy = RuntimePolicy::default();
    let field = PopulationMetricField::new(
        &plan,
        &population,
        &policy,
        ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        0.0,
    )
    .unwrap();
    let descriptors = field.natural_parameter_descriptors().unwrap();
    let index = descriptors
        .iter()
        .position(|d| d.parameter == "omega_variance[ETA_KA]")
        .unwrap();
    assert!(matches!(
        descriptors[index].derivation,
        ParameterDerivation::Derived { .. }
    ));
    let start = field.coordinates().unwrap();
    let point = field.parameter_point_at(&start).unwrap();
    assert!((point.natural_values[index] - 0.09 * 1.8).abs() < 1e-12);
    let h = 1e-6;
    for (c, &analytic) in point.natural_jacobian[index].iter().enumerate() {
        let mut plus = start.clone();
        plus[c] += h;
        let mut minus = start.clone();
        minus[c] -= h;
        let fd = (field.parameter_point_at(&plus).unwrap().natural_values[index]
            - field.parameter_point_at(&minus).unwrap().natural_values[index])
            / (2.0 * h);
        assert!(
            (analytic - fd).abs() <= 1e-6 * fd.abs().max(1.0),
            "coordinate {c}: {analytic} vs {fd}"
        );
    }
}

/// Issues #98, #190: a `nonnegative` gap on the square chart whose optimum is its boundary.
/// `CL ge CL_LOW` with `CL_LOW` held at 4.5, above the untied optimum (about 4.03), so the fit's
/// optimum is `D = 0`. On `D = u^2` the expected information along `u` vanishes at the boundary
/// with the gradient, so before the chart's curvature joined the metric (`add_boundary_curvature`)
/// `Rtr` crept toward `u = 0` without ever passing its gradient test; it must converge there.
#[test]
fn a_square_chart_gap_converges_at_its_boundary() {
    use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
    use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
    use mantra_types::SemanticId;
    let mut document: Value = serde_json::from_str(include_str!(
        "../../../validation/basic/fixtures/simple_initial.model.json"
    ))
    .unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"][0]["value"] = json!(4.5 * 1.1);
    model["parameters"].as_array_mut().unwrap().extend([
        parameter("CL_LOW", 4.5, "L/h", "positive"),
        parameter("D", 0.1, "1", "nonnegative"),
    ]);
    model["parameter_relations"] = json!([{"id": "R", "kind": "ge", "dependent": ["CL"],
        "source": ["CL_LOW"], "auxiliary": "D", "form": "ratio"}]);
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
        id: SemanticId("CL_LOW".into()),
    }]);
    let held = resolve_held_parameters(&plan.model, &request).unwrap();
    let plan = plan.with_held_parameters(&held).unwrap();
    let population = compile_event_document(
        &load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    let config = FitConfig {
        max_iterations: 100,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let value = |id: &str| {
        fit.model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    assert!(fit.converged, "{} iterations", fit.iterations.len());
    assert!(value("D") < 1e-10, "D = {}", value("D"));
    assert!((value("CL") - 4.5).abs() < 1e-8);
}
