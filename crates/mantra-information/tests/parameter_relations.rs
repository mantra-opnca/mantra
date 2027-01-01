//! Issue #98: a theta relation is the model it lowers to.
//!
//! A model declaring a parameter relation is compared with the same model written by hand, its
//! dependent replaced by the relation's expression of the source and auxiliary: the population
//! objective, the exact Laplace gradient and its Hessian agree bit for bit, over every kind and
//! domain form, a vector factor, and a chain of relations. A naive lowering that kept the dependent
//! as its own coordinate would add a coordinate and fail every comparison.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::evaluate_population;
use mantra_information::kind_support::{served_kinds, EvaluationPoint};
use mantra_information::{
    information_decomposition, population_laplace_nll_implicit_function_theorem_closure,
    population_observed_hessian, subject_score_outer_product,
};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SemanticId;
use serde_json::{json, Value};

const MODEL: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");
const EVENTS: &str = include_str!("../../../fixtures/one_compartment_oral.events.json");

fn population() -> SegmentedPopulation {
    compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap()
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn parameter(id: &str, value: f64, unit: &str, domain: Value) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": "structural"})
}

/// The fixture with `Ka` read as `fixed(KA_DEP)`, the parameters `extra` added after the
/// fixture's own, and `relations` declared.
fn with_relation(extra: &[Value], relations: Value, ka_reads: Value) -> Value {
    let mut document: Value = serde_json::from_str(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["id"] != "Ka");
    parameters.extend(extra.iter().cloned());
    model["individual_parameters"][2]["expression"]["args"][0] = ka_reads;
    if !relations.as_array().unwrap().is_empty() {
        model["parameter_relations"] = relations;
    }
    document
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn assert_same_model(related: &Value, by_hand: &Value) {
    let related = compile(related);
    let by_hand = compile(by_hand);
    assert_eq!(related.fixed_parameter_ids, by_hand.fixed_parameter_ids);
    let population = population();
    let objective = |plan: &ExecutableModelPlan| {
        evaluate_population(plan, &population, &policy())
            .unwrap()
            .objective
            .unwrap()
    };
    assert_eq!(objective(&related).to_bits(), objective(&by_hand).to_bits());
    let (gradient_r, hessian_r) =
        population_laplace_nll_implicit_function_theorem_closure(&related, &population, &policy())
            .unwrap();
    let (gradient_h, hessian_h) =
        population_laplace_nll_implicit_function_theorem_closure(&by_hand, &population, &policy())
            .unwrap();
    assert_eq!(
        gradient_r.gradient.parameters,
        gradient_h.gradient.parameters
    );
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&gradient_r.gradient.values),
        bits(&gradient_h.gradient.values)
    );
    assert_eq!(
        serde_json::to_value(&hessian_r.information.values).unwrap(),
        serde_json::to_value(&hessian_h.information.values).unwrap()
    );
}

fn one_plus(x: Value) -> Value {
    json!({"op": "add", "args": [{"op": "constant", "value": 1.0}, x]})
}

#[test]
fn a_ratio_ordering_is_the_model_it_lowers_to() {
    // Ka = KA_REF (1 + D) with KA_REF = 0.8, D = 0.5: 1.2, the fixture's own value.
    let extra = [
        parameter("KA_DEP", 1.2, "1/h", json!("positive")),
        parameter("KA_REF", 0.8, "1/h", json!("positive")),
        parameter("D_KA", 0.5, "1", json!("positive")),
    ];
    for (kind, gap) in [("gt", "positive"), ("ge", "nonnegative")] {
        let mut extra = extra.clone();
        extra[2]["domain"] = json!(gap);
        let related = with_relation(
            &extra,
            json!([{"id": "R", "kind": kind, "dependent": ["KA_DEP"], "source": ["KA_REF"],
                    "auxiliary": "D_KA", "form": "ratio"}]),
            fixed("KA_DEP"),
        );
        let by_hand = with_relation(
            &extra[1..],
            json!([]),
            json!({"op": "multiply", "args": [fixed("KA_REF"), one_plus(fixed("D_KA"))]}),
        );
        assert_same_model(&related, &by_hand);
    }
}

#[test]
fn a_downward_ratio_and_a_difference_are_the_models_they_lower_to() {
    let lt = with_relation(
        &[
            parameter("KA_DEP", 1.2, "1/h", json!("positive")),
            parameter("KA_REF", 1.8, "1/h", json!("positive")),
            parameter("D_KA", 0.5, "1", json!("positive")),
        ],
        json!([{"id": "R", "kind": "lt", "dependent": ["KA_DEP"], "source": ["KA_REF"],
                "auxiliary": "D_KA", "form": "ratio"}]),
        fixed("KA_DEP"),
    );
    let lt_by_hand = with_relation(
        &[
            parameter("KA_REF", 1.8, "1/h", json!("positive")),
            parameter("D_KA", 0.5, "1", json!("positive")),
        ],
        json!([]),
        json!({"op": "divide", "numerator": fixed("KA_REF"), "denominator": one_plus(fixed("D_KA"))}),
    );
    assert_same_model(&lt, &lt_by_hand);
    let gt = with_relation(
        &[
            parameter("KA_DEP", 1.2, "1/h", json!("positive")),
            parameter("KA_REF", 0.9, "1/h", json!("positive")),
            parameter("D_KA", 0.3, "1/h", json!("positive")),
        ],
        json!([{"id": "R", "kind": "gt", "dependent": ["KA_DEP"], "source": ["KA_REF"],
                "auxiliary": "D_KA", "form": "difference"}]),
        fixed("KA_DEP"),
    );
    let gt_by_hand = with_relation(
        &[
            parameter("KA_REF", 0.9, "1/h", json!("positive")),
            parameter("D_KA", 0.3, "1/h", json!("positive")),
        ],
        json!([]),
        json!({"op": "add", "args": [fixed("KA_REF"), fixed("D_KA")]}),
    );
    assert_same_model(&gt, &gt_by_hand);
}

#[test]
fn a_chain_of_relations_lowers_from_its_root() {
    // KA_REF < KA_MID < KA_DEP, each by its own ratio gap.
    let related = with_relation(
        &[
            parameter("KA_DEP", 1.2, "1/h", json!("positive")),
            parameter("KA_MID", 0.8, "1/h", json!("positive")),
            parameter("KA_REF", 0.5, "1/h", json!("positive")),
            parameter("D_TOP", 0.5, "1", json!("positive")),
            parameter("D_LOW", 0.6, "1", json!("positive")),
        ],
        // Declared top first: the order of declaration does not matter.
        json!([
            {"id": "TOP", "kind": "gt", "dependent": ["KA_DEP"], "source": ["KA_MID"],
             "auxiliary": "D_TOP", "form": "ratio"},
            {"id": "LOW", "kind": "gt", "dependent": ["KA_MID"], "source": ["KA_REF"],
             "auxiliary": "D_LOW", "form": "ratio"}
        ]),
        fixed("KA_DEP"),
    );
    let mid = json!({"op": "multiply", "args": [fixed("KA_REF"), one_plus(fixed("D_LOW"))]});
    let by_hand = with_relation(
        &[
            parameter("KA_REF", 0.5, "1/h", json!("positive")),
            parameter("D_TOP", 0.5, "1", json!("positive")),
            parameter("D_LOW", 0.6, "1", json!("positive")),
        ],
        json!([]),
        json!({"op": "multiply", "args": [mid, one_plus(fixed("D_TOP"))]}),
    );
    assert_same_model(&related, &by_hand);
}

#[test]
fn a_vector_factor_shares_one_coordinate() {
    // [CL, V] = F [CL_REF, V_REF]: one factor for two dependents.
    let mut document: Value = serde_json::from_str(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().extend([
        parameter("CL_REF", 2.0, "L/h", json!("positive")),
        parameter("V_REF", 10.0, "L", json!("positive")),
        parameter("F", 2.0, "1", json!("positive")),
    ]);
    model["parameter_relations"] = json!([{"id": "SCALE", "kind": "factor",
        "dependent": ["CL", "V"], "source": ["CL_REF", "V_REF"], "auxiliary": "F"}]);
    let related = document.clone();
    let model = &mut document["scientific_model"];
    model.as_object_mut().unwrap().remove("parameter_relations");
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "CL" && p["id"] != "V");
    for (index, source) in [(0, "CL_REF"), (1, "V_REF")] {
        model["individual_parameters"][index]["expression"]["args"][0] =
            json!({"op": "multiply", "args": [fixed(source), fixed("F")]});
    }
    let plan = compile(&related);
    assert_eq!(
        plan.fixed_parameter_ids
            .iter()
            .map(|id| id.0.as_str())
            .collect::<Vec<_>>(),
        ["Ka", "CL_REF", "V_REF", "F"]
    );
    assert_same_model(&related, &document);
}

// ---- Relations between residual parameters (issue #98) ------------------------------------------
//
// A residual relation is not lowered: its dependent keeps its slot and owns no coordinate, and every
// engine site folds what it computed with respect to the slot onto the relation's source and
// auxiliary. No model written by hand shares a scale between two endpoints, so the oracle is the
// population objective itself: the exact closure's gradient over the free coordinates against
// central differences of `evaluate_population` through the coordinate mutators (which write the
// dependents), and its Hessian against central differences of that gradient (the fold's curvature
// term, `lambda'' g_B`, is what a linear fold would miss). A fold that left the dependent's
// derivative on its own slot, or dropped it, moves the source's and auxiliary's entries.

/// The oral fixture with a second endpoint `DV2` on the same prediction, its own additive scale
/// `SIGMA_ADD2`, every observation repeated for it, `extra` parameters and `relations`.
fn two_endpoints(extra: &[Value], relations: Value) -> (ExecutableModelPlan, SegmentedPopulation) {
    let mut document: Value = serde_json::from_str(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    let mut sigma2 = json!({"id": "SIGMA_ADD2", "value": 0.08, "unit": {"symbol": "mg/L"},
        "domain": "nonnegative", "role": "residual"});
    for parameter in extra {
        if parameter["id"] == "SIGMA_ADD2" {
            sigma2 = parameter.clone();
        }
    }
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.push(sigma2);
    parameters.extend(extra.iter().filter(|p| p["id"] != "SIGMA_ADD2").cloned());
    model["endpoints"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "DV2", "component": "PK",
        "prediction": "central_concentration",
        "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD2"}}));
    if !relations.as_array().unwrap().is_empty() {
        model["parameter_relations"] = relations;
    }
    let plan = compile(&document);
    let mut events: Value = serde_json::from_str(EVENTS).unwrap();
    let mut records = Vec::new();
    let mut row = 1000;
    for record in events["records"].as_array().unwrap() {
        let mut first = record.clone();
        if record["kind"] == "dose" {
            records.push(first);
            continue;
        }
        first["endpoint"] = json!("DV");
        records.push(first);
        let mut second = record.clone();
        second["endpoint"] = json!("DV2");
        second["source_row"] = json!(row);
        row += 1;
        if let Some(value) = record["value"].as_f64() {
            second["value"] = json!(value * 1.07 + 0.03);
        }
        records.push(second);
    }
    events["records"] = json!(records);
    let population = compile_event_document(
        &load_event_document(&serde_json::to_vec(&events).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    (plan, population)
}

fn residual(id: &str, value: f64, unit: &str, domain: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": "residual"})
}

/// The plan at closure coordinates `[fixed; free residual; omega]`.
fn at_free(plan: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    use mantra_manifolds::CovarianceChart;
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    plan.with_free_fixed_coordinates(&theta[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&theta[p..p + r])
        .unwrap()
        .with_free_omega_coordinates(&theta[p + r..])
        .unwrap()
}

fn free_point(plan: &ExecutableModelPlan) -> Vec<f64> {
    use mantra_manifolds::CovarianceChart;
    let mut theta = plan.free_fixed_coordinates();
    theta.extend(plan.free_residual_log_coordinates());
    theta.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    theta
}

fn check_against_differences(plan: &ExecutableModelPlan, population: &SegmentedPopulation) {
    let theta = free_point(plan);
    let objective = |theta: &[f64]| {
        evaluate_population(&at_free(plan, theta), population, &policy())
            .unwrap()
            .objective
            .unwrap()
    };
    let gradient_at = |theta: &[f64]| {
        population_laplace_nll_implicit_function_theorem_closure(
            &at_free(plan, theta),
            population,
            &policy(),
        )
        .unwrap()
    };
    let (gradient, hessian) = gradient_at(&theta);
    assert_eq!(gradient.gradient.values.len(), theta.len());
    let labels = &gradient.gradient.parameters;
    let residual_start = plan.free_fixed_coordinates().len();
    let residual_end = residual_start + plan.free_residual_log_coordinates().len();
    for i in 0..theta.len() {
        let h = 1e-5;
        let mut plus = theta.clone();
        plus[i] += h;
        let mut minus = theta.clone();
        minus[i] -= h;
        let fd = (objective(&plus) - objective(&minus)) / (2.0 * h);
        let analytic = gradient.gradient.values[i];
        assert!(
            (analytic - fd).abs() <= 2e-5 * fd.abs().max(1.0),
            "gradient {}: {analytic} vs {fd}",
            labels[i]
        );
        if (residual_start..residual_end).contains(&i) {
            let column_plus = gradient_at(&plus).0.gradient.values;
            let column_minus = gradient_at(&minus).0.gradient.values;
            for j in residual_start..residual_end {
                let fd = (column_plus[j] - column_minus[j]) / (2.0 * h);
                let analytic = hessian.information.values[j][i];
                assert!(
                    (analytic - fd).abs() <= 1e-4 * fd.abs().max(1.0),
                    "hessian {} {}: {analytic} vs {fd}",
                    labels[j],
                    labels[i]
                );
            }
        }
    }
}

#[test]
fn a_residual_relation_folds_exactly_onto_its_source_and_auxiliary() {
    let cases = [
        (
            vec![residual("SIGMA_ADD2", 0.05, "mg/L", "nonnegative")],
            json!([{"id": "R", "kind": "same", "dependent": ["SIGMA_ADD2"], "source": ["SIGMA_ADD"]}]),
        ),
        (
            vec![
                residual("SIGMA_ADD2", 0.08, "mg/L", "nonnegative"),
                residual("F", 1.6, "1", "positive"),
            ],
            json!([{"id": "R", "kind": "factor", "dependent": ["SIGMA_ADD2"],
                    "source": ["SIGMA_ADD"], "auxiliary": "F"}]),
        ),
        (
            vec![
                residual("SIGMA_ADD2", 0.08, "mg/L", "nonnegative"),
                residual("D", 0.6, "1", "nonnegative"),
            ],
            json!([{"id": "R", "kind": "ge", "dependent": ["SIGMA_ADD2"],
                    "source": ["SIGMA_ADD"], "auxiliary": "D"}]),
        ),
        (
            vec![
                residual("SIGMA_ADD2", 0.04, "mg/L", "nonnegative"),
                residual("D", 0.25, "1", "positive"),
            ],
            json!([{"id": "R", "kind": "lt", "dependent": ["SIGMA_ADD2"],
                    "source": ["SIGMA_ADD"], "auxiliary": "D", "form": "ratio"}]),
        ),
    ];
    for (extra, relations) in cases {
        let (plan, population) = two_endpoints(&extra, relations.clone());
        // The dependent owns no coordinate; the auxiliary is one, after the endpoints' slots.
        let free = plan.free_residual_parameter_ids();
        assert!(!free.iter().any(|id| id.0 == "SIGMA_ADD2"), "{relations}");
        check_against_differences(&plan, &population);
    }
}

/// The expected-curvature closure (issue #222) folds a residual relation's dependent as the exact
/// closure does: its value is the engine's `LaplaceExpectedCurvatureContinuous` objective, its
/// gradient central differences of that objective, and its residual block central differences of
/// its gradient. A fold that left the dependent's local jet on its own slot, or dropped the
/// relation's curvature (`lambda''`, nonzero for `ge`), moves the source's and auxiliary's entries.
#[test]
fn the_expected_curvature_closure_folds_a_residual_relation_onto_its_source_and_auxiliary() {
    use mantra_engine::agq::evaluate_population_with_approximation;
    use mantra_information::expected_curvature_closure::population_expected_curvature_nll_closure_cached;
    use mantra_model::MarginalApproximation;
    const EC: MarginalApproximation = MarginalApproximation::LaplaceExpectedCurvatureContinuous;
    let cases = [
        (
            vec![
                residual("SIGMA_ADD2", 0.08, "mg/L", "nonnegative"),
                residual("F", 1.6, "1", "positive"),
            ],
            json!([{"id": "R", "kind": "factor", "dependent": ["SIGMA_ADD2"],
                    "source": ["SIGMA_ADD"], "auxiliary": "F"}]),
        ),
        (
            vec![
                residual("SIGMA_ADD2", 0.08, "mg/L", "nonnegative"),
                residual("D", 0.6, "1", "nonnegative"),
            ],
            json!([{"id": "R", "kind": "ge", "dependent": ["SIGMA_ADD2"],
                    "source": ["SIGMA_ADD"], "auxiliary": "D"}]),
        ),
    ];
    for (extra, relations) in cases {
        let (plan, mut population) = two_endpoints(&extra, relations.clone());
        // The expected curvature is declared for observed records only (it refuses a censored one
        // by name), so the fixture's censored records are left out.
        for subject in &mut population.subjects {
            subject.events.retain(|record| {
                !matches!(
                    record.event,
                    mantra_data::EventKind::CensoredObservation { .. }
                )
            });
        }
        let value = |theta: &[f64]| {
            evaluate_population_with_approximation(
                &at_free(&plan, theta),
                &population,
                &policy(),
                EC,
                None,
                None,
            )
            .unwrap()
            .objective
            .unwrap()
        };
        let closure_at = |theta: &[f64], with_hessian: bool| {
            population_expected_curvature_nll_closure_cached(
                &at_free(&plan, theta),
                &population,
                &policy(),
                None,
                with_hessian,
            )
            .unwrap()
        };
        let theta = free_point(&plan);
        let closure = closure_at(&theta, true);
        let engine = value(&theta);
        assert!(
            (closure.objective - engine).abs() <= 1e-9 * engine.abs().max(1.0),
            "{relations} value: closure {} vs engine {engine}",
            closure.objective
        );
        let gradient = &closure.gradient.gradient.values;
        let hessian = &closure.hessian.as_ref().unwrap().information.values;
        let labels = &closure.gradient.gradient.parameters;
        assert_eq!(gradient.len(), theta.len());
        // The dependent owns no coordinate; the source and the auxiliary each own one.
        assert!(
            !labels.iter().any(|l| l.contains("SIGMA_ADD2")),
            "{labels:?}"
        );
        let residual_start = plan.free_fixed_coordinates().len();
        let residual_end = residual_start + plan.free_residual_log_coordinates().len();
        // SIGMA_ADD, SIGMA_PROP and the auxiliary.
        assert_eq!(residual_end - residual_start, 3, "{labels:?}");
        let h = 1e-5;
        for i in 0..theta.len() {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[i] += h;
            minus[i] -= h;
            let fd = (value(&plus) - value(&minus)) / (2.0 * h);
            assert!(
                (gradient[i] - fd).abs() <= 2e-5 * fd.abs().max(1.0),
                "{relations} gradient {}: {} vs {fd}",
                labels[i],
                gradient[i]
            );
            if (residual_start..residual_end).contains(&i) {
                let column_plus = closure_at(&plus, false).gradient.gradient.values;
                let column_minus = closure_at(&minus, false).gradient.gradient.values;
                for j in residual_start..residual_end {
                    let fd = (column_plus[j] - column_minus[j]) / (2.0 * h);
                    assert!(
                        (hessian[j][i] - fd).abs() <= 1e-4 * fd.abs().max(1.0),
                        "{relations} hessian {} {}: {} vs {fd}",
                        labels[j],
                        labels[i],
                        hessian[j][i]
                    );
                }
            }
        }
    }
}

// ---- Relations between effects (issue #98) -----------------------------------------------------
//
// `Omega_KA = s(F) Omega_CL` is lowered to a latent replica of ETA_CL read as `sqrt(s) eta'`. The
// Laplace approximation is invariant under that affine change of the latent variable, so the
// objective equals the model written with the declared covariance `s Omega_CL` itself (no relation)
// to rounding; and the exact gradient over the free coordinates, F's included, matches central
// differences of the objective. A lowering that forgot to scale the read (or scaled by `s` instead
// of `sqrt(s)`) moves the objective by far more than rounding.

fn with_effect_relation(kind: &str, form: &str, auxiliary: f64, domain: &str) -> (Value, Value) {
    let mut document: Value = serde_json::from_str(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    let scale = |x: f64| -> f64 {
        let g = match kind {
            "factor" => x,
            "gt" | "ge" => 1.0 + x,
            _ => 1.0 / (1.0 + x),
        };
        if form == "sd" {
            g * g
        } else {
            g
        }
    };
    let s = scale(auxiliary);
    model["random_effects"][0]["covariance"] =
        json!([[0.09, 0.0, 0.0], [0.0, 0.09, 0.0], [0.0, 0.0, 0.09 * s]]);
    let declared = document.clone();
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().push(
        json!({"id": "F", "value": auxiliary, "unit": {"symbol": "1"}, "domain": domain,
               "role": "structural"}),
    );
    model["parameter_relations"] = json!([{"id": "R", "kind": kind, "dependent": ["ETA_KA"],
        "source": ["ETA_CL"], "block": "IIV", "auxiliary": "F", "form": form}]);
    (document, declared)
}

#[test]
fn an_effect_relation_is_the_declared_covariance_and_differentiates_exactly() {
    let population = population();
    for (kind, form, auxiliary, domain) in [
        ("factor", "variance", 1.7, "positive"),
        ("factor", "sd", 1.3, "positive"),
        ("gt", "variance", 0.8, "positive"),
        ("le", "sd", 0.4, "nonnegative"),
    ] {
        let (related, declared) = with_effect_relation(kind, form, auxiliary, domain);
        let related = compile(&related);
        let declared = compile(&declared);
        let objective = |plan: &ExecutableModelPlan| {
            evaluate_population(plan, &population, &policy())
                .unwrap()
                .objective
                .unwrap()
        };
        let (a, b) = (objective(&related), objective(&declared));
        assert!(
            (a - b).abs() <= 1e-8 * a.abs().max(1.0),
            "{kind}/{form}: {a} vs {b}"
        );
        // ETA_KA owns no Omega coordinate; F is a fixed one.
        assert_eq!(related.omega_free_dimension(), 2);
        assert!(related.fixed_parameter_ids.iter().any(|id| id.0 == "F"));
        check_against_differences(&related, &population);
    }
}

/// Both fixed-block informations against differences of the scored objective alone, one subject at
/// a time for the scores. A block read from the wrong columns, or with a held parameter's in it,
/// has another size or other values.
fn check_fixed_informations(plan: &ExecutableModelPlan, population: &SegmentedPopulation) {
    let theta = plan.free_fixed_coordinates();
    let objective = |theta: &[f64], population: &SegmentedPopulation| {
        let moved = plan.with_free_fixed_coordinates(theta).unwrap();
        evaluate_population(&moved, population, &policy())
            .unwrap()
            .objective
            .unwrap()
    };
    let moved = |steps: &[(usize, f64)]| {
        let mut theta = theta.clone();
        for &(i, step) in steps {
            theta[i] += step;
        }
        theta
    };
    let h = 1e-3;
    let observed = population_observed_hessian(plan, population, &policy(), 1e-4).unwrap();
    assert_eq!(observed.parameters, plan.free_fixed_coordinate_labels());
    let scores: Vec<Vec<f64>> = population
        .subjects
        .iter()
        .map(|subject| {
            let alone = SegmentedPopulation {
                subjects: vec![subject.clone()],
                ..population.clone()
            };
            (0..theta.len())
                .map(|i| {
                    let h = 1e-5;
                    (objective(&moved(&[(i, h)]), &alone) - objective(&moved(&[(i, -h)]), &alone))
                        / (2.0 * h)
                })
                .collect()
        })
        .collect();
    let outer = subject_score_outer_product(plan, population, &policy(), 1e-4).unwrap();
    for i in 0..theta.len() {
        for j in 0..theta.len() {
            let corner = |a: f64, b: f64| objective(&moved(&[(i, a * h), (j, b * h)]), population);
            let difference = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                + corner(-1.0, -1.0))
                / (4.0 * h * h);
            let value = observed.values[i][j];
            assert!(
                (value - difference).abs() <= 2e-4 * difference.abs().max(1.0),
                "observed {i} {j}: {value} vs {difference}"
            );
            let product: f64 = scores.iter().map(|score| score[i] * score[j]).sum();
            let value = outer.values[i][j];
            assert!(
                (value - product).abs() <= 1e-4 * product.abs().max(1.0),
                "outer product {i} {j}: {value} vs {product}"
            );
        }
    }
}

/// Issue #512: a residual relation and a held parameter leave the fixed block defined.
#[test]
fn the_fixed_block_is_read_beside_a_residual_relation_and_a_held_parameter() {
    let (related, population) = two_endpoints(
        &[
            residual("SIGMA_ADD2", 0.08, "mg/L", "nonnegative"),
            residual("F", 1.6, "1", "positive"),
        ],
        json!([{"id": "R", "kind": "factor", "dependent": ["SIGMA_ADD2"],
                "source": ["SIGMA_ADD"], "auxiliary": "F"}]),
    );
    check_fixed_informations(&related, &population);
    let first = related.fixed_parameter_ids[0].clone();
    for held in [first, SemanticId("F".into())] {
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter { id: held }]);
        let held = related
            .with_held_parameters(&resolve_held_parameters(&related.model, &request).unwrap())
            .unwrap();
        check_fixed_informations(&held, &population);
        // Every kind offered for a held plan is one that runs on it.
        for kind in served_kinds(&held, &population) {
            if kind.evaluated_at() != EvaluationPoint::Draws {
                information_decomposition(kind, &held, &population, &policy(), 1e-4)
                    .unwrap_or_else(|error| panic!("{kind:?}: {error}"));
            }
        }
    }
}
