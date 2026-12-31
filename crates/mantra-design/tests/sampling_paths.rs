//! Issue #49: the request-level refusals and the less travelled branches of the sampling-design
//! search, each on a tiny problem whose value is checked against a hand computation or an invariant.

use mantra_data::CanonicalEventDocument;
use mantra_design::sampling::*;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};
use std::path::PathBuf;

fn load() -> (ModelPackage, CanonicalEventDocument) {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_sampling/fixtures");
    let model = std::fs::read_to_string(fixtures.join("oral.model.json")).unwrap();
    let events = std::fs::read_to_string(fixtures.join("oral.events.json")).unwrap();
    let mut template: CanonicalEventDocument = serde_json::from_str(&events).unwrap();
    template.records.retain(|r| r.subject.0 == "subject-1");
    (serde_json::from_str(&model).unwrap(), template)
}

fn eta_zero_point() -> Value {
    json!({"coordinates": [
        {"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0},
        {"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0},
        {"target": {"kind": "parameter", "id": "Ka"}, "natural_value": 1.2}]})
}

/// One template subject at 2, 6 and 12 h standing for 24, eta-zero FIM, D-criterion, optimize.
fn base() -> Value {
    json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {"operator": {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6},
                        "local_point": eta_zero_point()},
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "g", "subjects": ["subject-1"], "size": 24, "samples": [
                       {"id": "s1", "time": 2.0}, {"id": "s2", "time": 6.0}, {"id": "s3", "time": 12.0}]}]},
        "search": {"starts": 2, "seed": 7, "max_iterations": 60, "gradient_tolerance": 1e-6,
                   "start_spread": 1.0, "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": false}},
    })
}

fn evaluate_only(mut request: Value) -> Value {
    request["search"]["mode"] = json!({"kind": "evaluate_only", "designs": []});
    request
}

fn run(request: Value) -> Result<ExperimentalDesignReport, String> {
    let (package, template) = load();
    let req: ExperimentalDesignRequest =
        serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

fn refused(request: Value, expected: &str) {
    let error = run(request).expect_err(expected);
    assert!(error.contains(expected), "expected {expected:?} in {error}");
}

fn matrix(rows: &[Vec<f64>]) -> nalgebra::DMatrix<f64> {
    nalgebra::DMatrix::from_fn(rows.len(), rows.len(), |i, j| rows[i][j])
}

fn fo_point(sigma: f64) -> Value {
    json!({"coordinates": [
        {"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0},
        {"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0},
        {"target": {"kind": "parameter", "id": "Ka"}, "natural_value": 1.2},
        {"target": {"kind": "parameter", "id": "SIGMA_ADD"}, "natural_value": sigma},
        {"target": {"kind": "variance", "effect": "ETA_CL"}, "natural_value": 0.04}]})
}

/// The base request on the first-order Fisher-Rao information (fixed effects, residual, Omega).
fn first_order(request: Value) -> Value {
    let mut request = request;
    request["information"] = json!({
        "operator": {"kind": "first_order_fisher_rao", "variant": "full"},
        "local_point": fo_point(0.25)});
    request
}

#[test]
fn the_base_request_runs_so_each_refusal_is_the_edit_alone() {
    let report = run(evaluate_only(base())).unwrap();
    assert!(report.baseline.value.is_some());
}

#[test]
fn singularity_policies_and_reference_sources_are_checked_by_name() {
    let with = |singularity: Value| {
        let mut r = evaluate_only(base());
        r["singularity"] = singularity;
        r
    };
    refused(
        with(json!({"policy": "ridge", "ridge": 0.0})),
        "singularity ridge must be positive and finite",
    );
    refused(
        with(json!({"policy": "pseudo_inverse", "rank_tolerance": 1.0})),
        "pseudo_inverse rank_tolerance must be in (0, 1)",
    );
    refused(
        with(json!({"policy": "non_evaluable", "reciprocal_condition_floor": 0.0})),
        "non_evaluable reciprocal_condition_floor must be in (0, 1)",
    );
    let mut r = evaluate_only(base());
    r["references"] = json!([{"kind": "analytical", "source": "  ",
        "design": {"id": "x", "groups": [{"group": "g", "times": {"s1": 2.0, "s2": 6.0, "s3": 12.0}}]}}]);
    refused(r, "a reference must say where it came from (source)");
}

#[test]
fn a_compound_criterion_needs_distinct_non_negatively_weighted_components() {
    let with = |components: Value| {
        let mut r = evaluate_only(base());
        r["criterion"] = json!({"kind": "compound", "components": components});
        r
    };
    refused(with(json!([])), "a compound criterion needs components");
    let d = |id: &str, weight: f64| json!({"id": id, "criterion": {"kind": "d"}, "weight": weight, "reference": {"kind": "baseline"}});
    refused(
        with(json!([d("x", 0.5), d("x", 0.5)])),
        "compound component x is repeated",
    );
    refused(
        with(json!([d("x", 0.5), d("y", -0.5)])),
        "compound component y has weight -0.5",
    );
}

/// A compound component whose reference is not evaluable (one sample cannot inform three
/// parameters) is refused with the component and world named, never scored against nothing.
#[test]
fn a_compound_component_whose_reference_is_not_evaluable_is_refused_by_name() {
    let mut r = evaluate_only(base());
    r["design"]["groups"][0]["samples"] = json!([{"id": "s1", "time": 2.0}]);
    r["criterion"] = json!({"kind": "compound", "components": [
        {"id": "precision", "criterion": {"kind": "d"}, "weight": 1.0, "reference": {"kind": "baseline"}}]});
    let (package, mut template) = load();
    template
        .records
        .retain(|r| !r.event.is_observation() || r.time == 2.0);
    let req: ExperimentalDesignRequest = serde_json::from_value(r).unwrap();
    let error = run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "compound component precision: its baseline reference is not evaluable at world local"
        ),
        "{error}"
    );
}

/// The A-criterion is `-tr(W G^-1)` and reports the weight it was given.
#[test]
fn an_a_criterion_is_minus_the_weighted_trace_of_the_inverse_information() {
    let weight = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 2.0, 0.5],
        vec![0.0, 0.5, 0.5],
    ];
    let mut r = evaluate_only(base());
    r["criterion"] = json!({"kind": "a", "weight": {"targets": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}, {"kind": "parameter", "id": "Ka"}], "values": weight}});
    let report = run(r).unwrap();
    assert_eq!(
        report.criterion.terms[0].weight_matrix.as_ref().unwrap(),
        &weight
    );
    let g = matrix(report.baseline.worlds[0].information.as_ref().unwrap());
    let expected = -(matrix(&weight) * g.try_inverse().unwrap()).trace();
    let got = report.baseline.value.unwrap();
    assert!(
        (got - expected).abs() < 1e-10 * expected.abs(),
        "{got} vs {expected}"
    );
}

/// In the natural chart `G_nat = J^T G J` with `J = diag(1 / theta)`, so the D-criterion moves by
/// `-2 sum ln theta`, and the chart's labels are the natural parameters.
#[test]
fn the_natural_chart_moves_the_d_criterion_by_its_log_jacobian() {
    let operator = run(evaluate_only(base())).unwrap();
    let mut r = evaluate_only(base());
    r["parameters"] = json!({"chart": "natural"});
    let natural = run(r).unwrap();
    assert_eq!(natural.criterion.chart_labels, ["CL", "V", "Ka"]);
    let shift = -2.0 * ln(4.0 * 20.0 * 1.2);
    let (a, b) = (
        operator.baseline.value.unwrap(),
        natural.baseline.value.unwrap(),
    );
    assert!((b - (a + shift)).abs() < 1e-9, "{b} vs {a} + {shift}");
}

/// A declared central difference replaces the exact time derivative, is named in the report, and
/// agrees with the exact derivative to the difference's order.
#[test]
fn a_central_difference_time_derivative_is_named_and_agrees_with_the_exact_one() {
    let exact = run(evaluate_only(base())).unwrap();
    let mut r = evaluate_only(base());
    r["information"]["time_derivative"] =
        json!({"method": "central_difference", "step_fraction": 1e-4});
    let central = run(r).unwrap();
    assert!(
        central
            .notes
            .iter()
            .any(|n| n
                .contains("central differences of the information over moved designs at 0.0001"))
    );
    let provenance = serde_json::to_string(&central.information).unwrap();
    assert!(
        provenance.contains("central difference in each time at 0.0001"),
        "{provenance}"
    );
    assert!(!exact
        .notes
        .iter()
        .any(|n| n.contains("central differences")));
    assert_eq!(
        exact.time_derivative_check.len(),
        central.time_derivative_check.len()
    );
    for (e, c) in exact
        .time_derivative_check
        .iter()
        .zip(&central.time_derivative_check)
    {
        let (e, c) = (e.declared.unwrap(), c.declared.unwrap());
        assert!((e - c).abs() < 1e-4 * e.abs().max(1.0), "{e} vs {c}");
    }
}

/// The first-order operator's local point names the residual and Omega coordinates too, and a
/// residual declared at another value is refused by its id.
#[test]
fn the_first_order_local_point_covers_the_residual_and_omega_coordinates() {
    let mut wrong = evaluate_only(first_order(base()));
    wrong["information"]["local_point"] = fo_point(0.3);
    refused(
        wrong,
        "SIGMA_ADD is declared as 0.3 but the model package compiles to 0.25",
    );
    let report = run(evaluate_only(first_order(base()))).unwrap();
    assert_eq!(
        report.information.parameters,
        [
            "log_CL",
            "log_V",
            "log_Ka",
            "log_SIGMA_ADD",
            "omega_log_cholesky_0_0"
        ]
    );
    assert!(report.information.chart.contains("omega: log-cholesky"));
    assert!(report
        .information
        .random_effect_treatment
        .contains("linearized in eta at eta = 0"));
    assert!(report
        .notes
        .iter()
        .any(|n| n.contains("FO-linearized Gaussian marginal law")));
    // The D-criterion is the log determinant of the reported total.
    let g = matrix(report.baseline.worlds[0].information.as_ref().unwrap());
    let expected = g
        .cholesky()
        .unwrap()
        .l()
        .diagonal()
        .iter()
        .map(|d| 2.0 * ln(*d))
        .sum::<f64>();
    assert!((report.baseline.value.unwrap() - expected).abs() < 1e-9);
}

// ---- estimands ------------------------------------------------------------------------------------

fn c_estimand(estimand: Value) -> Value {
    json!({"kind": "c", "contrast": {"source": "estimand", "estimand": estimand}})
}

fn with_criterion(criterion: Value) -> Value {
    let mut r = evaluate_only(base());
    r["criterion"] = criterion;
    r
}

/// A parameter estimand is the unit contrast of that parameter: the same criterion as the explicit
/// contrast, with its provenance named; a parameter outside the interest is refused.
#[test]
fn a_parameter_estimand_is_the_unit_contrast_of_its_parameter() {
    let explicit = run(with_criterion(
        json!({"kind": "c", "contrast": {"source": "explicit",
        "targets": [{"kind": "parameter", "id": "CL"}], "values": [1.0]}}),
    ))
    .unwrap();
    let estimand = run(with_criterion(c_estimand(
        json!({"kind": "parameter", "target": {"kind": "parameter", "id": "CL"}}),
    )))
    .unwrap();
    assert_eq!(estimand.baseline.value, explicit.baseline.value);
    let term = &estimand.criterion.terms[0];
    assert_eq!(term.contrast.as_ref().unwrap(), &vec![1.0, 0.0, 0.0]);
    assert!(term
        .contrast_provenance
        .as_ref()
        .unwrap()
        .contains("the unit contrast of CL in the Operator chart"));
    let mut r = with_criterion(c_estimand(
        json!({"kind": "parameter", "target": {"kind": "parameter", "id": "CL"}}),
    ));
    r["parameters"] = json!({"treatment": {"treatment": "principal_block", "interest": [{"kind": "parameter", "id": "V"}, {"kind": "parameter", "id": "Ka"}]}});
    refused(r, "the estimand: CL is not a parameter of interest");
}

/// `AUC(0, 24)` of the oral one-compartment model, by its closed form.
fn auc(cl: f64, v: f64, ka: f64) -> f64 {
    let (dose, t, k) = (100.0, 24.0, cl / v);
    dose * ka / (v * (ka - k)) * ((1.0 - exp(-k * t)) / k - (1.0 - exp(-ka * t)) / ka)
}

fn auc_estimand(population: Value, subject: &str, metric: &str, step: f64) -> Value {
    json!({"kind": "derived_metric", "metric": metric, "subject": subject, "unit": "mg.h/L",
           "step": step,
           "request": {"schema_version": "mantra.derived-metric-request/v1alpha1",
                       "target": {"endpoint": "DV"},
                       "trajectory": {"kind": "continuous_prediction",
                                      "window": {"start": 0.0, "end": 24.0},
                                      "event_side": "after", "end_event_side": "before"},
                       "metrics": [{"id": "auc", "kind": "integral"}],
                       "population": population}})
}

/// A derived-metric estimand's contrast is the gradient of the typical subject's metric: in the
/// operator chart `d AUC / d log theta`, in the natural chart `d AUC / d theta`, both against the
/// closed-form AUC differentiated independently.
#[test]
fn a_derived_metric_estimand_is_the_gradient_of_the_closed_form_auc() {
    let theta = [4.0, 20.0, 1.2];
    let at = |i: usize, factor: f64| {
        let mut t = theta;
        t[i] *= factor;
        auc(t[0], t[1], t[2])
    };
    let h: f64 = 1e-5;
    let d_log: Vec<f64> = (0..3)
        .map(|i| (at(i, exp(h)) - at(i, exp(-h))) / (2.0 * h))
        .collect();
    let estimand = auc_estimand(json!({"kind": "typical"}), "subject-1", "auc", 1e-4);
    let report = run(with_criterion(c_estimand(estimand.clone()))).unwrap();
    let term = &report.criterion.terms[0];
    let c = term.contrast.as_ref().unwrap();
    for (got, want) in c.iter().zip(&d_log) {
        assert!(
            (got - want).abs() < 1e-4 * want.abs().max(1.0),
            "{c:?} vs {d_log:?}"
        );
    }
    assert!(term
        .contrast_provenance
        .as_ref()
        .unwrap()
        .contains("gradient of auc (mg.h/L) of subject subject-1's typical trajectory"));
    // The criterion is -c^T G^-1 c on the reported information.
    let g = matrix(report.baseline.worlds[0].information.as_ref().unwrap());
    let cv = nalgebra::DVector::from_vec(c.clone());
    let expected = -(cv.transpose() * g.try_inverse().unwrap() * &cv)[(0, 0)];
    let got = report.baseline.value.unwrap();
    assert!(
        (got - expected).abs() < 1e-9 * expected.abs(),
        "{got} vs {expected}"
    );
    // In the natural chart the contrast is d AUC / d theta = (d AUC / d log theta) / theta.
    let mut r = with_criterion(c_estimand(estimand));
    r["parameters"] = json!({"chart": "natural"});
    let natural = run(r).unwrap();
    let c = natural.criterion.terms[0].contrast.as_ref().unwrap();
    for i in 0..3 {
        let want = d_log[i] / theta[i];
        assert!((c[i] - want).abs() < 1e-4 * want.abs().max(1.0), "{c:?}");
    }
}

#[test]
fn a_derived_metric_estimand_is_refused_for_each_rule_by_name() {
    let typical = json!({"kind": "typical"});
    refused(
        with_criterion(c_estimand(auc_estimand(
            typical.clone(),
            "subject-1",
            "auc",
            0.0,
        ))),
        "an estimand's step must be positive",
    );
    refused(
        with_criterion(c_estimand(auc_estimand(
            json!({"kind": "population", "draws": 4}),
            "subject-1",
            "auc",
            1e-4,
        ))),
        "an estimand is a typical-subject metric",
    );
    refused(
        with_criterion(c_estimand(auc_estimand(
            typical.clone(),
            "subject-9",
            "auc",
            1e-4,
        ))),
        "the estimand's subject subject-9 is not in the template",
    );
    refused(
        with_criterion(c_estimand(auc_estimand(typical, "subject-1", "cmax", 1e-4))),
        "the derived-metric request has no metric cmax",
    );
}

// ---- robust minimax efficiency ---------------------------------------------------------------------

fn scenarios() -> Value {
    json!({"source": "scenarios", "scenarios": [
        {"id": "a", "weight": 0.5, "parameters": {"CL": 3.0}},
        {"id": "b", "weight": 0.5, "parameters": {"CL": 5.0, "Ka": 2.0}}]})
}

fn minimax(request: Value, references: Value) -> Value {
    let mut r = request;
    r["uncertainty"] = json!({"kind": "robust", "worlds": scenarios(),
        "rule": {"rule": "minimax_efficiency", "references": references}});
    r
}

/// Declared references: each world's efficiency is `exp((Phi_w - ref_w) / p)` and the minimax value
/// is the smallest. References at each world's own baseline value, one raised by `p ln 2`, give
/// exactly one half; a world without a reference is refused by name.
#[test]
fn declared_minimax_references_scale_each_worlds_efficiency() {
    let mut bayes = evaluate_only(base());
    bayes["uncertainty"] = json!({"kind": "bayesian", "worlds": scenarios()});
    let per_world: Vec<f64> = run(bayes)
        .unwrap()
        .baseline
        .worlds
        .iter()
        .map(|w| w.value.unwrap())
        .collect();
    let references = json!({"kind": "declared", "source": "each world's baseline",
        "values": {"a": per_world[0], "b": per_world[1] + 3.0 * ln(2.0)}});
    let report = run(minimax(evaluate_only(base()), references)).unwrap();
    assert!((report.baseline.value.unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(report.worlds.reference_optima.len(), 2);
    assert_eq!(
        report.worlds.reference_optima[1].source,
        "each world's baseline"
    );
    assert!(report
        .criterion
        .surrogate
        .as_ref()
        .unwrap()
        .contains("soft minimum at temperature"));
    refused(
        minimax(
            evaluate_only(base()),
            json!({"kind": "declared", "source": "x", "values": {"a": 1.0}}),
        ),
        "robust references declare no value for world b",
    );
}

/// Computed references are each world's own optimum, so no design beats one at its world: the
/// minimax efficiency of the selected design is at most one, and at least the baseline's.
#[test]
fn computed_minimax_references_bound_the_selected_efficiency_by_one() {
    let report = run(minimax(base(), json!({"kind": "computed"}))).unwrap();
    let optima = &report.worlds.reference_optima;
    assert_eq!(optima.len(), 2);
    for o in optima {
        assert_eq!(o.source, "computed: the same search on this world alone");
        assert!(o.design.is_some());
    }
    let selected = report.selected.as_ref().unwrap().value.unwrap();
    let baseline = report.baseline.value.unwrap();
    assert!(selected <= 1.0 + 1e-6, "{selected}");
    assert!(selected >= baseline - 1e-9, "{selected} vs {baseline}");
    // Each world's efficiency at the selected design is against its own computed optimum.
    for (w, o) in report.selected.as_ref().unwrap().worlds.iter().zip(optima) {
        let le = w.terms[0].log_efficiency.unwrap();
        let want = (w.terms[0].at.as_ref().unwrap().value - o.value) / 3.0;
        assert!((le - want).abs() < 1e-12);
    }
}

// ---- the search's branches -------------------------------------------------------------------------

/// The Euclidean comparator searches the same criterion on the identity chart of the times: it
/// reaches the interior optimum the ordered-simplex search selected, and never beats it.
#[test]
fn the_euclidean_comparator_reaches_the_selected_interior_optimum() {
    let mut r = base();
    r["search"]["comparators"]["euclidean"] = json!(true);
    r["search"]["max_iterations"] = json!(400);
    let report = run(r).unwrap();
    let selected = report.selected.as_ref().unwrap().value.unwrap();
    let euclidean = report.search.as_ref().unwrap().euclidean.as_ref().unwrap();
    assert_eq!(euclidean.coordinates.len(), 3);
    assert_eq!(euclidean.starts.len(), 2);
    let best = euclidean.best_value.unwrap();
    assert!(
        best <= selected + 1e-6 * selected.abs().max(1.0),
        "{best} vs {selected}"
    );
    assert!((best - selected).abs() < 1e-4, "{best} vs {selected}");
    assert_eq!(euclidean.agreeing_starts, 2);
    for s in &euclidean.starts {
        assert!(s.final_value.unwrap() >= s.start_value.unwrap() - 1e-9);
    }
}

/// Past `max_branches` the optional samples are chosen greedily: from every sample taken, drop the
/// one whose removal improves the criterion most. Over budget with both optional samples, the greedy
/// exchange drops exactly one, and the selected value is the best any searched branch reached.
#[test]
fn past_max_branches_optional_samples_are_dropped_greedily() {
    let mut r = base();
    r["parameters"] = json!({"treatment": {"treatment": "principal_block", "interest": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]}});
    for s in [1, 2] {
        r["design"]["groups"][0]["samples"][s]["role"] = json!("optional");
        r["design"]["groups"][0]["samples"][s]["cost"] = json!(1.0);
    }
    r["design"]["budget"] = json!({"total": 24.0 * 1.5});
    r["search"]["branches"] = json!({"max_branches": 2});
    let report = run(r).unwrap();
    assert!(report
        .design_space
        .branch_enumeration
        .contains("greedy exchange over optional samples: more than 2 branches"));
    let search = report.search.as_ref().unwrap();
    // The full branch, then each single drop (the second round finds no improvement).
    let ids: Vec<&str> = search
        .branches
        .iter()
        .map(|b| b.branch.id.as_str())
        .collect();
    assert!(ids.contains(&"-s2") && ids.contains(&"-s3"), "{ids:?}");
    assert!(
        search.selected_branch == "-s2" || search.selected_branch == "-s3",
        "{}",
        search.selected_branch
    );
    let best = search
        .branches
        .iter()
        .filter_map(|b| b.best_value)
        .fold(f64::NEG_INFINITY, f64::max);
    let selected = report.selected.as_ref().unwrap();
    assert!((selected.value.unwrap() - best).abs() < 1e-9);
    assert_eq!(selected.design.groups[0].times.len(), 2);
}

/// A compound component referenced to its own optimum: with D alone the compound's value is the
/// log D-efficiency against that optimum, zero at the optimum it was searched for.
#[test]
fn an_own_optimum_reference_is_the_components_searched_optimum() {
    let mut r = base();
    r["criterion"] = json!({"kind": "compound", "components": [
        {"id": "precision", "criterion": {"kind": "d"}, "weight": 1.0, "reference": {"kind": "own_optimum"}}]});
    let report = run(r).unwrap();
    let reference = &report.worlds.reference_optima[0];
    assert_eq!(reference.of, "precision");
    assert_eq!(reference.source, "own_optimum");
    assert_eq!(reference.design.as_ref().unwrap().id, "precision_optimum");
    assert_eq!(
        report.criterion.terms[0].reference_kind.as_deref(),
        Some("ownoptimum")
    );
    let selected = report.selected.as_ref().unwrap().value.unwrap();
    assert!(selected.abs() < 1e-6, "{selected}");
    let baseline = report.baseline.value.unwrap();
    let phi = report.baseline.worlds[0].terms[0]
        .at
        .as_ref()
        .unwrap()
        .value;
    assert!((baseline - (phi - reference.value) / 3.0).abs() < 1e-12);
}

fn grid(points: usize, limit: usize) -> Value {
    let mut r = base();
    r["search"]["comparators"] =
        json!({"grid_points": points, "grid_limit": limit, "euclidean": false});
    r
}

/// The grid comparator's budget is enforced before it runs (a product of axes beyond the limit) and
/// while it runs (more ordered combinations than the limit), each named; open spacing makes grid
/// points infeasible, counted apart from the evaluated ones.
#[test]
fn the_grid_comparator_names_its_limits_and_counts_infeasible_points() {
    let report = run(grid(24, 1)).unwrap();
    let g = report.search.unwrap().grid_comparator.unwrap();
    assert_eq!(
        g.skipped.as_deref(),
        Some("3 searched times on 24 grid points is beyond the comparator's limit")
    );
    let report = run(grid(24, 20)).unwrap();
    let g = report.search.unwrap().grid_comparator.unwrap();
    assert_eq!(
        g.skipped.as_deref(),
        Some("more than 20 ordered combinations")
    );
    assert!(g.best_value.is_none() && g.selected_minus_best.is_none());
    let mut r = grid(11, 20_000);
    // Axis spacing 2 h: neighbouring grid points are not more than 2 apart.
    r["design"]["min_spacing"] = json!(2.0);
    let report = run(r).unwrap();
    let g = report.search.unwrap().grid_comparator.unwrap();
    assert_eq!(g.combinations, 165); // C(11, 3)
                                     // Infeasible: any two of the three on adjacent points. Feasible: no two adjacent, C(9, 3).
    assert_eq!(g.evaluated, 84);
    assert_eq!(g.infeasible, 165 - 84);
    assert!(g.selected_minus_best.unwrap() >= -1e-9);
}

/// The identity Hessian model is a plain trust region on the chart: slower, but it reaches the
/// optimum the gradient-difference model does.
#[test]
fn the_identity_hessian_model_reaches_the_same_optimum() {
    let reference = run(base()).unwrap().selected.unwrap().value.unwrap();
    let mut r = base();
    r["search"]["hessian_model"] = json!({"kind": "identity"});
    r["search"]["max_iterations"] = json!(400);
    let report = run(r).unwrap();
    let got = report.selected.unwrap().value.unwrap();
    assert!((got - reference).abs() < 1e-5, "{got} vs {reference}");
}

#[test]
fn a_first_order_criterion_hessian_needs_a_population_operator() {
    let mut r = base();
    r["search"]["hessian_model"] = json!({"kind": "first_order_criterion", "variant": "full"});
    refused(
        r,
        "a first-order criterion Hessian model needs an operator on the population coordinates",
    );
}

// ---- population operators --------------------------------------------------------------------------

/// The first-order criterion's Hessian model on the first-order operator: the search and the
/// computed robust references both use it, and each reference is the best its world reaches.
#[test]
fn a_first_order_criterion_hessian_drives_the_search_and_the_computed_references() {
    let mut r = minimax(first_order(base()), json!({"kind": "computed"}));
    r["search"]["hessian_model"] = json!({"kind": "first_order_criterion", "variant": "full"});
    r["search"]["max_iterations"] = json!(40);
    let report = run(r).unwrap();
    assert_eq!(report.information.operator, "first_order_fisher_rao/full");
    let selected = report.selected.as_ref().unwrap();
    let value = selected.value.unwrap();
    assert!(value <= 1.0 + 1e-6, "{value}");
    assert!(value >= report.baseline.value.unwrap() - 1e-9);
    for (w, o) in selected.worlds.iter().zip(&report.worlds.reference_optima) {
        assert_eq!(o.source, "computed: the same search on this world alone");
        // p = 5 coordinates of the first-order operator.
        let want = (w.terms[0].at.as_ref().unwrap().value - o.value) / 5.0;
        assert!((w.terms[0].log_efficiency.unwrap() - want).abs() < 1e-12);
    }
}

/// A comparator operator is evaluated on the criterion resolved in its own coordinates, in the
/// requested chart; a criterion it has no coordinates for is reported as not comparable, never
/// dropped.
#[test]
fn comparator_operators_are_evaluated_in_their_own_chart_or_named_not_comparable() {
    let mut r = evaluate_only(first_order(base()));
    r["parameters"] = json!({"chart": "natural",
        "treatment": {"treatment": "schur_complement", "interest": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}, {"kind": "parameter", "id": "Ka"}]}});
    r["information"]["comparators"] =
        json!([{"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6}]);
    let report = run(r).unwrap();
    let comparison = &report.operator_comparisons[0];
    assert_eq!(comparison.operator, "individual_expected_fim_at_eta_zero");
    assert_eq!(comparison.at[0].0, "baseline");
    // The eta-zero FIM in the natural chart: the operator chart's value shifted by -2 sum ln theta.
    let eta_zero = run(evaluate_only(base())).unwrap().baseline.value.unwrap();
    let shift = -2.0 * ln(4.0 * 20.0 * 1.2);
    assert!((comparison.at[0].1.unwrap() - (eta_zero + shift)).abs() < 1e-9);

    let mut r = evaluate_only(first_order(base()));
    r["criterion"] = json!({"kind": "c", "contrast": {"source": "explicit",
        "targets": [{"kind": "parameter", "id": "SIGMA_ADD"}], "values": [1.0]}});
    r["information"]["comparators"] =
        json!([{"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6}]);
    let report = run(r).unwrap();
    let at = &report.operator_comparisons[0].at;
    assert_eq!(at.len(), 1);
    assert!(at[0].0.starts_with("not comparable: "), "{at:?}");
    assert!(
        at[0].0.contains("SIGMA_ADD is not a parameter of interest"),
        "{at:?}"
    );
    assert!(at[0].1.is_none());
}

/// The Laplace expected information with fresh draws: the selected design is re-evaluated on draws
/// the search never saw, and the report names the operator, its draws and its Monte Carlo nature.
#[test]
fn fresh_laplace_draws_re_evaluate_the_selected_design() {
    let mut r = base();
    r["information"] = json!({
        "operator": {"kind": "laplace_expected", "form": "score_outer_product",
                     "draws": {"virtual_subjects": 6, "seed": 11},
                     "fresh_draws": {"virtual_subjects": 6, "seed": 12}},
        "local_point": fo_point(0.25)});
    r["search"]["starts"] = json!(1);
    r["search"]["max_iterations"] = json!(3);
    let report = run(r).unwrap();
    assert!(report
        .information
        .operator
        .starts_with("laplace_expected_information/score_outer_product"));
    assert!(report
        .information
        .expectation
        .contains("Monte Carlo over 6 virtual subjects"));
    assert!(report.information.expectation.contains("(seed 11)"));
    assert_eq!(report.information.draws.as_ref().unwrap().seed, 11);
    assert!(report
        .notes
        .iter()
        .any(|n| n.contains("Laplace expected information is a sample-average")));
    let fresh = report.fresh_draws.as_ref().unwrap();
    assert_eq!(fresh.draws.seed, 12);
    assert_eq!(
        fresh.search_draws_value,
        report.selected.as_ref().unwrap().value
    );
    let (search, again) = (
        fresh.search_draws_value.unwrap(),
        fresh.fresh_draws_value.unwrap(),
    );
    // Other draws, another sample average: not the same number.
    assert!((search - again).abs() > 1e-12, "{search} vs {again}");
    assert!(fresh.baseline_fresh_draws_value.is_some());
}

fn two_groups(total: usize, rounding: &str) -> Value {
    let mut r = base();
    let fixed = |id: &str, t: f64| json!({"id": id, "time": t, "role": "fixed"});
    r["design"]["groups"] = json!([
        {"id": "early", "subjects": ["subject-1"], "size": total / 2, "samples": [fixed("e1", 0.5), fixed("e2", 1.0), fixed("e3", 2.0)]},
        {"id": "late", "subjects": ["subject-2"], "size": total - total / 2, "samples": [fixed("l1", 6.0), fixed("l2", 12.0), fixed("l3", 24.0)]}]);
    r["design"]["allocation"] = json!({"total_subjects": total, "rounding": rounding});
    r
}

fn run_two_groups(request: Value) -> Result<ExperimentalDesignReport, String> {
    let (package, template) = load2();
    let req: ExperimentalDesignRequest =
        serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

/// Four subjects between an early and a late schedule: the largest-remainder rounding of the
/// relaxed weights gives 3 + 1, and the exchange moves one subject to 2 + 2, which is better. The
/// rounding is then a design of its own: the comparators and the simulation see it under its name.
#[test]
fn an_exchange_that_improves_on_the_rounding_keeps_the_rounding_as_a_named_design() {
    let mut r = two_groups(4, "largest_remainder");
    r["information"]["comparators"] =
        json!([{"kind": "individual_expected_fim_at_eta_zero", "step": 1e-4}]);
    r["simulation_estimation"] = json!({"replicates": 2, "seed": 5, "start_multiplier": 1.2,
        "max_iterations": 30, "level": 0.95, "parameters": "all"});
    let report = run_two_groups(r).unwrap();
    let allocation = report.allocation.as_ref().unwrap();
    assert_eq!(allocation.rounded.sizes, [3, 1]);
    assert_eq!(allocation.selected.sizes, [2, 2]);
    assert_eq!(allocation.selected.sizes.iter().sum::<usize>(), 4);
    let (rounded, selected) = (
        allocation.rounded.value.unwrap(),
        allocation.selected.value.unwrap(),
    );
    assert!(selected > rounded, "{selected} vs {rounded}");
    let at = &report.operator_comparisons[0].at;
    let ids: Vec<&str> = at.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["baseline", "selected", "rounded"]);
    // The same schedules, so the comparator (another FD step) gives the rounding's value.
    assert!(
        (at[2].1.unwrap() - rounded).abs() < 1e-4,
        "{at:?} vs {rounded}"
    );
    assert!(
        (at[1].1.unwrap() - selected).abs() < 1e-4,
        "{at:?} vs {selected}"
    );
    let simulation = report.simulation_estimation.as_ref().unwrap();
    let labels: Vec<&str> = simulation
        .designs
        .iter()
        .map(|d| d.label.as_str())
        .collect();
    assert_eq!(labels, ["baseline", "rounded", "selected"]);
    for d in &simulation.designs {
        // `all` recovers every fitted coordinate; the eta-zero operator predicts the fixed effects'.
        let predicted: Vec<bool> = d
            .summaries
            .iter()
            .map(|p| p.predicted_se.is_some())
            .collect();
        assert_eq!(predicted, [true, true, true, false, false]);
        assert_eq!(d.summaries[4].parameter, "omega_log_cholesky_0_0");
        assert_eq!(d.replicates.len(), 2);
    }
    // The prediction is sqrt(diag(G^-1)) of the selected design's information.
    let g = matrix(
        report.selected.as_ref().unwrap().worlds[0]
            .information
            .as_ref()
            .unwrap(),
    );
    let inverse = g.try_inverse().unwrap();
    for (i, p) in simulation.designs[2].summaries.iter().take(3).enumerate() {
        let want = inverse[(i, i)].sqrt();
        assert!(
            (p.predicted_se.unwrap() - want).abs() < 1e-9 * want,
            "{p:?}"
        );
    }
}

/// The efficient rounding of the same weights is already 2 + 2: nothing to exchange, no rounded
/// design beside the selected one.
#[test]
fn an_efficient_rounding_the_exchange_cannot_improve_is_the_selection() {
    let report = run_two_groups(two_groups(4, "efficient_rounding")).unwrap();
    let allocation = report.allocation.as_ref().unwrap();
    assert_eq!(allocation.rounded.sizes, allocation.selected.sizes);
    assert_eq!(allocation.selected.sizes, [2, 2]);
}

/// Simulation-estimation runs the baseline as an exact design; one whose groups' sizes do not sum
/// to the allocation's total is refused before the search, naming why.
#[test]
fn a_baseline_simulation_estimation_cannot_run_is_refused_before_the_search() {
    let mut r = two_groups(4, "largest_remainder");
    r["design"]["groups"][0]["size"] = json!(1);
    r["design"]["groups"][1]["size"] = json!(1);
    r["simulation_estimation"] = json!({"replicates": 2, "seed": 5, "start_multiplier": 1.2,
        "max_iterations": 30, "level": 0.95, "parameters": "all"});
    let error = run_two_groups(r).unwrap_err();
    assert!(
        error.contains("simulation-estimation runs the baseline design")
            && error.contains("the groups' sizes sum to 2, not the allocation's 4"),
        "{error}"
    );
}

/// A declared truth for the simulation must name model parameters.
#[test]
fn a_simulation_truth_naming_no_model_parameter_is_refused() {
    let mut r = base();
    r["simulation_estimation"] = json!({"replicates": 1, "seed": 5, "start_multiplier": 1.2,
        "max_iterations": 5, "level": 0.95,
        "truth": {"id": "nowhere", "parameters": {"NOPE": 1.0}}});
    refused(r, "world nowhere: no parameter NOPE");
}

fn load2() -> (ModelPackage, CanonicalEventDocument) {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_sampling/fixtures");
    let model = std::fs::read_to_string(fixtures.join("oral.model.json")).unwrap();
    let events = std::fs::read_to_string(fixtures.join("oral.events.json")).unwrap();
    let mut template: CanonicalEventDocument = serde_json::from_str(&events).unwrap();
    template
        .records
        .retain(|r| r.subject.0 == "subject-1" || r.subject.0 == "subject-2");
    let (mut early, mut late) = ([0.5, 1.0, 2.0].into_iter(), [6.0, 12.0, 24.0].into_iter());
    for r in template
        .records
        .iter_mut()
        .filter(|r| r.event.is_observation())
    {
        r.time = if r.subject.0 == "subject-1" {
            early.next()
        } else {
            late.next()
        }
        .unwrap();
    }
    (serde_json::from_str(&model).unwrap(), template)
}

fn design(id: &str, s1: f64, s2: f64, s3: f64) -> Value {
    json!({"id": id, "groups": [{"group": "g", "times": {"s1": s1, "s2": s2, "s3": s3}}]})
}

/// The grid stage starts at the nearest grid design and moves while a neighbouring grid point
/// improves the criterion: here the continuous optimum (0.69, 2.76, 8.49) rounds to (0.5, 3, 8), and
/// moving the last sample to 9 is better. The design it stops at is no worse than any single move to
/// a neighbouring grid point.
#[test]
fn the_grid_stage_moves_from_the_nearest_grid_design_while_it_improves() {
    let grid = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0, 9.0, 23.0];
    let mut r = base();
    r["design"]["grid"] = json!({"times": grid, "neighbours": 2});
    let report = run(r).unwrap();
    let g = report.grid.as_ref().unwrap();
    let times = |d: &NamedDesign| {
        let t = &d.groups[0].times;
        [t["s1"], t["s2"], t["s3"]]
    };
    assert_eq!(times(&g.nearest), [0.5, 3.0, 8.0]);
    assert_eq!(times(&g.selected), [0.5, 3.0, 9.0]);
    assert!(g.selected_value.unwrap() > g.nearest_value.unwrap());
    assert_eq!(
        times(&report.selected.as_ref().unwrap().design),
        [0.5, 3.0, 9.0]
    );
    let neighbours = [
        design("s1_up", 1.0, 3.0, 9.0),
        design("s2_down", 0.5, 2.0, 9.0),
        design("s2_up", 0.5, 4.0, 9.0),
        design("s3_down", 0.5, 3.0, 8.0),
        design("s3_up", 0.5, 3.0, 23.0),
        design("here", 0.5, 3.0, 9.0),
    ];
    let mut r = base();
    r["search"]["mode"] = json!({"kind": "evaluate_only", "designs": neighbours});
    let evaluated = run(r).unwrap().evaluated;
    let here = evaluated[5].value.unwrap();
    assert!((here - g.selected_value.unwrap()).abs() < 1e-12);
    for e in &evaluated[..5] {
        assert!(
            e.value.unwrap() <= here,
            "{} beats the grid selection",
            e.design.id
        );
    }
}

/// With every sample fixed there is nothing to search: the branch is its own design, the selected
/// design is the baseline, and the grid comparator has nothing to enumerate.
#[test]
fn a_fixed_design_has_nothing_to_search() {
    let mut r = grid(6, 1000);
    for s in 0..3 {
        r["design"]["groups"][0]["samples"][s]["role"] = json!("fixed");
    }
    let report = run(r).unwrap();
    let search = report.search.as_ref().unwrap();
    let start = &search.branches[0].starts[0];
    assert_eq!(start.reason, "nothing_to_search");
    assert_eq!(
        search.grid_comparator.as_ref().unwrap().skipped.as_deref(),
        Some("nothing to search on a grid")
    );
    assert_eq!(report.selected.unwrap().value, report.baseline.value);
}

/// Exhaustive enumeration never lists a branch without a chart, but the greedy exchange starts from
/// the full branch whatever it is: with no room for three samples in 24 h at spacing 12, that branch
/// is reported failed by name, and the exchange still drops a sample into a branch with room.
#[test]
fn a_greedy_start_branch_with_no_room_for_its_samples_is_a_named_failure() {
    let mut r = base();
    r["parameters"] = json!({"treatment": {"treatment": "principal_block", "interest": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]}});
    r["design"]["min_spacing"] = json!(12.0);
    r["design"]["groups"][0]["samples"][1]["role"] = json!("optional");
    r["design"]["groups"][0]["samples"][2]["role"] = json!("optional");
    r["search"]["branches"] = json!({"max_branches": 1});
    let report = run(r).unwrap();
    let search = report.search.as_ref().unwrap();
    let first = &search.branches[0];
    assert_eq!(first.branch.id, "all");
    assert!(first.starts.is_empty() && first.best_value.is_none());
    assert!(
        first
            .failure
            .as_ref()
            .unwrap()
            .contains("group g: no room for 3 samples between 0 and 24 at spacing 12"),
        "{:?}",
        first.failure
    );
    assert!(search.branches[1..].iter().all(|b| b.failure.is_none()));
    assert!(
        search.selected_branch == "-s2" || search.selected_branch == "-s3",
        "{}",
        search.selected_branch
    );
    let t = &report.selected.as_ref().unwrap().design.groups[0].times;
    let mut taken: Vec<f64> = t.values().copied().collect();
    taken.sort_by(f64::total_cmp);
    assert_eq!(taken.len(), 2);
    assert!(taken[1] - taken[0] > 12.0, "{t:?}");
}

/// A derived-metric estimand must be a smooth real value at the local point: a count is refused
/// by its output kind, and a time that never occurs (a threshold never crossed) has no value and
/// is refused by name.
#[test]
fn a_derived_metric_estimand_needs_a_real_value_at_the_local_point() {
    let typical = json!({"kind": "typical"});
    let with_metric = |id: &str, kind: Value| {
        let mut estimand = auc_estimand(typical.clone(), "subject-1", id, 1e-4);
        let mut metric = kind;
        metric["id"] = json!(id);
        estimand["request"]["metrics"] = json!([metric]);
        estimand["unit"] = json!("1");
        with_criterion(c_estimand(estimand))
    };
    refused(
        with_metric(
            "n",
            json!({"kind": "crossing_count", "threshold": 1.0, "direction": "either"}),
        ),
        "estimand metric n is a count output",
    );
    refused(
        with_metric(
            "late",
            json!({"kind": "first_crossing", "threshold": 1e6, "direction": "rising"}),
        ),
        "the estimand metric late has no value",
    );
}

/// Under a principal block the contrast is read on the coordinates of interest only: a
/// coordinate outside the block takes no difference, and those inside are the full contrast's.
#[test]
fn a_derived_metric_estimand_under_a_principal_block_reads_only_its_interest() {
    let estimand = auc_estimand(json!({"kind": "typical"}), "subject-1", "auc", 1e-4);
    let full = run(with_criterion(c_estimand(estimand.clone()))).unwrap();
    let mut r = with_criterion(c_estimand(estimand));
    r["parameters"] = json!({"treatment": {"treatment": "principal_block", "interest": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]}});
    let block = run(r).unwrap();
    let full_c = full.criterion.terms[0].contrast.as_ref().unwrap();
    let block_c = block.criterion.terms[0].contrast.as_ref().unwrap();
    assert_eq!(block_c.len(), 2);
    assert_eq!(block_c[..], full_c[..2]);
}
