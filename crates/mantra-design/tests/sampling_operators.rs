//! Issue #49: the Laplace expected information as a design operator (its three forms, their Monte
//! Carlo standard errors, its central-difference time derivative and its refusals), the natural
//! chart over the residual and Omega coordinates, and the parameter treatments and criteria against
//! closed forms on the reported information.

use mantra_data::CanonicalEventDocument;
use mantra_design::sampling::*;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math;
use nalgebra::DMatrix;
use serde_json::{json, Value};
use std::path::PathBuf;

/// The #49 oral combined-error model (three correlated etas, additive and proportional error) and
/// one template subject observed at 0.5, 2, 6 and 12 h.
fn load() -> (ModelPackage, CanonicalEventDocument) {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_criteria/fixtures");
    let model = std::fs::read_to_string(fixtures.join("oral_combined.model.json")).unwrap();
    let events = std::fs::read_to_string(fixtures.join("oral_four.events.json")).unwrap();
    (
        serde_json::from_str(&model).unwrap(),
        serde_json::from_str(&events).unwrap(),
    )
}

const OMEGA: [[f64; 3]; 3] = [[0.09, 0.03, 0.0], [0.03, 0.04, 0.0], [0.0, 0.0, 0.25]];
const THETA: [(&str, f64); 5] = [
    ("CL", 4.0),
    ("V", 20.0),
    ("Ka", 1.2),
    ("SIGMA_ADD", 0.1),
    ("SIGMA_PROP", 0.15),
];

const EFFECTS: [&str; 3] = ["ETA_CL", "ETA_V", "ETA_KA"];

fn local_point() -> Value {
    let mut c: Vec<Value> = THETA
        .iter()
        .map(|(id, v)| json!({"target": {"kind": "parameter", "id": id}, "natural_value": v}))
        .collect();
    for (a, row) in OMEGA.iter().enumerate() {
        for (b, v) in row.iter().enumerate().take(a + 1) {
            let effects = [EFFECTS[a], EFFECTS[b]];
            c.push(
                json!({"target": {"kind": "covariance", "effects": effects}, "natural_value": v}),
            );
        }
    }
    json!({"coordinates": c})
}

fn laplace(form: &str) -> Value {
    json!({"kind": "laplace_expected", "form": form,
           "draws": {"virtual_subjects": 64, "seed": 49}})
}

fn first_order() -> Value {
    json!({"kind": "first_order_fisher_rao", "variant": "full"})
}

/// One group of 24 subjects on the template's four samples, evaluated at the baseline only.
fn request(operator: Value) -> Value {
    json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {"operator": operator, "local_point": local_point()},
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "g", "subjects": ["subject-1"], "size": 24, "samples": [
                       {"id": "s1", "time": 0.5}, {"id": "s2", "time": 2.0},
                       {"id": "s3", "time": 6.0}, {"id": "s4", "time": 12.0}]}]},
        "search": {"mode": {"kind": "evaluate_only", "designs": []}, "starts": 1, "seed": 1,
                   "max_iterations": 1, "gradient_tolerance": 1e-6, "start_spread": 1.0,
                   "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": false}},
    })
}

fn run_with(
    request: Value,
    template: &CanonicalEventDocument,
) -> Result<ExperimentalDesignReport, String> {
    let (package, _) = load();
    let req: ExperimentalDesignRequest =
        serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_experimental_design(&package, template, &req, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

fn run(request: Value) -> Result<ExperimentalDesignReport, String> {
    run_with(request, &load().1)
}

fn refused(request: Value, expected: &str) {
    let error = run(request).expect_err(expected);
    assert!(error.contains(expected), "expected {expected:?} in {error}");
}

fn dm(rows: &[Vec<f64>]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

/// `ln |det|` by LU, independent of the crate's Cholesky.
fn log_abs_det(m: &DMatrix<f64>) -> f64 {
    math::ln(m.clone().lu().determinant().abs())
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

fn assert_matrix_close(a: &DMatrix<f64>, b: &DMatrix<f64>, rel: f64, what: &str) {
    let scale = b.amax().max(1e-300);
    for (x, y) in a.iter().zip(b.iter()) {
        assert!((x - y).abs() <= rel * scale, "{what}: {x} vs {y}");
    }
}

fn laplace_totals(report: &ExperimentalDesignReport) -> &LaplaceTotals {
    report.baseline.worlds[0].laplace.as_ref().unwrap()
}

/// Each Laplace form reads its own matrix: `E[s s^T]`, `E[H]`, and the sandwich information
/// `H S^-1 H`, whose inverse the report states as the sandwich covariance `H^-1 S H^-1`.
#[test]
fn each_laplace_form_reads_its_own_matrix_from_the_same_draws() {
    let score = run(request(laplace("score_outer_product"))).unwrap();
    let hessian = run(request(laplace("expected_observed_hessian"))).unwrap();
    let sandwich = run(request(laplace("sandwich"))).unwrap();
    for r in [&score, &hessian, &sandwich] {
        assert_eq!(r.information.draws.as_ref().unwrap().virtual_subjects, 64);
        // The Laplace operator has no exact time derivative; absent a declaration it is a central
        // difference at 1e-4 of the horizon.
        assert_eq!(
            r.information.time_derivative,
            TimeDerivativeSpec::CentralDifference {
                step_fraction: 1e-4
            }
        );
    }
    assert_eq!(
        score.information.operator,
        "laplace_expected_information/score_outer_product"
    );
    assert_eq!(
        hessian.information.operator,
        "laplace_expected_information/expected_observed_hessian"
    );
    assert_eq!(
        sandwich.information.operator,
        "laplace_expected_information/sandwich"
    );
    // Common draws: the three runs share their totals exactly.
    let t = laplace_totals(&score);
    assert_eq!(t, laplace_totals(&hessian));
    assert_eq!(t, laplace_totals(&sandwich));
    let s = dm(&t.score_outer_product);
    let h = dm(&t.expected_observed_hessian);
    // Each form's criterion matrix and its D value.
    let read =
        |r: &ExperimentalDesignReport| dm(r.baseline.worlds[0].information.as_ref().unwrap());
    assert_eq!(read(&score), s);
    assert_eq!(read(&hessian), h);
    let hs = &h * s.clone().try_inverse().unwrap() * &h;
    assert_matrix_close(&read(&sandwich), &hs, 1e-9, "sandwich information");
    assert!(close(score.baseline.value.unwrap(), log_abs_det(&s), 1e-9));
    assert!(close(
        hessian.baseline.value.unwrap(),
        log_abs_det(&h),
        1e-9
    ));
    let want = 2.0 * log_abs_det(&h) - log_abs_det(&s);
    assert!(
        close(sandwich.baseline.value.unwrap(), want, 1e-8),
        "{} vs {want}",
        sandwich.baseline.value.unwrap()
    );
    // The stated sandwich covariance is H^-1 S H^-1.
    let hi = h.clone().try_inverse().unwrap();
    assert_matrix_close(
        &dm(t.sandwich_covariance.as_ref().unwrap()),
        &(&hi * &s * &hi),
        1e-8,
        "sandwich covariance",
    );
}

/// The criterion's time derivative, a central difference of the information chained through each
/// form (for the sandwich, `dPhi/dS = -S^-1 H A H S^-1` and `dPhi/dH = S^-1 H A + A H S^-1`),
/// agrees with a central difference of the criterion itself.
#[test]
fn every_laplace_forms_time_derivative_agrees_with_a_difference_of_its_criterion() {
    for form in [
        "score_outer_product",
        "expected_observed_hessian",
        "sandwich",
    ] {
        let report = run(request(laplace(form))).unwrap();
        assert_eq!(report.time_derivative_check.len(), 4);
        for check in &report.time_derivative_check {
            let declared = check.declared.unwrap();
            let (fraction, central) = check.central_differences[2];
            assert_eq!(fraction, 1e-4);
            let central = central.unwrap();
            assert!(
                (declared - central).abs() < 5e-4 * declared.abs().max(1.0),
                "{form} {}: declared {declared} vs central {central}",
                check.coordinate
            );
        }
    }
}

/// A group's total is its size times its mean subject; the Monte Carlo standard errors of
/// independent groups add in quadrature, so one group's scale with its size.
#[test]
fn laplace_totals_scale_with_the_group_size_and_their_errors_add_in_quadrature() {
    let one = {
        let mut r = request(laplace("score_outer_product"));
        r["design"]["groups"][0]["size"] = json!(1);
        run(r).unwrap()
    };
    let many = run(request(laplace("score_outer_product"))).unwrap();
    let (a, b) = (laplace_totals(&one), laplace_totals(&many));
    let pairs = [
        (&a.score_outer_product, &b.score_outer_product),
        (&a.expected_observed_hessian, &b.expected_observed_hessian),
        (
            &a.score_outer_product_standard_error,
            &b.score_outer_product_standard_error,
        ),
        (
            &a.expected_observed_hessian_standard_error,
            &b.expected_observed_hessian_standard_error,
        ),
    ];
    for (x, y) in pairs {
        assert_matrix_close(&(dm(x) * 24.0), &dm(y), 1e-12, "size 24 vs 1");
    }
    // Two groups of 12 on two template subjects: the totals add, each scaled by its size, and the
    // standard errors add in quadrature.
    let (_, template) = load();
    let renamed = |doc: &CanonicalEventDocument| {
        let mut doc = doc.clone();
        for r in &mut doc.records {
            r.subject.0 = "subject-2".into();
        }
        doc
    };
    let second = renamed(&template);
    let mut both = template.clone();
    both.records.extend(second.records.iter().cloned());
    let single = |doc: &CanonicalEventDocument, subject: &str| {
        let mut r = request(laplace("score_outer_product"));
        r["design"]["groups"][0]["subjects"] = json!([subject]);
        r["design"]["groups"][0]["size"] = json!(1);
        run_with(r, doc).unwrap()
    };
    let first_alone = single(&template, "subject-1");
    let second_alone = single(&second, "subject-2");
    let mut r = request(laplace("score_outer_product"));
    let mut g2 = r["design"]["groups"][0].clone();
    r["design"]["groups"][0]["size"] = json!(12);
    g2["id"] = json!("h");
    g2["subjects"] = json!(["subject-2"]);
    g2["size"] = json!(12);
    for (i, sample) in g2["samples"].as_array_mut().unwrap().iter_mut().enumerate() {
        sample["id"] = json!(format!("t{}", i + 1));
    }
    r["design"]["groups"] = json!([r["design"]["groups"][0].clone(), g2]);
    let split = run_with(r, &both).unwrap();
    let (p, q, c) = (
        laplace_totals(&first_alone),
        laplace_totals(&second_alone),
        laplace_totals(&split),
    );
    assert_matrix_close(
        &dm(&c.score_outer_product),
        &((dm(&p.score_outer_product) + dm(&q.score_outer_product)) * 12.0),
        1e-12,
        "two groups of 12",
    );
    let quadrature = |x: &[Vec<f64>], y: &[Vec<f64>]| {
        DMatrix::from_fn(x.len(), x.len(), |i, j| {
            12.0 * (x[i][j].powi(2) + y[i][j].powi(2)).sqrt()
        })
    };
    assert_matrix_close(
        &dm(&c.score_outer_product_standard_error),
        &quadrature(
            &p.score_outer_product_standard_error,
            &q.score_outer_product_standard_error,
        ),
        1e-12,
        "score standard error in quadrature",
    );
    assert_matrix_close(
        &dm(&c.expected_observed_hessian_standard_error),
        &quadrature(
            &p.expected_observed_hessian_standard_error,
            &q.expected_observed_hessian_standard_error,
        ),
        1e-12,
        "Hessian standard error in quadrature",
    );
    // The subjects' draws differ, so the second subject's information is not the first's.
    assert_ne!(p.score_outer_product, q.score_outer_product);
}

/// A Laplace evaluation every draw of which is flagged by the conditional-Hessian audit has no
/// score: the design is not evaluable, and the message names the group and counts the draws.
#[test]
fn a_laplace_group_whose_draws_all_fail_the_audit_is_not_evaluable_by_name() {
    let mut operator = laplace("score_outer_product");
    operator["draws"]["virtual_subjects"] = json!(2);
    operator["conditional_hessian_flag_below"] = json!(1e12);
    let report = run(request(operator)).unwrap();
    assert_eq!(report.baseline.status, EvaluationStatus::NotEvaluable);
    let message = report.baseline.message.unwrap();
    assert!(
        message.contains("the Laplace expected information of group g has 2 draws without a score"),
        "{message}"
    );
    assert!(message.contains("subject-1 draw 0"), "{message}");
}

/// The Laplace operator's refusals, each naming what it refuses.
#[test]
fn the_laplace_operator_and_its_time_derivative_are_refused_by_name() {
    let mut operator = laplace("score_outer_product");
    operator["draws"]["virtual_subjects"] = json!(1);
    refused(
        request(operator),
        "laplace_expected needs at least two virtual subjects",
    );
    let mut r = request(laplace("sandwich"));
    r["information"]["time_derivative"] = json!({"method": "exact"});
    refused(
        r,
        "laplace_expected_information/sandwich has no exact time derivative",
    );
    let mut r = request(laplace("sandwich"));
    r["information"]["time_derivative"] =
        json!({"method": "central_difference", "step_fraction": 0.0});
    refused(r, "time_derivative step_fraction must be positive");
    refused(
        request(json!({"kind": "individual_expected_fim_at_eta_zero", "step": 0.0})),
        "individual_expected_fim_at_eta_zero step must be positive",
    );
}

/// A declared central difference on the first-order operator (which has an exact one) is kept,
/// and its step is shrunk inside a sample's window and by its neighbours' spacing.
#[test]
fn a_declared_central_difference_is_kept_and_respects_windows_and_spacing() {
    let mut r = request(first_order());
    r["information"]["time_derivative"] =
        json!({"method": "central_difference", "step_fraction": 1e-4});
    r["design"]["min_spacing"] = json!(0.25);
    r["design"]["groups"][0]["samples"][0]["windows"] = json!([[0.25, 1.0]]);
    let central = run(r).unwrap();
    assert_eq!(
        central.information.time_derivative,
        TimeDerivativeSpec::CentralDifference {
            step_fraction: 1e-4
        }
    );
    let exact = run(request(first_order())).unwrap();
    assert_eq!(exact.information.time_derivative, TimeDerivativeSpec::Exact);
    for (c, e) in central
        .time_derivative_check
        .iter()
        .zip(&exact.time_derivative_check)
    {
        let (c, e) = (c.declared.unwrap(), e.declared.unwrap());
        assert!((c - e).abs() < 1e-5 * e.abs().max(1.0), "{c} vs {e}");
    }
}

/// A comparator operator is evaluated at the same designs and never steers: its value at the
/// baseline is the value a request reading it as its operator computes.
#[test]
fn a_comparator_operator_reports_its_own_criterion_at_the_baseline() {
    let mut r = request(first_order());
    r["information"]["comparators"] = json!([
        laplace("score_outer_product"),
        {"kind": "first_order_fisher_rao", "variant": "block_diagonal"}]);
    let report = run(r).unwrap();
    let names: Vec<&str> = report
        .operator_comparisons
        .iter()
        .map(|c| c.operator.as_str())
        .collect();
    assert_eq!(
        names,
        [
            "laplace_expected_information/score_outer_product",
            "first_order_fisher_rao/block_diagonal"
        ]
    );
    let at_baseline = |i: usize| {
        report.operator_comparisons[i]
            .at
            .iter()
            .find(|(at, _)| at == "baseline")
            .unwrap()
            .1
            .unwrap()
    };
    let direct = run(request(laplace("score_outer_product"))).unwrap();
    assert!(close(at_baseline(0), direct.baseline.value.unwrap(), 1e-12));
    let block = run(request(
        json!({"kind": "first_order_fisher_rao", "variant": "block_diagonal"}),
    ))
    .unwrap();
    assert!(close(at_baseline(1), block.baseline.value.unwrap(), 1e-12));
    // The block-diagonal variant has no fixed-effect/variance cross block.
    let g = block.baseline.worlds[0].information.as_ref().unwrap();
    for row in g.iter().take(3) {
        for v in &row[3..] {
            assert_eq!(*v, 0.0);
        }
    }
}

// --- Declared limits of quantification (issue #51) ------------------------------------------------

/// `request` with the concentration limit `lloq` at the samples named.
fn with_limits(mut request: Value, lloq: f64, samples: &[&str]) -> Value {
    for sample in request["design"]["groups"][0]["samples"]
        .as_array_mut()
        .unwrap()
    {
        if samples.contains(&sample["id"].as_str().unwrap()) {
            sample["lloq"] = json!({"value": lloq, "unit": "mg/L"});
        }
    }
    request
}

fn under_limits(virtual_subjects: usize) -> Value {
    json!({"kind": "laplace_expected_under_declared_limits", "form": "score_outer_product",
           "draws": {"virtual_subjects": virtual_subjects, "seed": 49}})
}

/// The criterion of a design under limits is the reported records' information; the same operator
/// with every value reported stands beside it, on the same draws and with its own bits.
#[test]
fn a_design_under_declared_limits_reports_what_they_take() {
    let late = ["s3", "s4"];
    let free = run(request(laplace("score_outer_product"))).unwrap();
    let mut last = f64::INFINITY;
    for lloq in [1e-6, 0.8, 2.5] {
        let report = run(with_limits(request(under_limits(64)), lloq, &late)).unwrap();
        assert_eq!(
            report.information.operator,
            "laplace_expected_information_under_declared_limits/score_outer_product"
        );
        assert_eq!(
            report.information.time_derivative,
            TimeDerivativeSpec::CentralDifference {
                step_fraction: 1e-2
            }
        );
        let limits = report.reporting_limits.as_ref().unwrap();
        assert_eq!(limits.samples.len(), 2);
        assert_eq!(
            limits.every_value_reported_operator,
            "laplace_expected_information/score_outer_product"
        );
        let every = &report.operator_comparisons[0];
        assert_eq!(every.at[0].1, free.baseline.value, "the uncensored bits");
        let value = report.baseline.value.unwrap();
        let loss = limits.designs[0].criterion_loss.unwrap();
        assert!(close(loss, free.baseline.value.unwrap() - value, 1e-12));
        let at = |time: f64| {
            limits.designs[0]
                .below_limit
                .iter()
                .find(|row| row.time == Some(time))
                .unwrap()
                .expected_fraction
        };
        if lloq < 1e-3 {
            // Not inert: the additive error takes a few late values below zero.
            assert!(at(12.0) < 0.1 && loss >= 0.0, "{limits:?}");
        } else {
            assert!(at(12.0) > 0.0 && at(12.0) >= at(6.0), "{limits:?}");
            assert!(loss > 0.0, "{loss}");
        }
        assert!(value <= last, "a higher limit reports less");
        last = value;
    }
}

/// The quadrature operator carries its own name, is compared with itself with every value reported,
/// and says at each design how far its scores' mean moves an estimate.
#[test]
fn a_design_under_limits_by_quadrature_is_named_and_measured() {
    let quadrature = |nodes: usize| {
        let mut operator = under_limits(64);
        operator["kind"] = json!("adaptive_gauss_hermite_expected_under_declared_limits");
        operator["nodes_per_dimension"] = json!(nodes);
        operator
    };
    let shift = |operator| {
        let report = run(with_limits(request(operator), 2.5, &["s3", "s4"])).unwrap();
        let limits = report.reporting_limits.unwrap();
        assert_eq!(limits.score_shifts[0].design, "baseline");
        (
            report.information.operator,
            limits.every_value_reported_operator,
            limits.score_shifts[0].largest.clone().unwrap(),
        )
    };
    let (name, every, by_nodes) = shift(quadrature(5));
    assert_eq!(
        name,
        "adaptive_gauss_hermite_expected_information_under_declared_limits/score_outer_product"
    );
    assert_eq!(
        every,
        "adaptive_gauss_hermite_expected_information/score_outer_product"
    );
    let (_, _, laplace) = shift(under_limits(64));
    assert_ne!(by_nodes, laplace);
    assert!(by_nodes.monte_carlo_error > 0.0);
    refused(
        with_limits(request(quadrature(1)), 2.5, &["s4"]),
        "at least 2",
    );
    refused(request(quadrature(3)), "needs a sample with a declared");
}

/// A simulated study reports each limited sample as it was drawn: its value at or above the limit,
/// the event below it otherwise. A limit no value falls below gives the study without one, bit for
/// bit, jittered times included; a study whose every limited record stayed the template's event
/// would give each replicate the same estimates.
#[test]
fn a_simulated_study_under_limits_reports_what_was_drawn() {
    let study = |operator, lloq: Option<f64>, timing: bool| {
        let mut request = request(operator);
        request["simulation_estimation"] = json!({
            "replicates": 3, "seed": 51, "start_multiplier": 1.1, "max_iterations": 12, "level": 0.95
        });
        if timing {
            request["simulation_estimation"]["timing"] = json!({"half_width": 0.2});
        }
        if let Some(lloq) = lloq {
            request = with_limits(request, lloq, &["s2", "s4"]);
        }
        let report = run(request).unwrap();
        let study = report.simulation_estimation.unwrap();
        let replicates = study.designs[0].replicates.clone();
        assert_eq!(replicates.len(), 3);
        replicates
            .into_iter()
            .map(|r| r.estimates.expect("every replicate has estimates"))
            .collect::<Vec<_>>()
    };
    for timing in [false, true] {
        let free = study(laplace("score_outer_product"), None, timing);
        let inert = study(under_limits(8), Some(1e-9), timing);
        assert_eq!(free, inert, "timing: {timing}");
        let limited = study(under_limits(8), Some(1.5), timing);
        assert_ne!(limited, free);
        assert!(limited[0] != limited[1] && limited[1] != limited[2]);
    }
}

/// A limit is never read by an operator that would ignore it, never converted and never optional
/// for the one that reads it.
#[test]
fn declared_limits_and_their_operator_come_together() {
    let limited = |operator| with_limits(request(operator), 0.5, &["s4"]);
    refused(
        limited(laplace("score_outer_product")),
        "laplace_expected_under_declared_limits",
    );
    refused(
        limited(first_order()),
        "laplace_expected_under_declared_limits",
    );
    refused(request(under_limits(8)), "needs a sample with a declared");
    let mut unit = limited(under_limits(8));
    unit["design"]["groups"][0]["samples"][3]["lloq"]["unit"] = json!("ng/mL");
    refused(unit, "never converted");
    let mut comparator = request(laplace("score_outer_product"));
    comparator["information"]["comparators"] = json!([under_limits(8)]);
    refused(comparator, "needs a sample with a declared");
}

/// The searched criterion under limits moves a late sample to where the assay reads it.
#[test]
fn a_search_under_limits_keeps_its_bits_across_threads_and_moves_from_the_limit() {
    let mut search = with_limits(request(under_limits(48)), 1.0, &["s4"]);
    search["design"]["groups"][0]["samples"][3]["windows"] = json!([[7.0, 24.0]]);
    search["search"]["mode"] = json!({"kind": "optimize"});
    search["search"]["max_iterations"] = json!(6);
    let at = |threads| {
        let (package, template) = load();
        let request: ExperimentalDesignRequest = serde_json::from_value(search.clone()).unwrap();
        run_experimental_design(
            &package,
            &template,
            &request,
            &RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            },
        )
        .unwrap()
    };
    let one = at(1);
    let eight = at(8);
    assert_eq!(one.selected, eight.selected);
    assert_eq!(one.reporting_limits, eight.reporting_limits);
    let selected = one.selected.as_ref().unwrap();
    assert!(
        selected.value.unwrap() >= one.baseline.value.unwrap(),
        "{:?} {:?}",
        selected.value,
        one.baseline.value
    );
}
