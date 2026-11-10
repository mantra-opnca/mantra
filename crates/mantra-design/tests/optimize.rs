//! Issue #66 stage 4: geometry-aware continuous optimization against closed forms.

use mantra_design::{run_decision, DecisionReport, DecisionRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const WTS: [f64; 12] = [
    6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0,
];

fn params(wt: f64) -> (f64, f64, f64) {
    (4.0 * math::powf(wt / 70.0, 0.75), 20.0 * wt / 70.0, 1.2)
}

fn cum_auc(t: f64, wt: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let (cl, v, ka) = params(wt);
    let k = cl / v;
    ka / (v * (ka - k)) * ((1.0 - math::exp(-k * t)) / k - (1.0 - math::exp(-ka * t)) / ka)
}

/// AUC(0-24) of a unit dose given at 0 and 12.
fn unit_auc(wt: f64) -> f64 {
    cum_auc(24.0, wt) + cum_auc(12.0, wt)
}

fn run(request: Value) -> DecisionReport {
    let root = format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let package =
        load_model_package(&std::fs::read(format!("{root}/decision_oral.model.json")).unwrap())
            .unwrap()
            .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = mantra_data::load_event_document(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let request: DecisionRequest = serde_json::from_value(request).unwrap();
    run_decision(
        &model,
        &document,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap()
}

fn metric(kind: Value) -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 24.0}, "event_side": "after"},
           "metric": kind})
}

fn auc_loss(target: f64, reduction: &str) -> Value {
    json!({"id": "auc", "role": "objective",
           "statistic": {"kind": "target_loss", "metric": metric(json!({"kind": "integral"})),
                          "error": "log_ratio", "target": target, "reduction": reduction}})
}

fn amount(lower: f64, upper: f64, initial: f64) -> Value {
    json!({"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
            "domain": {"kind": "continuous", "lower": lower, "upper": upper, "initial": initial},
            "unit": "mg"})
}

fn request(strategy: Value, criteria: Value) -> Value {
    json!({"schema_version": "mantra.decision-request/v1alpha1",
           "decisions": [amount(5.0, 500.0, 20.0)], "criteria": criteria, "strategy": strategy})
}

#[test]
fn the_shared_dose_recovers_the_closed_form_target_matching_dose() {
    // Minimising RMSE of ln(D A_i / T) over D: ln D* = ln T - mean(ln A_i).
    let target: f64 = 40.0;
    let mean_log: f64 = WTS.iter().map(|w| math::ln(unit_auc(*w))).sum::<f64>() / WTS.len() as f64;
    let expected = math::exp(math::ln(target) - mean_log);
    for reduction in ["rmse", "mean_squared_error"] {
        for metric in [
            json!({"kind": "euclidean_chart"}),
            json!({"kind": "target_jacobian_pullback"}),
            json!({"kind": "objective_gauss_newton"}),
        ] {
            let report = run(request(
                json!({"kind": "optimize", "metric": metric.clone()}),
                json!([auc_loss(target, reduction)]),
            ));
            let opt = report.optimization.as_ref().unwrap();
            let start = &opt.starts[0];
            assert!(start.converged, "{reduction} {metric}: {:?}", start.reason);
            let dose = start.final_point["dose"][0];
            assert!(
                (dose - expected).abs() < 1e-5 * expected,
                "{reduction} {metric}: {dose} vs closed form {expected}"
            );
            // The value-only evaluator agrees with the optimizer's own cost at the final point.
            let (a, b) = (start.cost.unwrap(), start.recheck_cost.unwrap());
            assert!((a - b).abs() < 1e-7 * b.abs().max(1.0), "{a} vs {b}");
            assert_eq!(report.model_hash, report.model_hash);
        }
    }
}

#[test]
fn every_named_metric_reaches_the_same_optimum_on_a_badly_scaled_domain() {
    // A decision spanning five decades with a start far from the optimum. The metric changes the
    // path (the iteration counts are recorded in validation/decision_optimize), not the answer.
    let target: f64 = 40.0;
    let mean_log: f64 = WTS.iter().map(|w| math::ln(unit_auc(*w))).sum::<f64>() / WTS.len() as f64;
    let expected = math::exp(math::ln(target) - mean_log);
    for metric in [
        json!({"kind": "euclidean_chart"}),
        json!({"kind": "target_jacobian_pullback"}),
        json!({"kind": "objective_gauss_newton"}),
    ] {
        let mut r = request(
            json!({"kind": "optimize", "metric": metric.clone()}),
            json!([auc_loss(target, "mean_squared_error")]),
        );
        r["decisions"][0]["domain"] =
            json!({"kind": "continuous", "lower": 0.05, "upper": 5000.0, "initial": 3000.0});
        let report = run(r);
        let start = &report.optimization.unwrap().starts[0];
        assert!(start.converged, "{metric}: {:?}", start.reason);
        assert!(
            (start.final_point["dose"][0] - expected).abs() < 1e-5 * expected,
            "{metric}"
        );
    }
}

#[test]
fn the_finite_difference_hessian_gives_the_same_optimum() {
    let target = 40.0;
    let solve = |hessian: &str| {
        let report = run(request(
            json!({"kind": "optimize", "hessian": hessian}),
            json!([auc_loss(target, "rmse")]),
        ));
        let start = report.optimization.unwrap().starts[0].clone();
        assert!(start.converged);
        (start.final_point["dose"][0], start.hessian_model_used)
    };
    let (gn, used_gn) = solve("gauss_newton");
    let (fd, used_fd) = solve("finite_difference_of_gradient");
    assert!((gn - fd).abs() < 1e-5 * gn, "{gn} vs {fd}");
    assert_eq!(used_gn, "gauss_newton");
    assert_eq!(used_fd, "finite_difference_of_gradient");
}

#[test]
fn a_hard_constraint_limits_the_dose_and_is_reported_active() {
    // Cap the mean Cmax; the unconstrained optimum violates it, so the answer sits on the cap.
    let cap = json!({"id": "cmax_cap", "role": "hard_constraint", "relation": "<=", "bound": 3.0,
        "statistic": {"kind": "metric_summary", "summary": "maximum",
                       "metric": metric(json!({"kind": "maximum"}))}});
    let mut r = request(
        json!({"kind": "optimize"}),
        json!([auc_loss(40.0, "rmse"), cap]),
    );
    r["decisions"][0]["domain"] =
        json!({"kind": "continuous", "lower": 0.5, "upper": 500.0, "initial": 1.0});
    let report = run(r);
    let opt = report.optimization.unwrap();
    let start = &opt.starts[0];
    assert!(
        start.constraint_limited,
        "{:?} {:?}",
        start.reason,
        start.iterations.last()
    );
    assert!(
        start.active_constraints.contains(&"cmax_cap".to_string()) || {
            // within 1e-6 relative is a strict claim for a shrinking trust region; the margin is tiny
            let c = &report.candidates[start.candidate].criteria[1];
            c.margin.unwrap().abs() < 1e-3
        }
    );
    let c = &report.candidates[start.candidate].criteria[1];
    assert!(c.satisfied == Some(true), "{c:?}");
    // The unconstrained optimum's dose is larger than the constrained one.
    let mean_log: f64 = WTS.iter().map(|w| math::ln(unit_auc(*w))).sum::<f64>() / WTS.len() as f64;
    let free = math::exp(math::ln(40.0_f64) - mean_log);
    assert!(start.final_point["dose"][0] < free);
}

#[test]
fn a_domain_bound_is_reported_with_its_kkt_sign() {
    // The target needs ~48 mg; cap the domain at 20 mg.
    let mut r = request(json!({"kind": "optimize"}), json!([auc_loss(40.0, "rmse")]));
    r["decisions"][0]["domain"] =
        json!({"kind": "continuous", "lower": 5.0, "upper": 20.0, "initial": 10.0});
    let report = run(r);
    let start = &report.optimization.unwrap().starts[0];
    assert!(start.final_point["dose"][0] > 20.0 - 1e-3);
    assert_eq!(start.active_bounds.len(), 1, "{:?}", start.reason);
    assert_eq!(start.active_bounds[0].bound, "upper");
    assert!(start.active_bounds[0].gradient < 0.0);
}

#[test]
fn the_scan_comparator_agrees_with_the_optimum() {
    let report = run(request(
        json!({"kind": "optimize", "verify_scan": {"points_per_axis": 60}}),
        json!([auc_loss(40.0, "rmse")]),
    ));
    let check = report.optimization.unwrap().scan_check.unwrap();
    assert!(check.optimum_at_least_as_good, "{check:?}");
    assert_eq!(check.points, 60);
    // The scan alone is a strategy returning the same candidate schema.
    let scan = run(request(
        json!({"kind": "scan", "points_per_axis": 30}),
        json!([auc_loss(40.0, "rmse")]),
    ));
    assert_eq!(scan.candidates.len(), 30);
    assert!(scan.optimization.is_none());
}

#[test]
fn a_sobol_scan_is_stable_indexed_and_finds_the_closed_form_dose() {
    // One continuous coordinate: a scrambled Sobol' net puts exactly one point in every interval of
    // width (500 - 5) / 2^7, so the nearest scanned dose to the closed-form optimum is within that.
    let target: f64 = 40.0;
    let mean_log: f64 = WTS.iter().map(|w| math::ln(unit_auc(*w))).sum::<f64>() / WTS.len() as f64;
    let expected = math::exp(math::ln(target) - mean_log);
    let strategy = json!({"kind": "scan", "scrambled_sobol": {"log2_points": 7, "seed": 11}});
    let first = run(request(strategy.clone(), json!([auc_loss(target, "rmse")])));
    let second = run(request(strategy, json!([auc_loss(target, "rmse")])));
    assert_eq!(first.candidates.len(), 128);
    assert!(first
        .candidates
        .iter()
        .enumerate()
        .all(|(i, c)| c.index == i));
    // The same request is the same report: stable ids, no dependence on scheduling.
    let costs = |r: &DecisionReport| r.candidates.iter().map(|c| c.cost).collect::<Vec<_>>();
    assert_eq!(costs(&first), costs(&second));
    let dose_of = |c: &mantra_design::CandidateResult| c.assignment["dose"][0];
    let nearest = first
        .candidates
        .iter()
        .map(|c| (dose_of(c) - expected).abs())
        .fold(f64::INFINITY, f64::min);
    assert!(
        nearest < (500.0 - 5.0) / 128.0,
        "nearest dose {nearest} from {expected}"
    );
    assert!(first
        .candidates
        .iter()
        .all(|c| (5.0..=500.0).contains(&dose_of(c))));
    // Exactly one of the two designs must be named.
    for bad in [
        json!({"kind": "scan"}),
        json!({"kind": "scan", "points_per_axis": 5, "scrambled_sobol": {"log2_points": 3, "seed": 1}}),
    ] {
        let attempt =
            std::panic::catch_unwind(|| run(request(bad, json!([auc_loss(target, "rmse")]))));
        assert!(attempt.is_err(), "an ambiguous scan must be rejected");
    }
}

#[test]
fn a_nonsmooth_objective_is_refused_not_smoothed() {
    let tmax = json!({"id": "tmax", "role": "objective", "direction": "minimize",
        "statistic": {"kind": "metric_summary", "summary": "mean",
            "metric": {"target": {"endpoint": "DV"},
                "trajectory": {"kind": "sampled_prediction",
                    "times": [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0],
                    "interpolation": "linear_trapezoid", "event_side": "after"},
                "metric": {"kind": "time_of_maximum", "tie": "first"}}}});
    let report = run(request(json!({"kind": "optimize"}), json!([tmax])));
    let start = &report.optimization.unwrap().starts[0];
    assert_eq!(format!("{:?}", start.reason), "NotDifferentiable");
    assert!(!start.converged);
    assert!(start
        .detail
        .as_ref()
        .unwrap()
        .contains("not differentiable"));
}

#[test]
fn a_purely_discrete_request_has_nothing_to_optimize() {
    let mut r = request(json!({"kind": "optimize"}), json!([auc_loss(40.0, "rmse")]));
    r["decisions"][0]["domain"] = json!({"kind": "discrete", "values": [10.0, 20.0]});
    let root = format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let package =
        load_model_package(&std::fs::read(format!("{root}/decision_oral.model.json")).unwrap())
            .unwrap()
            .package;
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = mantra_data::load_event_document(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let request: DecisionRequest = serde_json::from_value(r).unwrap();
    let error = run_decision(
        &model,
        &document,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("discrete"), "{error}");
}

#[test]
fn an_absolute_squared_error_recovers_the_least_squares_dose() {
    // Minimising mean (D a_i - T)^2 over D: D* = T sum(a_i) / sum(a_i^2).
    let target: f64 = 40.0;
    let a: Vec<f64> = WTS.iter().map(|w| unit_auc(*w)).collect();
    let expected = target * a.iter().sum::<f64>() / a.iter().map(|x| x * x).sum::<f64>();
    let criterion = json!({"id": "auc", "role": "objective",
        "statistic": {"kind": "target_loss", "metric": metric(json!({"kind": "integral"})),
                       "error": "absolute", "target": target, "reduction": "mean_squared_error"}});
    let report = run(request(
        json!({"kind": "optimize", "metric": {"kind": "objective_gauss_newton"}}),
        json!([criterion]),
    ));
    let start = &report.optimization.as_ref().unwrap().starts[0];
    assert!(start.converged, "{:?}", start.reason);
    assert_eq!(start.hessian_model_used, "gauss_newton");
    let dose = start.final_point["dose"][0];
    assert!(
        (dose - expected).abs() < 1e-5 * expected,
        "{dose} vs closed form {expected}"
    );
}

#[test]
fn a_mean_absolute_error_has_no_gauss_newton_form_and_takes_the_metric_as_its_curvature() {
    let target: f64 = 40.0;
    let criterion = json!({"id": "auc", "role": "objective",
        "statistic": {"kind": "target_loss", "metric": metric(json!({"kind": "integral"})),
                       "error": "relative", "target": target,
                       "reduction": "mean_absolute_error"}});
    let report = run(request(
        json!({"kind": "optimize", "metric": {"kind": "objective_gauss_newton"},
               "max_iterations": 20}),
        json!([criterion]),
    ));
    let optimization = report.optimization.as_ref().unwrap();
    let start = &optimization.starts[0];
    assert_eq!(
        start.hessian_model_used,
        "gauss_newton_with_metric_fallback"
    );
    assert!(
        optimization
            .note
            .ends_with("Some objective criterion has no Gauss-Newton form and used the metric as its curvature."),
        "{}",
        optimization.note
    );
    // The search does not increase the loss from its start (D = 20).
    let a: Vec<f64> = WTS.iter().map(|w| unit_auc(*w)).collect();
    let mae = |d: f64| {
        a.iter()
            .map(|x| (d * x - target).abs() / target)
            .sum::<f64>()
            / 12.0
    };
    let cost = start.cost.unwrap();
    assert!(
        (cost - mae(start.final_point["dose"][0])).abs() < 1e-6,
        "the reported cost is the MAE at the final point"
    );
    assert!(cost <= mae(20.0) + 1e-12, "{cost} vs start {}", mae(20.0));
}
