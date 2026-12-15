//! Issue #66 stage 5: uncertainty-aware decisions against closed forms computed here, with real
//! parameter draws from a #24 uncertainty report (`validation/simulation`).

use mantra_design::{
    decision_sensitivities_with, run_decision_with, DecisionReport, DecisionRequest,
    UncertaintyInputs,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

fn root() -> String {
    format!("{}/../..", env!("CARGO_MANIFEST_DIR"))
}

fn package(path: &str) -> mantra_model::ModelPackage {
    load_model_package(&std::fs::read(format!("{}/{path}", root())).unwrap())
        .unwrap()
        .package
}

fn events() -> (
    mantra_data::CanonicalEventDocument,
    mantra_data::SegmentedPopulation,
) {
    let document = mantra_data::load_event_document(
        &std::fs::read(format!(
            "{}/fixtures/one_compartment_oral.events.json",
            root()
        ))
        .unwrap(),
    )
    .unwrap()
    .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    (document, population)
}

const MODEL: &str = "validation/geometric_uncertainty/fixtures/positive_initial.model.json";

fn draws(
    fail: Option<usize>,
) -> (
    mantra_engine::derived_metrics::ParameterDraws,
    Vec<[f64; 3]>,
) {
    let (_, population) = events();
    let report: mantra_fit::ParameterUncertaintyReport = serde_json::from_slice(
        &std::fs::read(format!(
            "{}/validation/simulation/reports/parameter_uncertainty_source.json",
            root()
        ))
        .unwrap(),
    )
    .unwrap();
    let raw: Value = serde_json::from_slice(
        &std::fs::read(format!(
            "{}/validation/simulation/reports/parameter_uncertainty_source.json",
            root()
        ))
        .unwrap(),
    )
    .unwrap();
    let natural: Vec<[f64; 3]> = raw["draws"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            let n = d["natural_values"].as_array().unwrap();
            [
                n[0].as_f64().unwrap(),
                n[1].as_f64().unwrap(),
                n[2].as_f64().unwrap(),
            ]
        })
        .collect();
    let mut d = mantra_fit::parameter_draws_from_uncertainty_report(
        &package(MODEL),
        &population,
        &report,
        None,
        false,
    )
    .unwrap();
    if let Some(i) = fail {
        d.draws[i].model = Err("the provider could not evaluate this draw".into());
    }
    (d, natural)
}

fn cum_auc(t: f64, [cl, v, ka]: [f64; 3]) -> f64 {
    let k = cl / v;
    ka / (v * (ka - k)) * ((1.0 - math::exp(-k * t)) / k - (1.0 - math::exp(-ka * t)) / ka)
}

const TARGET: f64 = 40.0;

fn metric(kind: Value) -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 24.0}, "event_side": "after"},
           "metric": kind})
}

fn loss(reduction: &str) -> Value {
    json!({"id": "auc", "role": "objective",
           "statistic": {"kind": "target_loss", "metric": metric(json!({"kind": "integral"})),
                          "error": "log_ratio", "target": TARGET, "reduction": reduction}})
}

fn request(
    treatment: &str,
    robustness: Value,
    strategy: Value,
    domain: Value,
    criteria: Value,
) -> DecisionRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                        "domain": domain, "unit": "mg"}],
        "criteria": criteria,
        "parameter_treatment": treatment,
        "robustness": robustness,
        "strategy": strategy,
        "population": {"kind": "typical"}
    }))
    .unwrap()
}

fn run(
    request: &DecisionRequest,
    inputs: &UncertaintyInputs,
    threads: Option<usize>,
) -> mantra_types::Result<DecisionReport> {
    let (document, population) = events();
    let package = package(MODEL);
    let hash = package.semantic_hash().unwrap();
    let plan: ExecutableModelPlan = package.compile().unwrap();
    let _ = population;
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    run_decision_with(&plan, &document, request, &policy, &hash, inputs)
}

fn discrete(values: &[f64]) -> Value {
    json!({"kind": "discrete", "values": values})
}

fn per_world_losses(natural: &[[f64; 3]], dose: f64) -> Vec<f64> {
    natural
        .iter()
        .map(|p| math::ln(dose * cum_auc(24.0, *p) / TARGET).abs())
        .collect()
}

#[test]
fn expected_worst_and_cvar_aggregate_per_draw_losses_like_the_closed_form() {
    let (draws, natural) = draws(None);
    let inputs = UncertaintyInputs {
        draws: Some(draws),
        scenarios: Vec::new(),
    };
    let dose = 60.0;
    let mut losses = per_world_losses(&natural, dose);
    let mean = losses.iter().sum::<f64>() / losses.len() as f64;
    losses.sort_by(|a, b| b.total_cmp(a));
    let cvar = losses[..5].iter().sum::<f64>() / 5.0;
    for (treatment, robustness, expected) in [
        ("expected_over_parameter_draws", json!({}), mean),
        ("worst_case_over_draws", json!({}), losses[0]),
        (
            "worst_case_over_draws",
            json!({"tail_fraction": 0.25}),
            cvar,
        ),
    ] {
        let request = request(
            treatment,
            robustness.clone(),
            json!({"kind": "enumerate"}),
            discrete(&[dose]),
            json!([loss("rmse")]),
        );
        let report = run(&request, &inputs, None).unwrap();
        let criterion = &report.candidates[0].criteria[0];
        let value = criterion.value.unwrap();
        assert!(
            (value - expected).abs() < 1e-5 * expected.max(1e-3),
            "{treatment} {robustness}: {value} vs closed form {expected}"
        );
        assert_eq!(criterion.by_world.len(), 20);
        assert_eq!(report.provenance.worlds, 20);
        // Each world's own value is the closed-form per-draw loss.
        let per_world = per_world_losses(&natural, dose);
        for (world, want) in criterion.by_world.iter().zip(&per_world) {
            assert!((world.value.unwrap() - want).abs() < 1e-5 * want.max(1e-3));
        }
        let members = criterion.by_world.iter().filter(|w| w.in_aggregate).count();
        match (treatment, robustness.get("tail_fraction")) {
            ("expected_over_parameter_draws", _) => assert_eq!(members, 20),
            (_, None) => assert_eq!(members, 1),
            _ => assert_eq!(members, 5),
        }
    }
}

#[test]
fn a_failed_draw_stays_in_the_denominator_and_the_candidate_fails_explicitly() {
    let (draws, _) = draws(Some(3));
    let inputs = UncertaintyInputs {
        draws: Some(draws),
        scenarios: Vec::new(),
    };
    let request = request(
        "expected_over_parameter_draws",
        json!({}),
        json!({"kind": "enumerate"}),
        discrete(&[60.0]),
        json!([loss("rmse")]),
    );
    let report = run(&request, &inputs, None).unwrap();
    let candidate = &report.candidates[0];
    assert_eq!(format!("{:?}", candidate.status), "Failed");
    let criterion = &candidate.criteria[0];
    assert!(criterion
        .not_evaluable
        .as_ref()
        .unwrap()
        .contains("1 of 20 worlds"));
    assert_eq!(
        criterion
            .by_world
            .iter()
            .filter(|w| w.failure.is_some())
            .count(),
        1
    );
    assert_eq!(criterion.by_world.len(), 20);
}

#[test]
fn inputs_the_treatment_does_not_use_are_errors() {
    let (draws, _) = draws(None);
    let inputs = UncertaintyInputs {
        draws: Some(draws),
        scenarios: Vec::new(),
    };
    let point = request(
        "conditional_point_estimate",
        json!({}),
        json!({"kind": "enumerate"}),
        discrete(&[60.0]),
        json!([loss("rmse")]),
    );
    assert!(run(&point, &inputs, None)
        .unwrap_err()
        .to_string()
        .contains("ignored"));
    let missing = request(
        "expected_over_parameter_draws",
        json!({}),
        json!({"kind": "enumerate"}),
        discrete(&[60.0]),
        json!([loss("rmse")]),
    );
    assert!(run(&missing, &UncertaintyInputs::default(), None)
        .unwrap_err()
        .to_string()
        .contains("outer parameter draws"));
}

#[test]
fn variability_draws_are_common_random_numbers_across_candidates_and_worlds() {
    // Linear PK: AUC(200 mg) = 2 AUC(100 mg) in *every* realisation, so the ratio of the two
    // candidates' population-mean AUC is exactly 2 only if both saw the same latent draws.
    let (draws, _) = draws(None);
    let inputs = UncertaintyInputs {
        draws: Some(draws),
        scenarios: Vec::new(),
    };
    let mean_auc = json!({"id": "auc", "role": "objective", "direction": "minimize",
        "statistic": {"kind": "metric_summary", "summary": "mean",
                       "metric": metric(json!({"kind": "integral"}))}});
    let mut request = request(
        "expected_over_parameter_draws",
        json!({}),
        json!({"kind": "enumerate"}),
        discrete(&[100.0, 200.0]),
        json!([mean_auc]),
    );
    request.population = serde_json::from_value(json!({
        "kind": "parameter_uncertainty", "variability_draws": 8, "quantiles": [], "seed": 20260928
    }))
    .unwrap();
    let report = run(&request, &inputs, None).unwrap();
    let (a, b) = (
        report.candidates[0].criteria[0].value.unwrap(),
        report.candidates[1].criteria[0].value.unwrap(),
    );
    assert!((b / a - 2.0).abs() < 1e-6, "ratio {}", b / a);
    // The same run on 1 and 4 threads is bitwise identical.
    let serial = run(&request, &inputs, Some(1)).unwrap();
    let parallel = run(&request, &inputs, Some(4)).unwrap();
    for (s, p) in serial.candidates.iter().zip(&parallel.candidates) {
        assert_eq!(
            s.criteria[0].value.unwrap().to_bits(),
            p.criteria[0].value.unwrap().to_bits()
        );
    }
}

#[test]
fn draw_and_reoptimize_recovers_each_worlds_closed_form_optimum() {
    let (draws, natural) = draws(None);
    let inputs = UncertaintyInputs {
        draws: Some(draws),
        scenarios: Vec::new(),
    };
    let domain = json!({"kind": "continuous", "lower": 1.0, "upper": 2000.0, "initial": 50.0});
    let request = request(
        "expected_over_parameter_draws",
        json!({"reoptimize_per_world": true}),
        json!({"kind": "optimize"}),
        domain,
        json!([loss("mean_squared_error")]),
    );
    let report = run(&request, &inputs, None).unwrap();
    // The expected-loss optimum: ln D* = ln T - mean_w ln A_w.
    let logs: Vec<f64> = natural
        .iter()
        .map(|p| math::ln(cum_auc(24.0, *p)))
        .collect();
    let mean_log = logs.iter().sum::<f64>() / logs.len() as f64;
    let main = math::exp(math::ln(TARGET) - mean_log);
    let start = &report.optimization.as_ref().unwrap().starts[0];
    assert!(start.converged, "{:?}", start.reason);
    assert!((start.final_point["dose"][0] - main).abs() < 1e-4 * main);
    let re = report.reoptimization.as_ref().unwrap();
    assert_eq!(re.evaluated_worlds, 20);
    assert_eq!(re.failed_worlds, 0);
    // Each draw's own optimum is T / A_w exactly.
    for (world, p) in re.worlds.iter().zip(&natural) {
        let want = TARGET / cum_auc(24.0, *p);
        let got = world.selected.as_ref().unwrap()["dose"][0];
        assert!(
            (got - want).abs() < 1e-4 * want,
            "{}: {got} vs {want}",
            world.world
        );
        assert!(world.regret.unwrap() >= -1e-9);
    }
    // The empirical spread of the optimum equals the spread of the closed-form per-draw optima.
    let wants: Vec<f64> = natural.iter().map(|p| TARGET / cum_auc(24.0, *p)).collect();
    let mean = wants.iter().sum::<f64>() / wants.len() as f64;
    let sd = (wants.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / wants.len() as f64).sqrt();
    let summary = &re.coordinate_summaries[0];
    assert!((summary.mean - mean).abs() < 1e-4 * mean);
    assert!((summary.standard_deviation - sd).abs() < 1e-3 * sd);
    assert!(re.regret.mean.unwrap() > 0.0);
    assert!(report.decision_covariance.is_none(), "not requested");
}

#[test]
fn a_discrete_reoptimization_reports_selection_frequencies_and_no_covariance() {
    let (draws, natural) = draws(None);
    let inputs = UncertaintyInputs {
        draws: Some(draws),
        scenarios: Vec::new(),
    };
    let grid: Vec<f64> = (1..=24).map(|k| f64::from(k) * 5.0).collect();
    let request = request(
        "expected_over_parameter_draws",
        json!({"reoptimize_per_world": true}),
        json!({"kind": "enumerate"}),
        discrete(&grid),
        json!([loss("rmse")]),
    );
    let report = run(&request, &inputs, None).unwrap();
    let re = report.reoptimization.unwrap();
    let total: usize = re.selection_frequencies.iter().map(|f| f.count).sum();
    assert_eq!(total, 20);
    let fractions: f64 = re.selection_frequencies.iter().map(|f| f.fraction).sum();
    assert!((fractions - 1.0).abs() < 1e-12);
    // Independent per-draw best grid value.
    let mut want: std::collections::BTreeMap<u64, usize> = Default::default();
    for p in &natural {
        let best = grid
            .iter()
            .copied()
            .min_by(|a, b| {
                let f = |d: f64| math::ln(d * cum_auc(24.0, *p) / TARGET).abs();
                f(*a).total_cmp(&f(*b))
            })
            .unwrap();
        *want.entry(best.to_bits()).or_default() += 1;
    }
    for f in &re.selection_frequencies {
        let dose = f.assignment["dose"][0];
        assert_eq!(want[&dose.to_bits()], f.count, "dose {dose}");
    }
    assert!(report.decision_covariance.is_none(), "not requested");
}

#[test]
fn expected_gradient_matches_a_finite_difference_of_the_aggregate() {
    let (draws, _) = draws(None);
    let inputs = UncertaintyInputs {
        draws: Some(draws),
        scenarios: Vec::new(),
    };
    let request = request(
        "expected_over_parameter_draws",
        json!({}),
        json!({"kind": "optimize"}),
        json!({"kind": "continuous", "lower": 1.0, "upper": 2000.0, "initial": 30.0}),
        json!([loss("mean_squared_error")]),
    );
    let (document, _) = events();
    let package = package(MODEL);
    let hash = package.semantic_hash().unwrap();
    let plan = package.compile().unwrap();
    let at = |d: f64| {
        decision_sensitivities_with(
            &plan,
            &document,
            &request,
            Some(&[("dose".to_string(), vec![d])].into_iter().collect()),
            &RuntimePolicy::default(),
            &hash,
            &inputs,
        )
        .unwrap()
    };
    let g = at(30.0).criteria[0].gradient[0];
    let h = 1e-3;
    let fd = (at(30.0 + h).criteria[0].value.unwrap() - at(30.0 - h).criteria[0].value.unwrap())
        / (2.0 * h);
    assert!((g - fd).abs() < 1e-6 * fd.abs().max(1e-3), "{g} vs {fd}");
}

#[test]
fn a_scenario_set_weights_structural_alternatives_and_minimax_takes_the_worst() {
    let scenario_a = package("fixtures/one_compartment_oral.model.json");
    let (_, population) = events();
    let plan_a = scenario_a.compile().unwrap();
    let plan_b = package(MODEL).compile().unwrap();
    let param = |m: &mantra_model::ModelPackage| -> [f64; 3] {
        let get = |id: &str| {
            m.scientific_model
                .parameters
                .iter()
                .find(|p| p.id.0 == id)
                .unwrap()
                .value
        };
        [get("CL"), get("V"), get("Ka")]
    };
    let pa = param(&scenario_a);
    let pb = param(&package(MODEL));
    let _ = population;
    let dose = 60.0;
    let la = math::ln(dose * cum_auc(24.0, pa) / TARGET).abs();
    let lb = math::ln(dose * cum_auc(24.0, pb) / TARGET).abs();
    let inputs = UncertaintyInputs {
        draws: None,
        scenarios: vec![("alpha".into(), plan_a), ("beta".into(), plan_b)],
    };
    for (rule, expected) in [
        ("weighted_mean", 0.7 * la + 0.3 * lb),
        ("minimax", la.max(lb)),
    ] {
        let request = request(
            "scenario_set",
            json!({"scenarios": [{"id": "alpha", "weight": 7.0}, {"id": "beta", "weight": 3.0}],
                    "scenario_rule": rule}),
            json!({"kind": "enumerate"}),
            discrete(&[dose]),
            json!([loss("rmse")]),
        );
        let report = run(&request, &inputs, None).unwrap();
        let value = report.candidates[0].criteria[0].value.unwrap();
        assert!(
            (value - expected).abs() < 1e-5 * expected,
            "{rule}: {value} vs {expected}"
        );
    }
}

/// The fitted point's natural `[CL, V, ka]`: each fixed effect is a positive parameter in the log
/// chart, so it is the exponential of the plan's coordinates.
fn fitted_natural() -> [f64; 3] {
    let plan = package(MODEL).compile().unwrap();
    let coordinates = plan.fixed_coordinates();
    assert_eq!(
        coordinates.len(),
        3,
        "the fixture's fixed effects are CL, V, ka"
    );
    [
        math::exp(coordinates[0]),
        math::exp(coordinates[1]),
        math::exp(coordinates[2]),
    ]
}

fn covariance_request(strategy: Value, domain: Value, robustness: Value) -> DecisionRequest {
    request(
        "expected_over_parameter_draws",
        robustness,
        strategy,
        domain,
        json!([loss("mean_squared_error")]),
    )
}

#[test]
#[allow(clippy::needless_range_loop)]
fn the_delta_covariance_matches_the_closed_form_implicit_function_and_the_empirical_spread() {
    let (draws, natural) = draws(None);
    let inputs = UncertaintyInputs {
        draws: Some(draws),
        scenarios: Vec::new(),
    };
    let report = run(
        &covariance_request(
            json!({"kind": "optimize"}),
            json!({"kind": "continuous", "lower": 1.0, "upper": 2000.0, "initial": 50.0}),
            json!({"reoptimize_per_world": true, "decision_covariance": true}),
        ),
        &inputs,
        None,
    )
    .unwrap();
    let covariance = report.decision_covariance.as_ref().unwrap();
    assert_eq!(covariance.status, "computed", "{:?}", covariance.reasons);
    let result = covariance.result.as_ref().unwrap();

    // Independent reference. With one shared dose and the squared log-ratio loss the fitted-point
    // optimum solves ln(D A(theta)) = ln T, so D* = T / A(theta) and, in the log chart of each
    // fixed effect, dD*/dcoordinate_k = -D* d ln A / d coordinate_k (a central difference of the
    // closed-form AUC written here, never of MANTRA's own gradient).
    let fitted = fitted_natural();
    let optimum = TARGET / cum_auc(24.0, fitted);
    assert!((result.optimum["dose"][0] - optimum).abs() < 1e-4 * optimum);
    let log_auc = |shift: [f64; 3]| {
        math::ln(cum_auc(
            24.0,
            [
                fitted[0] * math::exp(shift[0]),
                fitted[1] * math::exp(shift[1]),
                fitted[2] * math::exp(shift[2]),
            ],
        ))
    };
    let h = 1e-5;
    let jacobian: Vec<f64> = (0..3)
        .map(|k| {
            let mut up = [0.0; 3];
            let mut down = [0.0; 3];
            up[k] = h;
            down[k] = -h;
            -optimum * (log_auc(up) - log_auc(down)) / (2.0 * h)
        })
        .collect();
    let logs: Vec<[f64; 3]> = natural
        .iter()
        .map(|p| [math::ln(p[0]), math::ln(p[1]), math::ln(p[2])])
        .collect();
    let n = logs.len() as f64;
    let mean: Vec<f64> = (0..3)
        .map(|k| logs.iter().map(|l| l[k]).sum::<f64>() / n)
        .collect();
    let mut expected = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            let sigma = logs
                .iter()
                .map(|l| (l[a] - mean[a]) * (l[b] - mean[b]))
                .sum::<f64>()
                / n;
            expected += jacobian[a] * sigma * jacobian[b];
        }
    }
    for k in 0..3 {
        let got = result.jacobian[0][k];
        assert!(
            (got - jacobian[k]).abs() <= 2e-3 * (1.0 + jacobian[k].abs()),
            "dD*/dcoordinate_{k}: MANTRA {got} vs closed form {}",
            jacobian[k]
        );
    }
    let got = result.covariance[0][0];
    assert!(
        (got - expected).abs() <= 5e-3 * expected,
        "Var(D*): MANTRA {got} vs closed form {expected}"
    );
    assert!((result.standard_deviation[0] - expected.sqrt()).abs() <= 3e-3 * expected.sqrt());
    assert_eq!(result.draws, 20);
    assert!(result.hessian_condition >= 1.0);

    // The linearisation agrees with the empirical spread of the re-optimized optima.
    let empirical =
        report.reoptimization.as_ref().unwrap().coordinate_summaries[0].standard_deviation;
    assert!(
        (result.standard_deviation[0] - empirical).abs() <= 0.1 * empirical,
        "delta SD {} vs empirical SD {empirical}",
        result.standard_deviation[0]
    );
}

#[test]
fn the_delta_covariance_is_refused_where_a_local_expansion_is_not_valid() {
    let inputs = |fail| {
        let (draws, _) = draws(fail);
        UncertaintyInputs {
            draws: Some(draws),
            scenarios: Vec::new(),
        }
    };
    let robustness = json!({"decision_covariance": true});
    let refusal = |report: DecisionReport| {
        let covariance = report.decision_covariance.expect("requested");
        assert_eq!(covariance.status, "refused");
        assert!(covariance.result.is_none(), "no fabricated matrix");
        covariance.reasons.join(" | ")
    };
    // A tablet grid has no derivative.
    let grid: Vec<f64> = (1..=24).map(|k| f64::from(k) * 5.0).collect();
    let reasons = refusal(
        run(
            &covariance_request(
                json!({"kind": "enumerate"}),
                discrete(&grid),
                robustness.clone(),
            ),
            &inputs(None),
            None,
        )
        .unwrap(),
    );
    assert!(reasons.contains("tablet grid"), "{reasons}");
    assert!(reasons.contains("not `optimize`"), "{reasons}");
    // An optimum on a decision bound: the active set changes the derivative.
    let fitted_optimum = TARGET / cum_auc(24.0, fitted_natural());
    let reasons = refusal(
        run(
            &covariance_request(
                json!({"kind": "optimize"}),
                json!({"kind": "continuous", "lower": 1.0, "upper": 0.5 * fitted_optimum,
                       "initial": 0.25 * fitted_optimum}),
                robustness.clone(),
            ),
            &inputs(None),
            None,
        )
        .unwrap(),
    );
    assert!(reasons.contains("bound"), "{reasons}");
    // A failed draw stays in the denominator: no covariance is estimated from the rest.
    let reasons = refusal(
        run(
            &covariance_request(
                json!({"kind": "optimize"}),
                json!({"kind": "continuous", "lower": 1.0, "upper": 2000.0, "initial": 50.0}),
                robustness.clone(),
            ),
            &inputs(Some(3)),
            None,
        )
        .unwrap(),
    );
    assert!(reasons.contains("failed draw"), "{reasons}");
}

fn refused_reasons(report: DecisionReport) -> Vec<String> {
    let covariance = report.decision_covariance.expect("requested");
    assert_eq!(covariance.status, "refused");
    assert!(covariance.result.is_none(), "no fabricated matrix");
    assert!(
        covariance.note.starts_with("No covariance is reported"),
        "{}",
        covariance.note
    );
    covariance.reasons
}

fn with_draws(count: Option<usize>) -> UncertaintyInputs {
    let (mut draws, _) = draws(None);
    if let Some(count) = count {
        draws.draws.truncate(count);
    }
    UncertaintyInputs {
        draws: Some(draws),
        scenarios: Vec::new(),
    }
}

fn continuous_dose() -> Value {
    json!({"kind": "continuous", "lower": 1.0, "upper": 2000.0, "initial": 50.0})
}

#[test]
fn every_structural_reason_a_covariance_is_refused_for_is_listed_together() {
    // A point estimate, a scan and two objectives under Pareto: four independent reasons, all
    // reported at once so that the caller does not fix them one rerun at a time.
    let mut request = covariance_request(
        json!({"kind": "scan", "points_per_axis": 3}),
        continuous_dose(),
        json!({"decision_covariance": true}),
    );
    request.parameter_treatment =
        serde_json::from_value(json!("conditional_point_estimate")).unwrap();
    request.combination = serde_json::from_value(json!({"kind": "pareto"})).unwrap();
    let mut second = serde_json::to_value(&request.criteria[0]).unwrap();
    second["id"] = json!("other");
    request
        .criteria
        .push(serde_json::from_value(second).unwrap());
    request.robustness.decision_covariance = true;
    let reasons = refused_reasons(run(&request, &UncertaintyInputs::default(), None).unwrap());
    let has = |needle: &str| reasons.iter().any(|r| r.contains(needle));
    assert!(has("the strategy is `scan`, not `optimize`"), "{reasons:?}");
    assert!(
        has("a lexicographic or Pareto combination has no single smooth cost"),
        "{reasons:?}"
    );
    assert!(
        has("parameter covariance comes from parameter draws"),
        "{reasons:?}"
    );
    // The continuous domain is not a tablet grid, so that reason is absent.
    assert!(!has("tablet grid"), "{reasons:?}");

    // The same request on a grid, enumerated: the strategy is named as `enumerate`.
    let grid: Vec<f64> = (1..=6).map(|k| f64::from(k) * 20.0).collect();
    let reasons = refused_reasons(
        run(
            &covariance_request(
                json!({"kind": "enumerate"}),
                discrete(&grid),
                json!({"decision_covariance": true}),
            ),
            &with_draws(None),
            None,
        )
        .unwrap(),
    );
    assert!(reasons
        .iter()
        .any(|r| r.contains("the strategy is `enumerate`, not `optimize`")));
    assert!(reasons
        .iter()
        .any(|r| r.contains("a discrete decision (a tablet grid) has no derivative")));
}

#[test]
fn one_draw_is_not_a_covariance() {
    let reasons = refused_reasons(
        run(
            &covariance_request(
                json!({"kind": "optimize"}),
                continuous_dose(),
                json!({"decision_covariance": true}),
            ),
            &with_draws(Some(1)),
            None,
        )
        .unwrap(),
    );
    assert_eq!(
        reasons,
        vec!["a covariance needs at least two parameter draws".to_string()]
    );
}

#[test]
fn an_optimum_that_did_not_converge_or_is_cut_off_by_a_constraint_is_not_an_isolated_interior_one()
{
    let robustness = json!({"decision_covariance": true});
    // One iteration from far away does not reach the optimum.
    let reasons = refused_reasons(
        run(
            &covariance_request(
                json!({"kind": "optimize", "max_iterations": 1}),
                json!({"kind": "continuous", "lower": 1.0, "upper": 2000.0, "initial": 2.0}),
                robustness.clone(),
            ),
            &with_draws(None),
            None,
        )
        .unwrap(),
    );
    assert!(
        reasons
            .iter()
            .any(|r| r.starts_with("the best start did not converge")
                && r.ends_with("the optimum is not located")),
        "{reasons:?}"
    );

    // A hard constraint that cuts the unconstrained optimum off: the optimizer, which does not
    // solve a constrained problem, ends infeasible, and there is no optimum to differentiate at.
    let fitted_optimum = TARGET / cum_auc(24.0, fitted_natural());
    let cap = metric(json!({"kind": "integral"}));
    let constrained = |role: &str, extra: Value| {
        let mut constraint = json!({"id": "cap", "role": role, "relation": "<=", "bound": 0.5 * TARGET,
            "statistic": {"kind": "metric_summary", "summary": "maximum", "metric": cap.clone()}});
        for (key, value) in extra.as_object().unwrap() {
            constraint[key] = value.clone();
        }
        let request = request(
            "expected_over_parameter_draws",
            robustness.clone(),
            json!({"kind": "optimize"}),
            json!({"kind": "continuous", "lower": 1.0, "upper": 2.0 * fitted_optimum,
                   "initial": 0.9 * fitted_optimum}),
            json!([loss("mean_squared_error"), constraint]),
        );
        refused_reasons(run(&request, &with_draws(None), None).unwrap())
    };
    assert_eq!(
        constrained("hard_constraint", json!({})),
        vec!["the fitted-point optimization selected no feasible decision".to_string()]
    );
    // A soft constraint is a penalty: the minimizer of the penalised loss sits at the kink of the
    // penalty, where the cost is not differentiable, so the search does not locate an optimum.
    assert_eq!(
        constrained("soft_constraint", json!({"weight": 1.0, "scale": 1.0})),
        vec![
            "the best start did not converge (NotDifferentiable): the optimum is not located"
                .to_string()
        ]
    );
}
