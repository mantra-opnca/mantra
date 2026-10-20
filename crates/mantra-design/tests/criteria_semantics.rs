//! What each criterion statistic, role and combination rule computes, against closed forms of the
//! one-compartment oral model of `validation/decision`. A subject's AUC(0-12) under a dose `d` at
//! 0 h (the second dose, at 12 h, adds nothing to it) is `d * A(wt)` with the unit-dose AUC `A`
//! below, so every criterion value is a hand computation over twelve known subjects.

use mantra_design::{
    run_decision, CandidateStatus, DecisionReport, DecisionRequest, SelectionStatus,
};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const WTS: [f64; 12] = [
    6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0,
];

fn unit_auc(wt: f64) -> f64 {
    let (cl, v, ka) = (4.0 * math::powf(wt / 70.0, 0.75), 20.0 * wt / 70.0, 1.2);
    let k = cl / v;
    let t = 12.0;
    ka / (v * (ka - k)) * ((1.0 - math::exp(-k * t)) / k - (1.0 - math::exp(-ka * t)) / ka)
}

fn aucs(dose: f64) -> Vec<f64> {
    WTS.iter().map(|w| dose * unit_auc(*w)).collect()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn close(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-6 * want.abs().max(1e-3),
        "{got} vs closed form {want}"
    );
}

fn run(request: Value) -> mantra_types::Result<DecisionReport> {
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
}

fn metric() -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
           "metric": {"kind": "integral"}})
}

fn loss(id: &str, role: &str, error: &str, target: f64, reduction: &str) -> Value {
    json!({"id": id, "role": role,
           "statistic": {"kind": "target_loss", "metric": metric(), "error": error,
                          "target": target, "reduction": reduction}})
}

fn stat(id: &str, role: &str, summary: &str, extra: Value) -> Value {
    let mut criterion = json!({"id": id, "role": role,
        "statistic": {"kind": "metric_summary", "summary": summary, "metric": metric()}});
    for (key, value) in extra.as_object().unwrap() {
        criterion[key] = value.clone();
    }
    criterion
}

fn request(doses: &[f64], criteria: Vec<Value>, combination: Value) -> Value {
    json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                        "domain": {"kind": "discrete", "values": doses}, "unit": "mg"}],
        "criteria": criteria,
        "combination": combination,
        "strategy": {"kind": "enumerate"}
    })
}

fn value_of(report: &DecisionReport, candidate: usize, id: &str) -> f64 {
    report.candidates[candidate]
        .criteria
        .iter()
        .find(|c| c.id == id)
        .unwrap()
        .value
        .unwrap()
}

#[test]
fn summaries_and_error_reductions_over_the_population_match_the_hand_computation() {
    let a = aucs(20.0);
    let target = mean(&a);
    let errors: Vec<f64> = a.iter().map(|x| x - target).collect();
    assert!(errors.iter().any(|e| *e > 0.0) && errors.iter().any(|e| *e < 0.0));
    let report = run(request(
        &[20.0],
        vec![
            loss("rmse", "objective", "absolute", target, "rmse"),
            loss("mse", "report", "absolute", target, "mean_squared_error"),
            loss("mae", "report", "absolute", target, "mean_absolute_error"),
            loss("relative", "report", "relative", target, "rmse"),
            loss(
                "logratio",
                "report",
                "log_ratio",
                target,
                "mean_absolute_error",
            ),
            stat("min", "report", "minimum", json!({})),
            stat("max", "report", "maximum", json!({})),
            stat("mean", "report", "mean", json!({})),
            stat("median", "report", "median", json!({})),
        ],
        json!({"kind": "constrained_objective"}),
    ))
    .unwrap();
    let n = errors.len() as f64;
    close(
        value_of(&report, 0, "rmse"),
        (errors.iter().map(|e| e * e).sum::<f64>() / n).sqrt(),
    );
    close(
        value_of(&report, 0, "mse"),
        errors.iter().map(|e| e * e).sum::<f64>() / n,
    );
    close(
        value_of(&report, 0, "mae"),
        errors.iter().map(|e| e.abs()).sum::<f64>() / n,
    );
    close(
        value_of(&report, 0, "relative"),
        (errors.iter().map(|e| (e / target).powi(2)).sum::<f64>() / n).sqrt(),
    );
    close(
        value_of(&report, 0, "logratio"),
        a.iter().map(|x| math::ln(x / target).abs()).sum::<f64>() / n,
    );
    close(
        value_of(&report, 0, "min"),
        a.iter().cloned().fold(f64::INFINITY, f64::min),
    );
    close(
        value_of(&report, 0, "max"),
        a.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    );
    close(value_of(&report, 0, "mean"), mean(&a));
    // Twelve subjects: the median is the mean of the sixth and seventh order statistics.
    close(value_of(&report, 0, "median"), median(&a));
    let criterion = &report.candidates[0].criteria[0];
    assert_eq!(criterion.denominators.requested, 12);
    assert_eq!(criterion.denominators.evaluated, 12);
    assert_eq!(criterion.denominators.failed, 0);
    assert_eq!(criterion.denominators.summarised, 12);
}

#[test]
fn the_median_of_an_odd_scope_is_its_middle_order_statistic() {
    let a = aucs(20.0);
    let subjects = ["child-02", "child-05", "child-11"];
    let report = run(request(
        &[20.0],
        vec![
            loss("obj", "objective", "log_ratio", 12.0, "rmse"),
            stat(
                "median",
                "report",
                "median",
                json!({"scope": {"kind": "subjects", "subjects": subjects}}),
            ),
        ],
        json!({"kind": "constrained_objective"}),
    ))
    .unwrap();
    // child-02, child-05 and child-11 weigh 9, 22 and 64 kg.
    let picked = [a[1], a[4], a[10]];
    close(value_of(&report, 0, "median"), median(&picked));
    assert_eq!(report.candidates[0].criteria[1].denominators.requested, 3);
}

#[test]
fn a_joint_attainment_is_the_fraction_where_every_condition_holds_and_a_band_scope_selects_by_covariate(
) {
    let a = aucs(20.0);
    let lo = median(&a) * 0.8;
    let hi = median(&a) * 1.25;
    let condition = |relation: &str, value: f64| json!({"metric": metric(), "relation": relation, "value": value});
    let attainment = |id: &str, conditions: Vec<Value>| {
        json!({"id": id, "role": "report",
               "statistic": {"kind": "attainment", "conditions": conditions}})
    };
    let mut request = request(
        &[20.0],
        vec![
            loss("obj", "objective", "log_ratio", 12.0, "rmse"),
            attainment("above", vec![condition(">=", lo)]),
            attainment("below", vec![condition("<=", hi)]),
            attainment("both", vec![condition(">=", lo), condition("<=", hi)]),
        ],
        json!({"kind": "constrained_objective"}),
    );
    let fraction =
        |keep: &dyn Fn(f64) -> bool| a.iter().filter(|x| keep(**x)).count() as f64 / a.len() as f64;
    let report = run(request.clone()).unwrap();
    let above = fraction(&|x| x >= lo);
    let below = fraction(&|x| x <= hi);
    let both = fraction(&|x| x >= lo && x <= hi);
    assert_eq!(value_of(&report, 0, "above"), above);
    assert_eq!(value_of(&report, 0, "below"), below);
    assert_eq!(value_of(&report, 0, "both"), both);
    // The joint rate is not the product of the marginals: AUC falls with weight, so the two
    // conditions are strongly dependent and the joint rate is strictly smaller than either.
    assert!(both < above && both < below);
    assert!((both - above * below).abs() > 0.05);

    // A band scope reads only the subjects the banded decision puts in that band: weights >= 30
    // are the last six (35 ... 70 kg).
    request["decisions"][0]["bands"] = json!({"covariate": "WT", "cutpoints": [30.0]});
    request["decisions"][0]["domain"]["values"] = json!([20.0]);
    request["criteria"].as_array_mut().unwrap().push(stat(
        "heavy_max",
        "report",
        "maximum",
        json!({"scope": {"kind": "band", "decision": "dose", "index": 1}}),
    ));
    request["criteria"].as_array_mut().unwrap().push(stat(
        "light_min",
        "report",
        "minimum",
        json!({"scope": {"kind": "band", "decision": "dose", "index": 0}}),
    ));
    let report = run(request).unwrap();
    close(
        value_of(&report, 0, "heavy_max"),
        a[6..].iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    );
    close(
        value_of(&report, 0, "light_min"),
        a[..6].iter().cloned().fold(f64::INFINITY, f64::min),
    );
    let heavy = report.candidates[0]
        .criteria
        .iter()
        .find(|c| c.id == "heavy_max")
        .unwrap();
    assert_eq!(heavy.denominators.requested, 6);
}

#[test]
fn a_dose_tag_scope_selects_the_subjects_carrying_the_level() {
    let a = aucs(20.0);
    let report = run(request(
        &[20.0],
        vec![
            loss("obj", "objective", "log_ratio", 12.0, "rmse"),
            stat(
                "light_mean",
                "report",
                "mean",
                json!({"scope": {"kind": "dose_tag", "tag": "GROUP", "level": "LIGHT"}}),
            ),
            stat(
                "heavy_mean",
                "report",
                "mean",
                json!({"scope": {"kind": "dose_tag", "tag": "GROUP", "level": "HEAVY"}}),
            ),
        ],
        json!({"kind": "constrained_objective"}),
    ))
    .unwrap();
    close(value_of(&report, 0, "light_mean"), mean(&a[..6]));
    close(value_of(&report, 0, "heavy_mean"), mean(&a[6..]));
}

#[test]
fn constraints_report_their_margin_and_the_active_and_tightest_ones_are_named() {
    let a = aucs(20.0);
    let floor = a.iter().cloned().fold(f64::INFINITY, f64::min);
    let ceiling = 3.0 * a.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let report = run(request(
        &[20.0],
        vec![
            loss("obj", "objective", "log_ratio", 12.0, "rmse"),
            // `>=` a bound one part in 1e8 under the smallest AUC itself: met, with a margin that
            // is zero to the 1e-6 relative tolerance of an active constraint.
            stat(
                "floor",
                "hard_constraint",
                "minimum",
                json!({"relation": ">=", "bound": floor * (1.0 - 1e-8)}),
            ),
            stat(
                "ceiling",
                "hard_constraint",
                "maximum",
                json!({"relation": "<=", "bound": ceiling}),
            ),
        ],
        json!({"kind": "constrained_objective"}),
    ))
    .unwrap();
    let candidate = &report.candidates[0];
    assert!(candidate.feasible);
    let floor_result = candidate.criteria.iter().find(|c| c.id == "floor").unwrap();
    assert_eq!(floor_result.satisfied, Some(true));
    // Positive (the bound is under the value) and within the active tolerance; the engine's
    // quadrature agrees with the closed form to a few parts in 1e9, not to the last digit.
    let margin = floor_result.margin.unwrap();
    assert!(margin > 0.0 && margin < 1e-6 * floor, "{margin}");
    let ceiling_result = candidate
        .criteria
        .iter()
        .find(|c| c.id == "ceiling")
        .unwrap();
    // `<=` margin is bound - value.
    close(
        ceiling_result.margin.unwrap(),
        ceiling - a.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    );
    assert_eq!(ceiling_result.satisfied, Some(true));
    assert_eq!(report.selection.status, SelectionStatus::Selected);
    assert_eq!(
        report.selection.active_constraints,
        vec!["floor".to_string()]
    );
    assert_eq!(
        report.selection.tightest_constraint.as_deref(),
        Some("floor")
    );

    // Raise the floor above every AUC: `>=` violated by exactly the shortfall.
    let high = 1.5 * a.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let report = run(request(
        &[20.0],
        vec![
            loss("obj", "objective", "log_ratio", 12.0, "rmse"),
            stat(
                "floor",
                "hard_constraint",
                "minimum",
                json!({"relation": ">=", "bound": high}),
            ),
        ],
        json!({"kind": "constrained_objective"}),
    ))
    .unwrap();
    let candidate = &report.candidates[0];
    assert!(!candidate.feasible);
    let shortfall = high - a.iter().cloned().fold(f64::INFINITY, f64::min);
    close(candidate.criteria[1].margin.unwrap(), -shortfall);
    close(candidate.relative_violation.unwrap(), shortfall / high);
}

#[test]
fn with_no_feasible_candidate_the_least_violating_five_are_listed_in_order_of_violation() {
    let doses = [10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0];
    let bound = 1.0;
    let report = run(request(
        &doses,
        vec![
            loss("obj", "objective", "log_ratio", 12.0, "rmse"),
            stat(
                "cap",
                "hard_constraint",
                "maximum",
                json!({"relation": "<=", "bound": bound}),
            ),
        ],
        json!({"kind": "constrained_objective"}),
    ))
    .unwrap();
    assert_eq!(report.selection.status, SelectionStatus::Infeasible);
    assert_eq!(report.selection.selected, None);
    // The maximum AUC grows with the dose, so the violation does, and the ranking is the dose
    // order truncated to five.
    assert_eq!(report.selection.least_infeasible, vec![0, 1, 2, 3, 4]);
    for (index, dose) in doses.iter().enumerate() {
        let worst = aucs(*dose)
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        close(
            report.candidates[index].relative_violation.unwrap(),
            (worst - bound) / bound,
        );
    }
}

#[test]
fn a_soft_constraint_adds_its_scaled_weighted_violation_to_the_objective_cost() {
    let dose = 20.0;
    let a = aucs(dose);
    let worst = a.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let bound = 0.5 * worst;
    let (weight, scale) = (3.0, 2.0);
    let report = run(request(
        &[dose],
        vec![
            loss("obj", "objective", "log_ratio", 12.0, "rmse"),
            stat(
                "soft",
                "soft_constraint",
                "maximum",
                json!({"relation": "<=", "bound": bound, "weight": weight, "scale": scale}),
            ),
        ],
        json!({"kind": "constrained_objective"}),
    ))
    .unwrap();
    let objective = (a.iter().map(|x| math::ln(x / 12.0).powi(2)).sum::<f64>() / 12.0).sqrt();
    let penalty = weight * (worst - bound) / scale;
    let candidate = &report.candidates[0];
    close(candidate.criteria[1].penalty.unwrap(), penalty);
    close(candidate.cost.unwrap(), objective + penalty);
    // A soft constraint never makes a candidate infeasible.
    assert!(candidate.feasible);
    assert_eq!(candidate.criteria[1].satisfied, Some(false));

    // Satisfied, it costs nothing.
    let report = run(request(
        &[dose],
        vec![
            loss("obj", "objective", "log_ratio", 12.0, "rmse"),
            stat(
                "soft",
                "soft_constraint",
                "maximum",
                json!({"relation": "<=", "bound": 2.0 * worst, "weight": weight, "scale": scale}),
            ),
        ],
        json!({"kind": "constrained_objective"}),
    ))
    .unwrap();
    close(report.candidates[0].cost.unwrap(), objective);
    assert_eq!(report.candidates[0].criteria[1].penalty, Some(0.0));
}

#[test]
fn a_weighted_combination_sums_weight_times_cost_over_scale_and_negates_a_maximised_objective() {
    let doses = [10.0, 20.0, 40.0];
    let mut minimum = stat(
        "floor",
        "objective",
        "minimum",
        json!({"direction": "maximize"}),
    );
    minimum["weight"] = json!(0.5);
    minimum["scale"] = json!(4.0);
    let mut shape = loss("shape", "objective", "log_ratio", 12.0, "rmse");
    shape["weight"] = json!(2.0);
    shape["scale"] = json!(0.5);
    let report = run(request(
        &doses,
        vec![shape, minimum],
        json!({"kind": "weighted"}),
    ))
    .unwrap();
    let mut costs = Vec::new();
    for (index, dose) in doses.iter().enumerate() {
        let a = aucs(*dose);
        let rmse = (a.iter().map(|x| math::ln(x / 12.0).powi(2)).sum::<f64>() / 12.0).sqrt();
        let floor = a.iter().cloned().fold(f64::INFINITY, f64::min);
        let expected = 2.0 * rmse / 0.5 + 0.5 * (-floor) / 4.0;
        close(report.candidates[index].cost.unwrap(), expected);
        costs.push(expected);
    }
    let best = costs
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(report.selection.selected, Some(best));
}

#[test]
fn a_maximised_objective_selects_the_candidate_with_the_largest_value() {
    let doses = [10.0, 20.0, 40.0, 80.0];
    let report = run(request(
        &doses,
        vec![stat(
            "floor",
            "objective",
            "minimum",
            json!({"direction": "maximize"}),
        )],
        json!({"kind": "constrained_objective"}),
    ))
    .unwrap();
    for (index, dose) in doses.iter().enumerate() {
        let floor = aucs(*dose).iter().cloned().fold(f64::INFINITY, f64::min);
        close(report.candidates[index].cost.unwrap(), -floor);
    }
    assert_eq!(report.selection.selected, Some(3));
    // A minimised objective on the same statistic picks the opposite end.
    let report = run(request(
        &doses,
        vec![stat(
            "floor",
            "objective",
            "minimum",
            json!({"direction": "minimize"}),
        )],
        json!({"kind": "constrained_objective"}),
    ))
    .unwrap();
    assert_eq!(report.selection.selected, Some(0));
}

#[test]
fn a_lexicographic_tolerance_decides_whether_the_second_level_is_reached() {
    let doses: Vec<f64> = (1..=40).map(|k| f64::from(k) * 2.0).collect();
    let rmse = |dose: f64| {
        let a = aucs(dose);
        (a.iter().map(|x| math::ln(x / 12.0).powi(2)).sum::<f64>() / 12.0).sqrt()
    };
    let best_first = doses
        .iter()
        .enumerate()
        .min_by(|a, b| rmse(*a.1).total_cmp(&rmse(*b.1)))
        .unwrap()
        .0;
    let criteria = |tolerance: f64| {
        let mut first = loss("shape", "objective", "log_ratio", 12.0, "rmse");
        first["priority"] = json!(1);
        first["tie_tolerance"] = json!(tolerance);
        let mut second = stat(
            "peak",
            "objective",
            "maximum",
            json!({"direction": "minimize"}),
        );
        second["priority"] = json!(2);
        vec![first, second]
    };
    // No tolerance: only the exact best first-level candidate proceeds, and it wins.
    let strict = run(request(
        &doses,
        criteria(0.0),
        json!({"kind": "lexicographic"}),
    ))
    .unwrap();
    assert_eq!(strict.selection.selected, Some(best_first));
    // A tolerance wider than the whole first-level range ties every candidate, so the second
    // level (the lowest peak, the lowest dose) decides.
    let loose = run(request(
        &doses,
        criteria(1e6),
        json!({"kind": "lexicographic"}),
    ))
    .unwrap();
    assert_eq!(loose.selection.selected, Some(0));
    assert_ne!(best_first, 0);
    assert_eq!(loose.selection.status, SelectionStatus::Selected);
    assert!(loose
        .candidates
        .iter()
        .all(|c| c.status == CandidateStatus::Evaluated));
}
