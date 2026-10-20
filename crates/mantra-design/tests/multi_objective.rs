//! Issue #66 stage 6: Pareto fronts, continuous lexicographic search, mixed discrete/continuous
//! decisions and fitted thresholds, against brute-force / closed-form references computed here.

use mantra_design::{run_decision, DecisionReport, DecisionRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const WTS: [f64; 12] = [
    6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0,
];
const TARGET: f64 = 12.0;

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

/// AUC(0-24) of a unit dose at 0 and one at `tau` (the fixture's second dose moved by an interval
/// decision).
fn unit_auc(wt: f64, tau: f64) -> f64 {
    cum_auc(24.0, wt) + cum_auc(24.0 - tau, wt)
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

fn metric(kind: Value, end: f64) -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": end}, "event_side": "after"},
           "metric": kind})
}

fn group_loss(id: &str, level: &str, priority: u32, tolerance: Option<f64>) -> Value {
    let mut c = json!({"id": id, "role": "objective", "priority": priority,
        "scope": {"kind": "dose_tag", "tag": "GROUP", "level": level},
        "statistic": {"kind": "target_loss", "metric": metric(json!({"kind": "integral"}), 12.0),
                       "error": "log_ratio", "target": TARGET, "reduction": "rmse"}});
    if let Some(t) = tolerance {
        c["tie_tolerance"] = json!(t);
    }
    c
}

/// Unit-dose AUC(0-12) for the two doses at 0 and 12 (the second contributes nothing in 0-12).
fn a12(wt: f64) -> f64 {
    cum_auc(12.0, wt)
}

fn group_of(index: usize) -> &'static str {
    if index < 6 {
        "LIGHT"
    } else {
        "HEAVY"
    }
}

fn group_rmse(level: &str, dose: f64) -> f64 {
    let logs: Vec<f64> = WTS
        .iter()
        .enumerate()
        .filter(|(i, _)| group_of(*i) == level)
        .map(|(_, w)| math::ln(dose * a12(*w) / TARGET))
        .collect();
    (logs.iter().map(|x| x * x).sum::<f64>() / logs.len() as f64).sqrt()
}

fn shared_dose(domain: Value, combination: Value, criteria: Value, strategy: Value) -> Value {
    json!({"schema_version": "mantra.decision-request/v1alpha1",
           "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                           "domain": domain, "unit": "mg"}],
           "criteria": criteria, "combination": combination, "strategy": strategy})
}

#[test]
fn the_pareto_front_matches_a_brute_force_dominance_check() {
    let grid: Vec<f64> = (1..=60).map(|k| f64::from(k) * 2.0).collect();
    let report = run(shared_dose(
        json!({"kind": "discrete", "values": grid}),
        json!({"kind": "pareto"}),
        json!([
            group_loss("light", "LIGHT", 1, None),
            group_loss("heavy", "HEAVY", 2, None)
        ]),
        json!({"kind": "enumerate"}),
    ))
    .unwrap();
    let costs: Vec<(f64, f64, f64)> = grid
        .iter()
        .map(|d| (*d, group_rmse("LIGHT", *d), group_rmse("HEAVY", *d)))
        .collect();
    let dominated = |a: &(f64, f64, f64), b: &(f64, f64, f64)| {
        b.1 <= a.1 && b.2 <= a.2 && (b.1 < a.1 || b.2 < a.2)
    };
    let mut want: Vec<f64> = costs
        .iter()
        .filter(|a| !costs.iter().any(|b| dominated(a, b)))
        .map(|a| a.0)
        .collect();
    want.sort_by(f64::total_cmp);
    let selection = &report.selection;
    assert_eq!(format!("{:?}", selection.status), "ParetoFront");
    assert!(selection.selected.is_none());
    let mut got: Vec<f64> = selection
        .front
        .iter()
        .map(|i| report.candidates[*i].assignment["dose"][0])
        .collect();
    got.sort_by(f64::total_cmp);
    assert_eq!(got, want);
    assert!(got.len() >= 3 && got.len() < grid.len());
    // Every dominated candidate names a real dominator.
    let pareto = report.pareto.unwrap();
    assert_eq!(pareto.front.len() + pareto.dominated.len(), grid.len());
    for d in &pareto.dominated {
        assert!(d.dominated_by >= 1);
        let (a, b) = (
            &report.candidates[d.candidate],
            &report.candidates[d.example_dominator],
        );
        assert!(b.cost_vector[0] <= a.cost_vector[0] && b.cost_vector[1] <= a.cost_vector[1]);
    }
}

#[test]
fn a_hard_constraint_removes_infeasible_candidates_from_the_front() {
    let grid: Vec<f64> = (1..=60).map(|k| f64::from(k) * 2.0).collect();
    let cap = json!({"id": "cap", "role": "hard_constraint", "relation": "<=", "bound": 60.0,
        "statistic": {"kind": "metric_summary", "summary": "maximum",
                       "metric": metric(json!({"kind": "integral"}), 12.0)}});
    let report = run(shared_dose(
        json!({"kind": "discrete", "values": grid}),
        json!({"kind": "pareto"}),
        json!([
            group_loss("light", "LIGHT", 1, None),
            group_loss("heavy", "HEAVY", 2, None),
            cap
        ]),
        json!({"kind": "enumerate"}),
    ))
    .unwrap();
    for i in &report.selection.front {
        assert!(report.candidates[*i].feasible);
    }
    let infeasible = report.candidates.iter().filter(|c| !c.feasible).count();
    assert!(infeasible > 0);
    let pareto = report.pareto.unwrap();
    assert_eq!(pareto.feasible_candidates + infeasible, 60);
}

#[test]
fn pareto_with_soft_constraints_or_optimize_is_an_explicit_rejection() {
    let soft = json!({"id": "s", "role": "soft_constraint", "relation": "<=", "bound": 1.0,
        "weight": 1.0, "scale": 1.0,
        "statistic": {"kind": "metric_summary", "summary": "maximum",
                       "metric": metric(json!({"kind": "integral"}), 12.0)}});
    let error = run(shared_dose(
        json!({"kind": "discrete", "values": [10.0, 20.0]}),
        json!({"kind": "pareto"}),
        json!([
            group_loss("light", "LIGHT", 1, None),
            group_loss("heavy", "HEAVY", 2, None),
            soft
        ]),
        json!({"kind": "enumerate"}),
    ))
    .unwrap_err()
    .to_string();
    assert!(error.contains("soft constraints"), "{error}");
    let error = run(shared_dose(
        json!({"kind": "continuous", "lower": 5.0, "upper": 500.0, "initial": 20.0}),
        json!({"kind": "pareto"}),
        json!([
            group_loss("light", "LIGHT", 1, None),
            group_loss("heavy", "HEAVY", 2, None)
        ]),
        json!({"kind": "optimize"}),
    ))
    .unwrap_err()
    .to_string();
    assert!(error.contains("front"), "{error}");
}

#[test]
fn continuous_lexicographic_search_matches_the_closed_form_interval_solution() {
    // Level 1: the LIGHT children's loss to within a tolerance of its minimum; level 2: the HEAVY
    // children's loss inside that band. L(D) and H(D) are convex in ln D, so the answer is the
    // point of the band nearest the HEAVY optimum.
    let tolerance = 0.05;
    let light_logs: Vec<f64> = (0..6).map(|i| math::ln(a12(WTS[i]))).collect();
    let heavy_logs: Vec<f64> = (6..12).map(|i| math::ln(a12(WTS[i]))).collect();
    let optimum =
        |logs: &[f64]| math::exp(math::ln(TARGET) - logs.iter().sum::<f64>() / logs.len() as f64);
    let (d_light, d_heavy) = (optimum(&light_logs), optimum(&heavy_logs));
    let s_light = group_rmse("LIGHT", d_light);
    let bisect = |mut a: f64, mut b: f64, f: &dyn Fn(f64) -> f64| {
        for _ in 0..200 {
            let m = 0.5 * (a + b);
            if f(m) > 0.0 {
                b = m;
            } else {
                a = m;
            }
        }
        0.5 * (a + b)
    };
    let cap = s_light + tolerance;
    let excess = |d: f64| group_rmse("LIGHT", d) - cap;
    let (band_lo, band_hi) = (
        bisect(1e-3, d_light, &|d| -excess(d)),
        bisect(d_light, 1e4, &excess),
    );
    assert!(
        d_heavy > band_hi,
        "the fixture must make the two levels conflict"
    );
    let want = band_hi;
    let report = run(shared_dose(
        json!({"kind": "continuous", "lower": 5.0, "upper": 500.0, "initial": 30.0}),
        json!({"kind": "lexicographic"}),
        json!([
            group_loss("light", "LIGHT", 1, Some(tolerance)),
            group_loss("heavy", "HEAVY", 2, None)
        ]),
        json!({"kind": "optimize", "max_iterations": 200}),
    ))
    .unwrap();
    let start = &report.optimization.as_ref().unwrap().starts[0];
    assert_eq!(start.levels.len(), 2);
    assert!(start.levels[0].converged, "{:?}", start.levels[0].reason);
    let got = start.final_point["dose"][0];
    assert!(
        got > band_lo && (got - want).abs() < 2e-3 * want,
        "{got} vs closed form {want}"
    );
    // Level one alone finds the LIGHT optimum; level two's cap is level one's cost + tolerance.
    let cap_reported = start.levels[1].caps[0].1;
    assert!((cap_reported - cap).abs() < 1e-5, "{cap_reported} vs {cap}");
}

#[test]
fn a_continuous_lexicographic_level_needs_a_tolerance() {
    let error = run(shared_dose(
        json!({"kind": "continuous", "lower": 5.0, "upper": 500.0, "initial": 30.0}),
        json!({"kind": "lexicographic"}),
        json!([
            group_loss("light", "LIGHT", 1, None),
            group_loss("heavy", "HEAVY", 2, None)
        ]),
        json!({"kind": "optimize"}),
    ))
    .unwrap_err()
    .to_string();
    assert!(error.contains("tie_tolerance"), "{error}");
}

fn auc24_loss(target: f64) -> Value {
    json!({"id": "auc", "role": "objective",
           "statistic": {"kind": "target_loss", "metric": metric(json!({"kind": "integral"}), 24.0),
                          "error": "log_ratio", "target": target, "reduction": "rmse"}})
}

#[test]
fn a_discrete_interval_outer_branch_and_a_continuous_dose_inner_solve_match_the_closed_form() {
    let taus = [6.0, 8.0, 12.0, 18.0];
    let target = 40.0;
    let request = json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [
            {"id": "interval", "kind": "dose_interval", "selector": {"kind": "all_doses"},
             "domain": {"kind": "discrete", "values": taus}, "unit": "h"},
            {"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
             "domain": {"kind": "continuous", "lower": 1.0, "upper": 500.0, "initial": 30.0}, "unit": "mg"}
        ],
        "criteria": [auc24_loss(target)],
        "strategy": {"kind": "optimize"}
    });
    let report = run(request).unwrap();
    let opt = report.optimization.as_ref().unwrap();
    assert_eq!(
        opt.starts.len(),
        taus.len(),
        "every discrete branch is attempted and reported"
    );
    // Closed form per branch: min over D of the RMSE of ln(D A_i(tau) / T) is the population SD
    // of ln A_i, attained at ln D = ln T - mean(ln A_i).
    let mut best = (f64::INFINITY, 0.0, 0.0);
    for tau in taus {
        let logs: Vec<f64> = WTS.iter().map(|w| math::ln(unit_auc(*w, tau))).collect();
        let mean = logs.iter().sum::<f64>() / logs.len() as f64;
        let sd = (logs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / logs.len() as f64).sqrt();
        let dose = math::exp(math::ln(target) - mean);
        let branch = opt
            .starts
            .iter()
            .find(|s| s.branch["interval"][0] == tau)
            .unwrap();
        assert!(branch.converged, "tau {tau}: {:?}", branch.reason);
        assert!(
            (branch.final_point["dose"][0] - dose).abs() < 1e-4 * dose,
            "tau {tau}"
        );
        assert!(
            (branch.cost.unwrap() - sd).abs() < 1e-6,
            "tau {tau}: {:?} vs {sd}",
            branch.cost
        );
        if sd < best.0 {
            best = (sd, tau, dose);
        }
    }
    let chosen = &report.candidates[report.selection.selected.unwrap()];
    assert_eq!(chosen.assignment["interval"][0], best.1);
    assert!((chosen.assignment["dose"][0] - best.2).abs() < 1e-4 * best.2);
}

#[test]
fn cutpoints_and_continuous_band_doses_are_fitted_by_outer_subsets_and_inner_solves() {
    let target = 40.0;
    let request = json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
             "domain": {"kind": "continuous", "lower": 1.0, "upper": 500.0, "initial": 30.0}, "unit": "mg",
             "bands": {"covariate": "WT", "cutpoints": [30.0]}}],
        "criteria": [auc24_loss(target)],
        "strategy": {"kind": "optimize", "fit_cutpoints": {"decision": "dose", "min_group_size": 2}}
    });
    let report = run(request).unwrap();
    let opt = report.optimization.as_ref().unwrap();
    let logs: Vec<f64> = WTS.iter().map(|w| math::ln(unit_auc(*w, 12.0))).collect();
    // Independent brute force over every cutpoint (each distinct weight but the smallest).
    let mut best: (f64, f64) = (f64::INFINITY, 0.0);
    for edge in &WTS[1..] {
        let lo: Vec<f64> = WTS
            .iter()
            .zip(&logs)
            .filter(|(w, _)| **w < *edge)
            .map(|(_, l)| *l)
            .collect();
        let hi: Vec<f64> = WTS
            .iter()
            .zip(&logs)
            .filter(|(w, _)| **w >= *edge)
            .map(|(_, l)| *l)
            .collect();
        if lo.len() < 2 || hi.len() < 2 {
            continue;
        }
        let sse = |v: &[f64]| {
            let m = v.iter().sum::<f64>() / v.len() as f64;
            v.iter().map(|x| (x - m).powi(2)).sum::<f64>()
        };
        let total = ((sse(&lo) + sse(&hi)) / WTS.len() as f64).sqrt();
        if total < best.0 {
            best = (total, *edge);
        }
    }
    let selected = &report.candidates[report.selection.selected.unwrap()];
    let start = opt
        .starts
        .iter()
        .find(|s| s.candidate == selected.index)
        .unwrap();
    assert_eq!(start.cutpoints.as_ref().unwrap(), &vec![best.1]);
    assert!(
        (start.cost.unwrap() - best.0).abs() < 1e-6,
        "{:?} vs {}",
        start.cost,
        best.0
    );
    let doses = &selected.assignment["dose"];
    let mean = |pred: &dyn Fn(f64) -> bool| {
        let v: Vec<f64> = WTS
            .iter()
            .zip(&logs)
            .filter(|(w, _)| pred(**w))
            .map(|(_, l)| *l)
            .collect();
        math::exp(math::ln(target) - v.iter().sum::<f64>() / v.len() as f64)
    };
    assert!((doses[0] - mean(&|w| w < best.1)).abs() < 1e-4 * doses[0]);
    assert!((doses[1] - mean(&|w| w >= best.1)).abs() < 1e-4 * doses[1]);
    assert!(
        opt.starts.len() >= 8,
        "every admissible cutpoint subset is an attempted branch"
    );
}
