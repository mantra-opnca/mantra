//! `pareto_optimize` (issue #350) on the oral decision scenario, whose AUCs are closed forms: the
//! archive against the front written out here, a dense enumeration, and NSGA-II.

use mantra_design::{run_decision, CandidateStatus, DecisionReport, DecisionRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_reference::pareto::{nondominated_sweep, Evaluated, Nsga2};
use mantra_types::math;
use serde_json::{json, Value};

const WTS: [f64; 12] = [
    6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0,
];
const TARGET: f64 = 12.0;

/// AUC(0-t) of a unit oral dose at 0 in a child of weight `wt`.
fn cum_auc(t: f64, wt: f64) -> f64 {
    let (cl, v, ka) = (4.0 * math::powf(wt / 70.0, 0.75), 20.0 * wt / 70.0, 1.2);
    let k = cl / v;
    ka / (v * (ka - k)) * ((1.0 - math::exp(-k * t)) / k - (1.0 - math::exp(-ka * t)) / ka)
}

/// `ln(AUC / target)` of the light (first six) or heavy children under a dose, over 0-12 h.
fn logs(heavy: bool, dose: f64, target: f64) -> Vec<f64> {
    WTS[if heavy { 6..12 } else { 0..6 }]
        .iter()
        .map(|w| math::ln(dose * cum_auc(12.0, *w) / target))
        .collect()
}

fn rmse(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

/// The dose at which a group's loss is least: `ln D = -mean ln(unit AUC / T)`.
fn best_dose(heavy: bool) -> f64 {
    let l = logs(heavy, 1.0, TARGET);
    math::exp(-l.iter().sum::<f64>() / l.len() as f64)
}

fn try_run(request: Value, threads: Option<usize>) -> mantra_types::Result<DecisionReport> {
    let root = format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let package =
        load_model_package(&std::fs::read(format!("{root}/decision_oral.model.json")).unwrap())
            .unwrap()
            .package;
    let hash = package.semantic_hash().unwrap();
    let document = mantra_data::load_event_document(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let request: DecisionRequest = serde_json::from_value(request).unwrap();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    run_decision(
        &package.compile().unwrap(),
        &document,
        &request,
        &policy,
        &hash,
    )
}

fn run(request: Value) -> DecisionReport {
    try_run(request, None).unwrap()
}

fn auc12() -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
           "metric": {"kind": "integral"}})
}

fn loss(id: &str, group: Option<&str>, target: f64) -> Value {
    let mut c = json!({"id": id, "role": "objective",
        "statistic": {"kind": "target_loss", "metric": auc12(), "error": "log_ratio",
                      "target": target, "reduction": "rmse"}});
    if let Some(level) = group {
        c["scope"] = json!({"kind": "dose_tag", "tag": "GROUP", "level": level});
    }
    c
}

fn dose(upper: f64) -> Value {
    json!({"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
           "domain": {"kind": "continuous", "lower": 1.0, "upper": upper, "initial": 30.0},
           "unit": "mg"})
}

fn strategy(caps: usize) -> Value {
    json!({"kind": "pareto_optimize",
           "algorithm": {"kind": "epsilon_constraint", "primary_objective": "light",
                          "caps_per_objective": caps}})
}

fn request(decisions: Value, criteria: Value, strategy: Value) -> Value {
    json!({"schema_version": "mantra.decision-request/v1alpha1", "decisions": decisions,
           "criteria": criteria, "combination": {"kind": "pareto"}, "strategy": strategy})
}

fn two_losses() -> Value {
    json!([
        loss("light", Some("LIGHT"), TARGET),
        loss("heavy", Some("HEAVY"), TARGET)
    ])
}

#[test]
fn a_shared_doses_archive_runs_between_the_groups_best_doses() {
    let report = run(request(json!([dose(500.0)]), two_losses(), strategy(6)));
    let search = report.pareto_search.as_ref().unwrap();
    assert!(search.every_subproblem_converged);
    assert_eq!(
        search.algorithm,
        "epsilon_constraint_augmented_lagrangian/v1"
    );
    let (low, high) = (best_dose(false), best_dose(true));
    let front = &report.selection.front;
    assert_eq!(front, &report.pareto.as_ref().unwrap().front);
    let doses: Vec<f64> = front
        .iter()
        .map(|i| report.candidates[*i].assignment["dose"][0])
        .collect();
    // Both ends and, for every cap between them, a dose of its own.
    assert_eq!(doses.len(), 7, "{doses:?}");
    assert!((doses[0] - low).abs() < 1e-3 * low && (doses[6] - high).abs() < 1e-3 * high);
    assert!(doses.windows(2).all(|w| w[0] < w[1]));
    for (i, d) in front.iter().zip(&doses) {
        let costs = &report.candidates[*i].cost_vector;
        assert!((costs[0] - rmse(&logs(false, *d, TARGET))).abs() < 1e-8);
        assert!((costs[1] - rmse(&logs(true, *d, TARGET))).abs() < 1e-8);
    }
    // Each cap is met with equality: it is what holds the dose from the light group's best.
    for s in &search.branches[0].traversal.subproblems[..5] {
        let (cap, found) = (s.caps[1].unwrap(), s.solution().unwrap());
        assert!((found.objectives[1] - cap).abs() < 1e-5, "{found:?}");
        assert!(found.multipliers[1] > 0.0);
    }
    // Every candidate is accounted for, and traced to the solve it ended.
    let c = search.counts;
    assert_eq!(c.attempted, report.candidates.len());
    assert_eq!(c.attempted, search.origins.len());
    assert_eq!(c.evaluated + c.failed, c.attempted);
    assert_eq!(c.duplicate + c.dominated + c.nondominated, c.feasible);
    for o in &search.origins {
        let solve = &search.branches[o.branch].traversal;
        let solve = &solve.all().nth(o.subproblem).unwrap().solves[o.solve];
        assert_eq!(
            report.candidates[o.candidate].assignment["dose"],
            *solve.point.as_ref().unwrap()
        );
    }
}

/// Discrete intervals outside, a continuous dose inside, a hard cap on the highest exposure: no
/// member of a dense enumeration with the same criteria is better than the archive anywhere by
/// more than the grid's own step, and every kept regimen meets the cap exactly.
#[test]
fn a_mixed_archive_agrees_with_a_dense_enumeration_and_meets_its_constraint() {
    let interval = |v: Value| {
        json!({"id": "interval", "kind": "dose_interval", "selector": {"kind": "all_doses"},
               "domain": {"kind": "discrete", "values": v}, "unit": "h"})
    };
    let criteria = |bound: f64| {
        let mut both = two_losses();
        // Over 0-24 h, where the interval matters.
        for c in both.as_array_mut().unwrap() {
            c["statistic"]["metric"]["trajectory"]["window"]["end"] = json!(24.0);
            c["statistic"]["target"] = json!(40.0);
        }
        both.as_array_mut()
            .unwrap()
            .push(json!({"id": "cap", "role": "hard_constraint",
            "relation": "<=", "bound": bound,
            "statistic": {"kind": "metric_summary", "summary": "maximum", "metric": auc12()}}));
        both
    };
    let bound = 38.0;
    let taus = json!([8.0, 12.0, 18.0]);
    let report = run(request(
        json!([interval(taus.clone()), dose(300.0)]),
        criteria(bound),
        strategy(3),
    ));
    let search = report.pareto_search.as_ref().unwrap();
    assert_eq!(search.branches.len(), 3);
    assert!(search.every_subproblem_converged);
    // At 8 and 18 h the cap alone sets the dose: the groups' losses have no range to trace.
    for (branch, conflict) in search.branches.iter().zip([false, true, false]) {
        assert_eq!(branch.traversal.subproblems.is_empty(), !conflict);
        assert_eq!(branch.traversal.without_range.is_empty(), conflict);
    }
    let front = &report.selection.front;
    assert!(front.len() >= 4, "{front:?}");
    for i in front {
        let cap = &report.candidates[*i].criteria[2];
        assert!(cap.value.unwrap() <= bound, "{cap:?}");
        // The interval is one of the declared values, never a rounded one.
        assert!([8.0, 12.0, 18.0].contains(&report.candidates[*i].assignment["interval"][0]));
    }
    // The cap bites: some archive member stands on it.
    assert!(front
        .iter()
        .any(|i| { report.candidates[*i].criteria[2].value.unwrap() > bound * (1.0 - 1e-4) }));

    let grid: Vec<f64> = (0..200).map(|k| 5.0 + 0.5 * f64::from(k)).collect();
    let mut discrete = dose(300.0);
    discrete["domain"] = json!({"kind": "discrete", "values": grid});
    let dense = run(request(
        json!([interval(taus), discrete]),
        criteria(bound),
        json!({"kind": "enumerate"}),
    ));
    let feasible: Vec<Vec<f64>> = dense
        .candidates
        .iter()
        .filter(|c| c.feasible)
        .map(|c| c.cost_vector.clone())
        .collect();
    let kept: Vec<Vec<f64>> = front
        .iter()
        .map(|i| report.candidates[*i].cost_vector.clone())
        .collect();
    for k in &kept {
        let better = feasible
            .iter()
            .find(|f| f.iter().zip(k).all(|(a, b)| a < &(b - 1e-7)));
        assert!(better.is_none(), "{k:?} is beaten by {better:?}");
    }
    assert_eq!(nondominated_sweep(&kept).len(), kept.len());
}

/// Two band doses and three objectives, against NSGA-II on the closed form: neither set holds a
/// point the other shows to be beaten by more than the stochastic search's own resolution.
#[test]
fn three_objectives_agree_with_an_independent_evolutionary_search() {
    let mut banded = dose(100.0);
    banded["bands"] = json!({"covariate": "WT", "cutpoints": [30.0]});
    let mut criteria = two_losses();
    criteria
        .as_array_mut()
        .unwrap()
        .push(loss("sparing", None, 0.5 * TARGET));
    let report = run(request(json!([banded]), criteria, strategy(4)));
    let search = report.pareto_search.as_ref().unwrap();
    assert_eq!(search.branches[0].traversal.anchors.len(), 3);
    assert_eq!(search.branches[0].traversal.subproblems.len(), 16);
    let costs = |x: &[f64]| {
        let mut all = logs(false, x[0], 0.5 * TARGET);
        all.extend(logs(true, x[1], 0.5 * TARGET));
        vec![
            rmse(&logs(false, x[0], TARGET)),
            rmse(&logs(true, x[1], TARGET)),
            rmse(&all),
        ]
    };
    let front: Vec<Vec<f64>> = report
        .selection
        .front
        .iter()
        .map(|i| {
            let c = &report.candidates[*i];
            let exact = costs(&c.assignment["dose"]);
            for (a, b) in exact.iter().zip(&c.cost_vector) {
                assert!((a - b).abs() < 1e-8);
            }
            exact
        })
        .collect();
    assert!(front.len() >= 8, "{}", front.len());
    let evolved = Nsga2 {
        population: 100,
        generations: 120,
        ..Nsga2::default()
    }
    .run(&[(1.0, 100.0), (1.0, 100.0)], |x| {
        Some(Evaluated {
            objectives: costs(x),
            violation: 0.0,
        })
    });
    let evolved: Vec<Vec<f64>> = evolved
        .front
        .into_iter()
        .map(|p| p.evaluated.objectives)
        .collect();
    let beaten = |p: &[f64], by: &[Vec<f64>], margin: f64| {
        by.iter()
            .any(|q| q.iter().zip(p).all(|(a, b)| *a < b - margin))
    };
    for p in &front {
        assert!(!beaten(p, &evolved, 1e-6), "{p:?}");
    }
    for p in &evolved {
        assert!(!beaten(p, &front, 1e-2), "{p:?}");
    }
}

fn verified(seeds: Value, selection: Option<Value>) -> Value {
    let mut s = strategy(3);
    s["verification"] = json!({"seeds": seeds, "draws": 4});
    if let Some(rule) = selection {
        s["selection"] = rule;
    }
    let mut r = request(json!([dose(500.0)]), two_losses(), s);
    r["population"] = json!({"kind": "population", "draws": 3, "seed": 5});
    r
}

#[test]
fn fresh_draws_keep_every_member_and_change_nothing_about_the_archive() {
    let plain = {
        let mut r = verified(json!([6]), None);
        r["strategy"]
            .as_object_mut()
            .unwrap()
            .remove("verification");
        try_run(r, Some(1)).unwrap()
    };
    let one = try_run(verified(json!([6, 7]), None), Some(1)).unwrap();
    for threads in [2, 8] {
        let again = try_run(verified(json!([6, 7]), None), Some(threads)).unwrap();
        assert_eq!(again.candidates, one.candidates);
        assert_eq!(again.pareto_search, one.pareto_search);
    }
    assert_eq!(one.candidates, plain.candidates);
    assert_eq!(one.selection, plain.selection);
    let search = one.pareto_search.as_ref().unwrap();
    let digest = &plain.pareto_search.as_ref().unwrap().population_digest;
    assert_eq!(&search.population_digest, digest);
    let fresh = search.verification.as_ref().unwrap();
    assert_eq!(fresh.sets.len(), 2);
    for set in &fresh.sets {
        let ids: Vec<usize> = set.members.iter().map(|m| m.candidate).collect();
        assert_eq!(ids, one.selection.front);
        for m in &set.members {
            // Another population, so another cost; a member nothing dominates has no regret.
            assert_ne!(m.costs, one.candidates[m.candidate].cost_vector);
            assert_eq!(m.dominated_by.is_some(), m.regret.unwrap() > 0.0, "{m:?}");
        }
        let reversed = set.members.iter().filter(|m| m.dominated_by.is_some());
        assert_eq!(set.dominance_reversals, reversed.count());
    }
    assert_ne!(fresh.sets[0].members, fresh.sets[1].members);
}

#[test]
fn a_choice_is_reported_apart_from_the_archive_under_its_declared_rule() {
    let choose = |rule: Value| {
        let mut s = strategy(6);
        s["selection"] = rule;
        run(request(json!([dose(500.0)]), two_losses(), s))
    };
    let archive = run(request(json!([dose(500.0)]), two_losses(), strategy(6)));
    // All the weight on the heavy group is its own best dose, the archive's last member.
    let heavy = choose(json!({"kind": "weights", "weights": {"light": 0.0, "heavy": 1.0}}));
    assert_eq!(heavy.selection, archive.selection);
    assert_eq!(heavy.selection.selected, None);
    let choice = heavy.pareto_search.unwrap().choice.unwrap();
    assert_eq!(choice.selected, heavy.selection.front.last().copied());

    // Against a dose above the heavy group's best, the members no worse for either group are
    // those whose heavy loss is at most the reference's, and the least of them is chosen.
    let reference = 1.2 * best_dose(true);
    let bound = rmse(&logs(true, reference, TARGET));
    let kept =
        choose(json!({"kind": "no_worse_than_reference", "reference": {"dose": [reference]}}));
    let choice = kept.pareto_search.as_ref().unwrap().choice.clone().unwrap();
    let expected: Vec<usize> = kept
        .selection
        .front
        .iter()
        .copied()
        .filter(|i| kept.candidates[*i].cost_vector[1] <= bound)
        .collect();
    assert!(!expected.is_empty() && expected.len() < kept.selection.front.len());
    assert_eq!(choice.qualifying, expected);
    assert_eq!(choice.selected, expected.first().copied());
    let scored = choice.reference.unwrap();
    assert_eq!(scored.status, CandidateStatus::Evaluated);
    assert!((scored.cost_vector[1] - bound).abs() < 1e-8);
}

#[test]
fn what_the_traversal_does_not_cover_is_refused_or_named() {
    let refused = |r: Value| try_run(r, None).unwrap_err().to_string();
    let base = || request(json!([dose(500.0)]), two_losses(), strategy(3));
    let mut r = base();
    r["combination"] = json!({"kind": "constrained_objective"});
    r["criteria"].as_array_mut().unwrap().pop();
    assert!(refused(r).contains("`combination` is `pareto`"));
    let mut r = base();
    r["strategy"]["algorithm"]["primary_objective"] = json!("dose");
    assert!(refused(r).contains("not an objective of the request (they are light, heavy)"));
    let mut r = base();
    r["strategy"]["verification"] = json!({"seeds": [1]});
    assert!(refused(r).contains("no draws"));
    assert!(refused(verified(json!([5]), None)).contains("the search's own"));
    let mut r = base();
    r["strategy"]["selection"] = json!({"kind": "weights", "weights": {"light": 1.0}});
    assert!(refused(r).contains("names every objective once"));
    let mut r = base();
    r["decisions"][0]["domain"] = json!({"kind": "discrete", "values": [10.0, 20.0]});
    assert!(refused(r).contains("discrete"));

    // A step function has no gradient: its anchor says so, and no cap is placed by it.
    let mut r = base();
    r["criteria"][1] = json!({"id": "tmax", "role": "objective", "direction": "minimize",
        "statistic": {"kind": "metric_summary", "summary": "mean",
            "metric": {"target": {"endpoint": "DV"},
                "trajectory": {"kind": "sampled_prediction",
                    "times": [0.5, 1.0, 2.0, 4.0, 8.0, 12.0],
                    "interpolation": "linear_trapezoid", "event_side": "after"},
                "metric": {"kind": "time_of_maximum", "tie": "first"}}}});
    let report = run(r);
    let search = report.pareto_search.unwrap();
    assert!(!search.every_subproblem_converged);
    let traversal = &search.branches[0].traversal;
    let detail = traversal.anchors[1].solves[0].detail.as_ref().unwrap();
    assert!(detail.contains("`tmax` is not differentiable"), "{detail}");
    assert!(traversal.incomplete.is_some() && traversal.subproblems.is_empty());
}
