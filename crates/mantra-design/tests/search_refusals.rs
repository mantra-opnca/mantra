//! What the `optimize` and `scan` strategies refuse, by name (issue #66, stages 4 and 6): starts
//! that do not match the decisions, cutpoint searches that cannot be carried out, scans with no
//! box or no budget, and a covariate policy used where it has no declared range. The search
//! itself is checked against closed forms in `optimize.rs` and `multi_objective.rs`.

use mantra_design::{run_decision, DecisionReport, DecisionRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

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

fn loss() -> Value {
    json!({"id": "auc", "role": "objective",
           "statistic": {"kind": "target_loss", "metric": metric(), "error": "log_ratio",
                          "target": 12.0, "reduction": "rmse"}})
}

fn continuous() -> Value {
    json!({"kind": "continuous", "lower": 1.0, "upper": 500.0, "initial": 20.0})
}

fn request(decision_extra: Value, domain: Value, strategy: Value) -> Value {
    let mut decision = json!({"id": "dose", "kind": "event_amount",
        "selector": {"kind": "all_doses"}, "domain": domain, "unit": "mg"});
    for (key, value) in decision_extra.as_object().unwrap() {
        decision[key] = value.clone();
    }
    json!({"schema_version": "mantra.decision-request/v1alpha1",
           "decisions": [decision], "criteria": [loss()], "strategy": strategy})
}

fn error_of(request: Value) -> String {
    run(request).expect_err("must be refused").to_string()
}

fn assert_refused(expected: &str, request: Value) {
    let error = error_of(request);
    assert!(error.contains(expected), "`{error}` lacks `{expected}`");
}

#[test]
fn a_start_must_name_every_continuous_decision_with_its_own_arity() {
    assert_refused(
        "a start misses decision `dose`",
        request(
            json!({}),
            continuous(),
            json!({"kind": "optimize", "starts": [{}]}),
        ),
    );
    assert_refused(
        "decision `dose` needs 1 coordinate(s), a start has 2",
        request(
            json!({}),
            continuous(),
            json!({"kind": "optimize", "starts": [{"dose": [10.0, 20.0]}]}),
        ),
    );
}

#[test]
fn a_covariate_policy_needs_an_explicit_start_and_has_no_box_to_scan() {
    let policy = json!({"policy": {"kind": "linear", "covariate": "WT", "reference": 35.0}});
    assert_refused(
        "decision `dose` is a covariate policy: give an explicit start (`starts`)",
        request(policy.clone(), continuous(), json!({"kind": "optimize"})),
    );
    assert_refused(
        "a covariate policy's coefficients have no declared box to scan",
        request(
            policy,
            continuous(),
            json!({"kind": "scan", "points_per_axis": 3}),
        ),
    );
}

#[test]
fn a_policy_that_resolves_outside_its_domain_is_infeasible_and_named_so() {
    // Intercept 600 exceeds the declared upper bound of 500 for every subject whose weight is at
    // the reference; the start itself is the infeasible point.
    let report = run(request(
        json!({"policy": {"kind": "linear", "covariate": "WT", "reference": 35.0}}),
        continuous(),
        json!({"kind": "optimize", "starts": [{"dose": [600.0, 0.0]}]}),
    ))
    .unwrap();
    let optimization = report.optimization.as_ref().unwrap();
    let start = &optimization.starts[0];
    assert!(!start.converged);
    assert_eq!(
        format!("{:?}", start.reason),
        "InfeasibleStart",
        "{:?}",
        start.detail
    );
    assert_eq!(
        start.detail.as_deref(),
        Some("infeasible: policy `dose` resolves to 600 outside [1, 500]")
    );
}

#[test]
fn a_cutpoint_search_needs_a_banded_decision_a_positive_group_size_and_a_feasible_budget() {
    let banded = json!({"bands": {"covariate": "WT", "cutpoints": [30.0]}});
    assert_refused(
        "`fit_cutpoints` names unknown decision `nope`",
        request(
            banded.clone(),
            continuous(),
            json!({"kind": "optimize", "fit_cutpoints": {"decision": "nope"}}),
        ),
    );
    assert_refused(
        "decision `dose` has no `bands`, so it has no cutpoints to fit",
        request(
            json!({}),
            continuous(),
            json!({"kind": "optimize", "fit_cutpoints": {"decision": "dose"}}),
        ),
    );
    assert_refused(
        "`min_group_size` must be at least 1",
        request(
            banded.clone(),
            continuous(),
            json!({"kind": "optimize",
                   "fit_cutpoints": {"decision": "dose", "min_group_size": 0}}),
        ),
    );
    // Twelve subjects cannot fill two bands of seven.
    assert_refused(
        "no cutpoint subset satisfies `min_group_size`",
        request(
            banded.clone(),
            continuous(),
            json!({"kind": "optimize",
                   "fit_cutpoints": {"decision": "dose", "min_group_size": 7}}),
        ),
    );
    // Eleven candidate cutpoints (every distinct weight but the smallest) against a budget of five.
    assert_refused(
        "11 cutpoint subsets x 1 discrete branches exceed `max_branches` = 5",
        request(
            banded,
            continuous(),
            json!({"kind": "optimize", "max_branches": 5,
                   "fit_cutpoints": {"decision": "dose"}}),
        ),
    );
}

#[test]
fn explicit_cutpoint_candidates_replace_the_default_edges() {
    // Only the listed edges are tried: two candidate cutpoints give two branches.
    let report = run(request(
        json!({"bands": {"covariate": "WT", "cutpoints": [30.0]}}),
        continuous(),
        json!({"kind": "optimize",
               "fit_cutpoints": {"decision": "dose", "cutpoint_candidates": [28.0, 50.0, 28.0]}}),
    ))
    .unwrap();
    let optimization = report.optimization.as_ref().unwrap();
    assert_eq!(optimization.starts.len(), 2);
    let mut cuts: Vec<f64> = optimization
        .starts
        .iter()
        .map(|s| s.cutpoints.as_ref().unwrap()[0])
        .collect();
    cuts.sort_by(f64::total_cmp);
    assert_eq!(cuts, vec![28.0, 50.0]);
}

#[test]
fn a_scan_names_exactly_one_design_and_has_a_budget() {
    let scan = |spec: Value| request(json!({}), continuous(), spec);
    assert_refused(
        "a scan names exactly one of `points_per_axis` and `scrambled_sobol`",
        scan(json!({"kind": "scan"})),
    );
    assert_refused(
        "a scan names exactly one of `points_per_axis` and `scrambled_sobol`",
        scan(json!({"kind": "scan", "points_per_axis": 3,
                    "scrambled_sobol": {"log2_points": 3, "seed": 1}})),
    );
    assert_refused(
        "`points_per_axis` must be at least 2",
        scan(json!({"kind": "scan", "points_per_axis": 1})),
    );
    for bad in [0, 25] {
        assert_refused(
            "`scrambled_sobol.log2_points` must be in 1..=24",
            scan(json!({"kind": "scan", "scrambled_sobol": {"log2_points": bad, "seed": 1}})),
        );
    }
    assert_refused(
        "the scan has more than `max_candidates` = 4 points (1 discrete assignments, 1 continuous coordinates)",
        scan(json!({"kind": "scan", "points_per_axis": 5, "max_candidates": 4})),
    );
    assert_refused(
        "the scan has more than `max_candidates` = 4 points",
        scan(
            json!({"kind": "scan", "scrambled_sobol": {"log2_points": 3, "seed": 1},
                    "max_candidates": 4}),
        ),
    );
}

#[test]
fn a_scan_over_too_many_coordinates_is_refused_without_overflowing() {
    // Twenty-three band coordinates: a tensor grid of 1000 nodes per axis overflows a usize, which
    // is a budget refusal and not a wrapped count; a Sobol' sequence has its own coordinate limit.
    let cutpoints: Vec<f64> = (1..=22).map(|k| f64::from(k) * 3.0).collect();
    let wide = |spec: Value| {
        request(
            json!({"bands": {"covariate": "WT", "cutpoints": cutpoints}}),
            continuous(),
            spec,
        )
    };
    assert_refused(
        "the scan has more than `max_candidates` = 100000 points (1 discrete assignments, 23 continuous coordinates)",
        wide(json!({"kind": "scan", "points_per_axis": 1000})),
    );
    assert_refused(
        "a Sobol' scan needs 1..=20 continuous coordinates, got 23",
        wide(json!({"kind": "scan", "scrambled_sobol": {"log2_points": 2, "seed": 1}})),
    );
}

#[test]
fn a_tensor_scan_covers_the_box_with_its_endpoints_and_stable_order() {
    let report = run(request(
        json!({}),
        json!({"kind": "continuous", "lower": 10.0, "upper": 50.0}),
        json!({"kind": "scan", "points_per_axis": 5}),
    ))
    .unwrap();
    let doses: Vec<f64> = report
        .candidates
        .iter()
        .map(|c| c.assignment["dose"][0])
        .collect();
    assert_eq!(doses, vec![10.0, 20.0, 30.0, 40.0, 50.0]);
}

#[test]
fn a_grid_value_outside_the_fields_natural_domain_is_refused_by_name() {
    assert_refused(
        "decision `dose`: value -5 is outside the natural domain of EventAmount",
        request(
            json!({}),
            json!({"kind": "discrete", "values": [-5.0, 20.0]}),
            json!({"kind": "enumerate"}),
        ),
    );
    let report = run(request(
        json!({}),
        json!({"kind": "discrete", "values": [5.0, 20.0]}),
        json!({"kind": "enumerate"}),
    ))
    .unwrap();
    assert_eq!(report.provenance.candidates_failed, 0);
}
