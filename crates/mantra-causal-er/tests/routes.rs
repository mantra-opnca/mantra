//! Issue #338's routes on small requests: what each estimator and route refuses of a request, by
//! name, before any model is fit. The fixtures' runs are `followups.rs`'.

mod support;

use mantra_causal_er::{run, CausalErRequest};
use mantra_model::RuntimePolicy;
use serde_json::{json, Value};

type Edit = fn(&mut Value);

fn raw(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(support::fixture(name)).unwrap()).unwrap()
}

fn refusal(name: &str, f: Edit) -> String {
    let mut document = raw(name);
    serde_json::from_value::<CausalErRequest>(document.clone())
        .unwrap()
        .validate()
        .unwrap_or_else(|e| panic!("{name} itself is accepted: {e}"));
    f(&mut document);
    let request: CausalErRequest = serde_json::from_value(document)
        .unwrap_or_else(|e| panic!("the edited {name} still parses: {e}"));
    match request.validate() {
        Ok(()) => panic!("an edit of {name} was accepted"),
        Err(e) => e.to_string(),
    }
}

fn refused(name: &str, cases: &[(&str, Edit)]) {
    for (words, f) in cases {
        let message = refusal(name, *f);
        assert!(message.contains(words), "`{words}` not in: {message}");
    }
}

fn normal_family(scale: &str) -> Value {
    json!({"kind": "normal", "error": {"kind": "proportional_normal", "sigma_prop": scale}})
}

#[test]
fn the_parametric_g_formula_refuses_a_request_it_cannot_factorize() {
    refused(
        "dose.request.json",
        &[
            ("grid 'unit' has no interval", |r| {
                r["estimand"]["grids"][0]["boundaries"] = json!([0.0])
            }),
            ("a contrast compares an arm with itself", |r| {
                r["estimand"]["contrasts"] = json!([{"from": 1.0, "to": 1.0}])
            }),
            ("feature 'B0' is declared twice", |r| {
                r["factorization"]["baseline"] = json!(["B0", "B0"])
            }),
            (
                "mediator 'B' is numeric: its transition family must be normal",
                |r| {
                    r["factorization"]["mediators"][0]["transition"]["family"] =
                        json!({"kind": "bernoulli_logit"})
                },
            ),
            ("intervention levels must be finite and non-negative", |r| {
                r["estimand"]["interventions"]["levels"] = json!([-1.0, 2.0])
            }),
            ("mediator_strata must be at least 1", |r| {
                r["positivity"]["mediator_strata"] = json!(0)
            }),
            ("hazard: parameter 'A0' is declared twice", |r| {
                let parameters = &mut r["factorization"]["hazard"]["parameters"];
                let first = parameters[0].clone();
                parameters.as_array_mut().unwrap().push(first);
            }),
            ("parameter 'KB' starts outside its chart", |r| {
                r["factorization"]["mediators"][0]["transition"]["parameters"][0]["start"] =
                    json!(-1.0)
            }),
        ],
    );
}

#[test]
fn a_competing_event_and_a_censoring_model_are_bernoulli_and_never_simulated() {
    refused(
        "followups.competing.request.json",
        &[
            ("mediator 'B' reads the competing event series 'D'", |r| {
                r["factorization"]["mediators"][0]["series"] = json!("D")
            }),
            (
                "the competing hazard's family must be bernoulli_logit",
                |r| {
                    r["identification"]["competing_events"]["hazard"]["family"] =
                        normal_family("DB")
                },
            ),
            ("the competing hazard is never simulated", |r| {
                r["identification"]["competing_events"]["hazard"]["simulation_floor"] = json!(1e-3)
            }),
        ],
    );
    refused(
        "followups.censoring.request.json",
        &[
            (
                "the censoring model's family must be bernoulli_logit",
                |r| r["identification"]["censoring"]["model"]["family"] = normal_family("CB"),
            ),
            ("the censoring model is never simulated", |r| {
                r["identification"]["censoring"]["model"]["simulation_floor"] = json!(1e-3)
            }),
        ],
    );
}

#[test]
fn the_joint_route_takes_no_discrete_time_declaration_and_names_its_own_parts() {
    refused(
        "joint.request.json",
        &[
            (
                "informative censoring (censoring: informative_modelled) is not provided under \
                 the joint-model route",
                |r| {
                    r["identification"]["censoring"] = raw("followups.censoring.request.json")
                        ["identification"]["censoring"]
                        .clone()
                },
            ),
            (
                "a competing event (competing_events: cause_specific) is not provided under the \
                 joint-model route",
                |r| {
                    r["identification"]["competing_events"] =
                        raw("followups.competing.request.json")["identification"]
                            ["competing_events"]
                            .clone()
                },
            ),
            ("the joint-model route names no intervention package", |r| {
                r["joint_model"]["intervention_model"] = json!("")
            }),
            (
                "the joint-model route names its exposure covariate and event endpoint",
                |r| r["joint_model"]["exposure_covariate"] = json!(""),
            ),
            (
                "exposure covariate 'B0' is also a baseline covariate or mediator",
                |r| r["joint_model"]["exposure_covariate"] = json!("B0"),
            ),
        ],
    );
}

#[test]
fn a_doubly_robust_estimator_refuses_what_it_would_not_read() {
    refused(
        "followups.tmle.request.json",
        &[
            (
                "a competing event (competing_events: cause_specific) is not provided under the \
                 LongitudinalTmle estimator",
                |r| {
                    r["identification"]["competing_events"] =
                        raw("followups.competing.request.json")["identification"]
                            ["competing_events"]
                            .clone()
                },
            ),
            ("conditional density: its family must be normal", |r| {
                r["estimator"]["exposure_model"]["family"] = json!({"kind": "bernoulli_logit"})
            }),
            (
                "simulates nothing; its models declare no simulation floor",
                |r| r["estimator"]["exposure_model"]["simulation_floor"] = json!(0.1),
            ),
            ("cross-fitting needs at least 2 folds", |r| {
                r["estimator"]["cross_fitting"] = json!({"folds": 1})
            }),
            ("a binned regime's half width must be positive", |r| {
                r["estimator"]["regime"] = json!({"kind": "binned", "half_width": 0.0})
            }),
        ],
    );
    refused(
        "followups.tmle_shift.request.json",
        &[
            ("shift 'up' is declared twice", |r| {
                r["estimator"]["regime"]["shifts"][1]["id"] = json!("up");
                r["estimand"]["contrasts"] = json!([]);
            }),
            ("a shift regime declares no shift", |r| {
                r["estimator"]["regime"]["shifts"] = json!([]);
                r["estimand"]["contrasts"] = json!([]);
            }),
        ],
    );
}

#[test]
fn a_dynamic_regime_refuses_a_rule_it_cannot_apply() {
    refused(
        "followups.dynamic.request.json",
        &[
            ("regime 'e2_hold' is declared twice", |r| {
                r["estimand"]["interventions"]["regimes"][1]["id"] = json!("e2_hold")
            }),
            (
                "regime 'e2_step': the set level must be finite and non-negative",
                |r| r["estimand"]["interventions"]["regimes"][1]["then"]["level"] = json!(-1.0),
            ),
            (
                "regime 'e2_hold': the baseline level and threshold must be finite",
                |r| r["estimand"]["interventions"]["regimes"][0]["baseline_level"] = json!(-2.0),
            ),
        ],
    );
    refused(
        "followups.dose_rule.request.json",
        &[
            (
                "regime 'dose_hold': the assigned amount must be positive",
                |r| {
                    r["estimand"]["interventions"]["regimes"][0]["dose"] =
                        json!({"source": "constant", "amount": 0.0})
                },
            ),
            (
                "regime 'dose_half': the reduced fraction must lie in [0, 1)",
                |r| r["estimand"]["interventions"]["regimes"][1]["then"]["fraction"] = json!(1.5),
            ),
        ],
    );
}

fn edited(request: &CausalErRequest, f: impl FnOnce(&mut Value)) -> CausalErRequest {
    let mut v = serde_json::to_value(request).unwrap();
    f(&mut v);
    serde_json::from_value(v).unwrap()
}

#[test]
fn a_doubly_robust_regime_fixes_what_its_outcome_regression_may_read() {
    let study = support::study_with(
        "followups",
        "followups_dr.events.json",
        "followups.tmle_shift.request.json",
    );
    let policy = RuntimePolicy::default();
    // Under a shift the regression is evaluated at the shifted exposure, so it must read it.
    let blind = edited(&study.request, |r| {
        r["estimator"]["outcome_model"]["predictor"] = json!({"op": "fixed", "id": "Q0"});
    });
    let error = run(&study.inputs(&policy), &blind).unwrap_err().to_string();
    assert!(
        error.contains("under a shift regime the outcome regression must read `exposure`"),
        "{error}"
    );
    // Under a binned regime it is fit among the rows in the bin and may not.
    let outcome =
        serde_json::to_value(&study.request).unwrap()["estimator"]["outcome_model"].clone();
    let mut binned = raw("followups.tmle.request.json");
    binned["estimator"]["outcome_model"] = outcome;
    let binned: CausalErRequest = serde_json::from_value(binned).unwrap();
    let error = run(&study.inputs(&policy), &binned)
        .unwrap_err()
        .to_string();
    assert!(error.contains("may not read the exposure"), "{error}");
}
