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

fn part(name: &str, path: &[&str]) -> Value {
    path.iter().fold(raw(name), |v, key| v[*key].clone())
}

#[test]
fn a_request_states_one_grid_one_factorization_and_what_its_estimator_reads() {
    refused(
        "dose.request.json",
        &[
            ("a causal exposure-response request is", |r| {
                r["schema_version"] = json!("mantra.causal-er-request/v0")
            }),
            ("the estimand declares no interval grid", |r| {
                r["estimand"]["grids"] = json!([])
            }),
            ("grid 'unit' is declared twice", |r| {
                let grid = r["estimand"]["grids"][0].clone();
                r["estimand"]["grids"].as_array_mut().unwrap().push(grid);
            }),
            ("boundaries must be finite and strictly increasing", |r| {
                r["estimand"]["grids"][0]["boundaries"] = json!([0.0, 2.0, 1.0])
            }),
            (
                "is not a declared intervention level, regime or shift",
                |r| r["estimand"]["contrasts"] = json!([{"from": 1.0, "to": 99.0}]),
            ),
            ("no mediator is declared", |r| {
                r["factorization"]["mediators"] = json!([])
            }),
            ("feature name 'exposure' is reserved", |r| {
                r["factorization"]["baseline"] = json!(["exposure"])
            }),
            ("mediator 'B' reads the outcome series 'R'", |r| {
                r["factorization"]["mediators"][0]["series"] = json!("R")
            }),
            ("mediator 'B' declares no transition", |r| {
                r["factorization"]["mediators"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("transition");
            }),
            (
                "the discrete-time hazard's family must be bernoulli_logit",
                |r| r["factorization"]["hazard"]["family"] = normal_family("A0"),
            ),
            ("the hazard is never simulated", |r| {
                r["factorization"]["hazard"]["simulation_floor"] = json!(1e-3)
            }),
            ("the factorization declares no hazard", |r| {
                r["factorization"].as_object_mut().unwrap().remove("hazard");
            }),
            ("the declared adjustment set", |r| {
                r["identification"]["exchangeability"]["adjustment_set"] = json!(["B0"])
            }),
            ("draws_per_subject must be at least 1", |r| {
                r["numerics"]["draws_per_subject"] = json!(0)
            }),
            ("a subject bootstrap needs at least 2 replicates", |r| {
                r["uncertainty"] = json!({"method": "subject_bootstrap", "pop_pk": "fixed_imputation", "replicates": 1, "level": 0.95})
            }),
            ("the interval level must lie in (0, 1)", |r| {
                r["uncertainty"] = json!({"method": "subject_bootstrap", "pop_pk": "fixed_imputation", "replicates": 20, "level": 1.0})
            }),
            (
                "bootstrap strata 'ARM' is not a declared baseline covariate",
                |r| {
                    r["uncertainty"] = json!({"method": "subject_bootstrap", "pop_pk": "fixed_imputation", "replicates": 20,
                    "level": 0.95, "strata": "ARM"})
                },
            ),
            ("the positivity bandwidth must be positive", |r| {
                r["positivity"]["bandwidth"] = json!(0.0)
            }),
            (
                "constant_static interventions declare levels, not regimes",
                |r| {
                    r["estimand"]["interventions"]["regimes"] = part(
                        "followups.dynamic.request.json",
                        &["estimand", "interventions", "regimes"],
                    )
                },
            ),
            ("the error parameter 'NOPE' is not declared", |r| {
                r["factorization"]["mediators"][0]["transition"]["family"] = normal_family("NOPE")
            }),
            (
                "the error scale 'SIGMA_B' must use the log_positive chart",
                |r| {
                    r["factorization"]["mediators"][0]["transition"]["parameters"][2]["chart"] =
                        json!("real")
                },
            ),
            ("hazard: supplied values omit parameter 'AB'", |r| {
                r["factorization"]["hazard"]["source"] =
                    json!({"kind": "supplied", "values": {"A0": -2.0, "AE": 0.1}})
            }),
            (
                "hazard: supplied values name an undeclared parameter",
                |r| {
                    r["factorization"]["hazard"]["source"] = json!({"kind": "supplied",
                    "values": {"A0": -2.0, "AE": 0.1, "AB": 0.0, "AZ": 1.0}})
                },
            ),
        ],
    );
    refused(
        "followups.tmle.request.json",
        &[
            ("does not simulate mediator histories", |r| {
                r["factorization"]["mediators"][0]["transition"] =
                    part("dose.request.json", &["factorization", "mediators"])[0]["transition"]
                        .clone()
            }),
            ("declares a discrete-time hazard it would not read", |r| {
                r["factorization"]["hazard"] =
                    part("dose.request.json", &["factorization", "hazard"])
            }),
            (
                "informative censoring (censoring: informative_modelled) is not provided",
                |r| {
                    r["identification"]["censoring"] = part(
                        "followups.censoring.request.json",
                        &["identification", "censoring"],
                    )
                },
            ),
            ("its family must be quasi_binomial_logit", |r| {
                r["estimator"]["outcome_model"]["family"] = json!({"kind": "bernoulli_logit"})
            }),
            ("the propensity floor must lie in (0, 0.5)", |r| {
                r["estimator"]["propensity_floor"] = json!(0.5)
            }),
            (
                "dynamic interventions are not provided under the LongitudinalTmle",
                |r| {
                    r["estimand"]["interventions"] = part(
                        "followups.dynamic.request.json",
                        &["estimand", "interventions"],
                    );
                    r["estimand"]["contrasts"] = json!([]);
                },
            ),
        ],
    );
    refused(
        "joint.request.json",
        &[
            (
                "estimator is not provided under the joint-model route",
                |r| r["estimator"] = part("followups.tmle.request.json", &["estimator"]),
            ),
            (
                "the factorization declares mediators it would not read",
                |r| {
                    r["factorization"]["mediators"] =
                        part("dose.request.json", &["factorization", "mediators"]);
                },
            ),
            (
                "declares a discrete-time hazard the route would not read",
                |r| {
                    r["factorization"]["hazard"] =
                        part("dose.request.json", &["factorization", "hazard"])
                },
            ),
            (
                "dynamic interventions are not provided under the joint-model route",
                |r| {
                    r["estimand"]["interventions"] = part(
                        "followups.dynamic.request.json",
                        &["estimand", "interventions"],
                    );
                    r["estimand"]["contrasts"] = json!([]);
                },
            ),
        ],
    );
    refused(
        "followups.censoring.request.json",
        &[("the dropout sensitivity declares no log-odds shift", |r| {
            r["identification"]["censoring"]["dropout_sensitivity"] = json!({"log_odds_shifts": []})
        })],
    );
    refused(
        "followups.competing.request.json",
        &[("the competing event reads the outcome series 'R'", |r| {
            r["identification"]["competing_events"]["series"] = json!("R")
        })],
    );
    refused(
        "followups.dynamic.request.json",
        &[
            (
                "a dynamic intervention declares regimes, not constant levels",
                |r| r["estimand"]["interventions"]["levels"] = json!([1.0]),
            ),
            ("no dynamic regime is declared", |r| {
                r["estimand"]["interventions"]["regimes"] = json!([]);
                r["estimand"]["contrasts"] = json!([]);
            }),
            ("rule under", |r| {
                r["estimand"]["interventions"]["regimes"][0] = part(
                    "followups.dose_rule.request.json",
                    &["estimand", "interventions", "regimes"],
                )[0]
                .clone();
                r["estimand"]["contrasts"] = json!([]);
            }),
            ("reads 'ZZ', which is not a declared mediator", |r| {
                r["estimand"]["interventions"]["regimes"][0]["mediator"] = json!("ZZ")
            }),
        ],
    );
    refused(
        "followups.dose_rule.request.json",
        &[(
            "the dose covariate 'ZZ' is not a declared baseline covariate",
            |r| {
                r["estimand"]["interventions"]["regimes"][0]["dose"] =
                    json!({"source": "covariate", "id": "ZZ"})
            },
        )],
    );
}
