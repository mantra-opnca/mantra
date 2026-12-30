//! What a decision request is refused for, by name (issue #66): the decision variables and how they
//! bind into the events, the criteria and their roles, the combination rule, the strategy guards
//! and the epistemic inputs. An explicit refusal is part of the contract, so each case here is the
//! smallest edit of a valid request that breaks exactly one rule, and the assertion is on the
//! message that rule gives. The valid request itself is run first, so a refusal cannot be a
//! side-effect of a broken base.

use mantra_data::{CanonicalEventDocument, EventKind};
use mantra_design::{
    run_decision_with, DecisionReport, DecisionRequest, Statistic, UncertaintyInputs,
};
use mantra_engine::derived_metrics::{ParameterDraw, ParameterDraws};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn root() -> String {
    format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn plan() -> (ExecutableModelPlan, String) {
    let package =
        load_model_package(&std::fs::read(format!("{}/decision_oral.model.json", root())).unwrap())
            .unwrap()
            .package;
    let hash = package.semantic_hash().unwrap();
    (package.compile().unwrap(), hash)
}

fn document() -> CanonicalEventDocument {
    mantra_data::load_event_document(
        &std::fs::read(format!("{}/decision_oral.events.json", root())).unwrap(),
    )
    .unwrap()
    .document
}

fn metric(kind: Value) -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 12.0}, "event_side": "after"},
           "metric": kind})
}

fn integral() -> Value {
    metric(json!({"kind": "integral"}))
}

fn loss(id: &str) -> Value {
    json!({"id": id, "role": "objective",
           "statistic": {"kind": "target_loss", "metric": integral(),
                          "error": "log_ratio", "target": 12.0, "reduction": "rmse"}})
}

fn summary(id: &str, role: &str, extra: Value) -> Value {
    let mut criterion = json!({"id": id, "role": role,
        "statistic": {"kind": "metric_summary", "summary": "maximum", "metric": integral()}});
    for (key, value) in extra.as_object().unwrap() {
        criterion[key] = value.clone();
    }
    criterion
}

/// A valid request: one shared dose amount from two candidates, one RMSE objective, enumerated.
fn base() -> Value {
    json!({
        "schema_version": "mantra.decision-request/v1alpha1",
        "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                        "domain": {"kind": "discrete", "values": [10.0, 20.0]}, "unit": "mg"}],
        "criteria": [loss("auc")],
        "strategy": {"kind": "enumerate"}
    })
}

/// Sets a decision's kind together with the unit the event document's field is in.
fn set_kind(request: &mut Value, kind: &str) {
    request["decisions"][0]["kind"] = json!(kind);
    request["decisions"][0]["unit"] = json!(match kind {
        "event_amount" => "mg",
        "infusion_rate" => "mg/h",
        _ => "h",
    });
}

fn attempt(
    request: &DecisionRequest,
    edit_document: impl FnOnce(&mut CanonicalEventDocument),
    inputs: &UncertaintyInputs,
) -> mantra_types::Result<DecisionReport> {
    let (plan, hash) = plan();
    let mut template = document();
    edit_document(&mut template);
    run_decision_with(
        &plan,
        &template,
        request,
        &RuntimePolicy::default(),
        &hash,
        inputs,
    )
}

fn parse(request: Value) -> DecisionRequest {
    serde_json::from_value(request).unwrap()
}

/// The message of the refusal `edit` of the valid request provokes.
fn refusal(edit: impl FnOnce(&mut Value)) -> String {
    let mut request = base();
    edit(&mut request);
    attempt(&parse(request), |_| {}, &UncertaintyInputs::default())
        .expect_err("the edited request must be refused")
        .to_string()
}

fn refusal_with(edit: impl FnOnce(&mut Value), inputs: UncertaintyInputs) -> String {
    let mut request = base();
    edit(&mut request);
    attempt(&parse(request), |_| {}, &inputs)
        .expect_err("the edited request must be refused")
        .to_string()
}

fn assert_refused(expected: &str, edit: impl FnOnce(&mut Value)) {
    let error = refusal(edit);
    assert!(error.contains(expected), "`{error}` lacks `{expected}`");
}

#[test]
fn the_base_request_evaluates_so_that_each_refusal_below_is_the_edit_alone() {
    let report = attempt(&parse(base()), |_| {}, &UncertaintyInputs::default()).unwrap();
    assert_eq!(report.candidates.len(), 2);
    assert!(report.candidates.iter().all(|c| c.failure.is_none()));
}

/// `child-01`, of the LIGHT group, reaches a steady state before its first dose.
fn with_a_steady_state(document: &mut CanonicalEventDocument) {
    let first = document
        .records
        .iter()
        .find(|record| record.subject.0 == "child-01")
        .unwrap()
        .clone();
    let row = document.records.iter().map(|r| r.source_row).max().unwrap() + 1;
    document.records.push(mantra_data::EventRecord {
        order: Some(-1),
        source_row: row,
        event: serde_json::from_value(json!({"kind": "reset", "steady_state": {
            "administration": "extravascular", "amount": 100.0, "interval": 12.0,
            "mode": "replace"}}))
        .unwrap(),
        ..first
    });
}

/// A steady-state reset states its own regimen, so a decided dose would leave the subject at the
/// old doses' periodic state (issue #495). Only the subjects whose doses move are asked.
#[test]
fn a_decided_dose_is_refused_for_a_subject_whose_steady_state_states_another() {
    let decided = |group: Option<&str>| {
        let mut request = base();
        if let Some(group) = group {
            request["decisions"][0]["selector"] =
                json!({"kind": "dose_tag", "tag": "GROUP", "level": group});
        }
        attempt(
            &parse(request),
            with_a_steady_state,
            &UncertaintyInputs::default(),
        )
    };
    // Each candidate is refused by name and stays in the report's count; none is selected.
    for group in [None, Some("LIGHT")] {
        let report = decided(group).unwrap();
        assert!(!report.candidates.is_empty() && report.selection.selected.is_none());
        assert_eq!(report.provenance.candidates_failed, report.candidates.len());
        for candidate in &report.candidates {
            let failure = candidate.failure.as_deref().expect("a refused candidate");
            assert!(
                failure.contains("decision `dose` changes the doses of subject child-01")
                    && failure.contains("#495"),
                "{failure}"
            );
        }
    }
    let report = decided(Some("HEAVY")).unwrap();
    assert!(report.candidates.iter().all(|c| c.failure.is_none()));
}

// ---- decision variables ---------------------------------------------------------------------------

#[test]
fn a_decision_domain_is_refused_when_it_is_empty_duplicated_unnatural_or_inverted() {
    assert_refused("decision `dose` has an empty discrete domain", |r| {
        r["decisions"][0]["domain"]["values"] = json!([]);
    });
    assert_refused("decision `dose` lists a duplicate discrete value", |r| {
        r["decisions"][0]["domain"]["values"] = json!([10.0, 20.0, 10.0]);
    });
    // A dose amount is positive; a lag or a time is not negative.
    assert_refused(
        "decision `dose`: value -5 is outside the natural domain of EventAmount",
        |r| r["decisions"][0]["domain"]["values"] = json!([10.0, -5.0]),
    );
    assert_refused(
        "value 0 is outside the natural domain of EventAmount",
        |r| r["decisions"][0]["domain"]["values"] = json!([0.0]),
    );
    assert_refused("value -1 is outside the natural domain of EventLag", |r| {
        set_kind(r, "event_lag");
        r["decisions"][0]["domain"]["values"] = json!([-1.0]);
    });
    assert_refused("a continuous domain needs finite lower < upper", |r| {
        r["decisions"][0]["domain"] = json!({"kind": "continuous", "lower": 5.0, "upper": 5.0});
        r["strategy"] = json!({"kind": "optimize"});
    });
    assert_refused("initial lies outside [lower, upper]", |r| {
        r["decisions"][0]["domain"] =
            json!({"kind": "continuous", "lower": 5.0, "upper": 50.0, "initial": 51.0});
        r["strategy"] = json!({"kind": "optimize"});
    });
}

#[test]
fn a_zero_valued_lag_or_time_is_natural_and_a_zero_valued_amount_is_not() {
    // The boundary of the two natural domains: lag and time admit 0, an amount, an interval, a
    // rate and a duration do not.
    for kind in ["event_lag", "event_time"] {
        let mut request = base();
        set_kind(&mut request, kind);
        request["decisions"][0]["domain"]["values"] = json!([0.0]);
        // Moving a time to 0 puts the second dose on the first; the lag at 0 is simply the
        // default. Either way the request itself is admitted, so only the candidate may fail.
        assert!(attempt(&parse(request), |_| {}, &UncertaintyInputs::default()).is_ok());
    }
    for kind in ["dose_interval", "infusion_rate", "infusion_duration"] {
        let name = match kind {
            "dose_interval" => "DoseInterval",
            "infusion_rate" => "InfusionRate",
            _ => "InfusionDuration",
        };
        assert_refused(
            &format!("value 0 is outside the natural domain of {name}"),
            |r| {
                set_kind(r, kind);
                r["decisions"][0]["domain"]["values"] = json!([0.0]);
            },
        );
    }
}

#[test]
fn decision_ids_selectors_and_claims_must_be_unambiguous() {
    assert_refused("duplicate decision id `dose`", |r| {
        let again = r["decisions"][0].clone();
        r["decisions"].as_array_mut().unwrap().push(again);
    });
    assert_refused(
        "decision `dose`: its selector matches no dose record",
        |r| {
            r["decisions"][0]["selector"] =
                json!({"kind": "dose_tag", "tag": "GROUP", "level": "NOBODY"});
        },
    );
    assert_refused(
        "decision `dose`: its selector matches no dose record",
        |r| {
            r["decisions"][0]["selector"] = json!({"kind": "subjects", "subjects": ["ghost"]});
        },
    );
    // Two decisions that write the amount of the same record: the second names the first.
    assert_refused(
        "decisions `dose` and `light` both bind the `amount` of source row 0",
        |r| {
            r["decisions"].as_array_mut().unwrap().push(json!({
                "id": "light", "kind": "event_amount",
                "selector": {"kind": "dose_tag", "tag": "GROUP", "level": "LIGHT"},
                "domain": {"kind": "discrete", "values": [5.0]}, "unit": "mg"}));
        },
    );
    // A different field of the same records is not a claim on the amount.
    let mut request = base();
    request["decisions"].as_array_mut().unwrap().push(json!({
        "id": "lag", "kind": "event_lag", "selector": {"kind": "all_doses"},
        "domain": {"kind": "discrete", "values": [0.0, 0.5]}, "unit": "h"}));
    let report = attempt(&parse(request), |_| {}, &UncertaintyInputs::default()).unwrap();
    assert_eq!(report.candidates.len(), 4);
}

#[test]
fn bands_and_policies_need_declared_covariates_and_valid_cutpoints() {
    let banded = |covariate: &str, cutpoints: Value| {
        let covariate = covariate.to_string();
        move |r: &mut Value| {
            r["decisions"][0]["bands"] = json!({"covariate": covariate, "cutpoints": cutpoints});
        }
    };
    assert_refused(
        "band cutpoints must be finite and strictly increasing",
        banded("WT", json!([30.0, 10.0])),
    );
    assert_refused(
        "band cutpoints must be finite and strictly increasing",
        banded("WT", json!([30.0, 30.0])),
    );
    assert_refused(
        "decision `dose`: covariate `AGE` is not declared in the event document",
        banded("AGE", json!([30.0])),
    );
    assert_refused("`policy` and `bands` are exclusive", |r| {
        r["decisions"][0]["bands"] = json!({"covariate": "WT", "cutpoints": [30.0]});
        r["decisions"][0]["policy"] =
            json!({"kind": "linear", "covariate": "WT", "reference": 30.0});
    });
    assert_refused(
        "decision `dose`: covariate `AGE` is not declared in the event document",
        |r| {
            r["decisions"][0]["policy"] =
                json!({"kind": "linear", "covariate": "AGE", "reference": 30.0});
        },
    );
    // A subject without a numeric value for the banding covariate is named.
    let mut request = base();
    request["decisions"][0]["bands"] = json!({"covariate": "WT", "cutpoints": [30.0]});
    let error = attempt(
        &parse(request),
        |template| {
            template.records.retain(|r| {
                !(r.subject.0 == "child-03" && matches!(r.event, EventKind::CovariateValue { .. }))
            });
        },
        &UncertaintyInputs::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("subject child-03 has no numeric value for covariate `WT`"),
        "{error}"
    );
}

#[test]
fn regimen_decisions_cannot_be_banded_or_mis_kinded() {
    let regimen = |selector: Value, kind: &str| {
        let kind = kind.to_string();
        move |r: &mut Value| {
            set_kind(r, &kind);
            r["decisions"][0]["selector"] = selector.clone();
        }
    };
    assert_refused(
        "`dose_interval` binds the regimen period (selector `regimen_period`), not one action",
        regimen(
            json!({"kind": "regimen_action", "index": 0}),
            "dose_interval",
        ),
    );
    assert_refused(
        "the regimen period is decided by `dose_interval` only",
        regimen(json!({"kind": "regimen_period"}), "event_amount"),
    );
    assert_refused(
        "a regimen is shared by every subject, so a regimen decision takes one value",
        |r| {
            set_kind(r, "dose_interval");
            r["decisions"][0]["selector"] = json!({"kind": "regimen_period"});
            r["decisions"][0]["bands"] = json!({"covariate": "WT", "cutpoints": [30.0]});
        },
    );
    // Two decisions on the same regimen field.
    assert_refused(
        "binds a regimen field another decision already binds",
        |r| {
            set_kind(r, "dose_interval");
            r["decisions"][0]["selector"] = json!({"kind": "regimen_period"});
            let mut again = r["decisions"][0].clone();
            again["id"] = json!("again");
            r["decisions"].as_array_mut().unwrap().push(again);
        },
    );
    // A regimen decision with metrics that declare no regimen would not move any criterion.
    assert_refused("every metric of the request must declare one", |r| {
        set_kind(r, "dose_interval");
        r["decisions"][0]["selector"] = json!({"kind": "regimen_period"});
    });
}

#[test]
fn moving_two_doses_onto_one_instant_without_explicit_order_fails_the_candidate_by_name() {
    // Both doses of every subject carry order 0 in the fixture; with the orders removed, a
    // decision that puts both at 12 h makes their execution order ambiguous.
    let mut request = base();
    set_kind(&mut request, "event_time");
    request["decisions"][0]["domain"]["values"] = json!([12.0]);
    let report = attempt(
        &parse(request),
        |template| {
            for record in &mut template.records {
                if matches!(record.event, EventKind::Dose { .. }) {
                    record.order = None;
                }
            }
        },
        &UncertaintyInputs::default(),
    )
    .unwrap();
    let candidate = &report.candidates[0];
    assert_eq!(format!("{:?}", candidate.status), "Failed");
    let failure = candidate.failure.as_ref().unwrap();
    assert!(
        failure.starts_with("materialisation: validation error: candidate places source rows 0 and 1 of subject child-01 at the same time 12"),
        "{failure}"
    );
    assert!(failure.contains("without explicit order"));
    // The same decision with distinct explicit orders (the first dose before the second) is an
    // ordinary candidate: the check is for ambiguity, not for simultaneity.
    let mut ordered = base();
    set_kind(&mut ordered, "event_time");
    ordered["decisions"][0]["domain"]["values"] = json!([12.0]);
    let report = attempt(
        &parse(ordered),
        |template| {
            for record in &mut template.records {
                if matches!(record.event, EventKind::Dose { .. }) {
                    record.order = Some(if record.time == 0.0 { 0 } else { 1 });
                }
            }
        },
        &UncertaintyInputs::default(),
    )
    .unwrap();
    // It materialised (it has a fingerprint) and was scored: with both doses at 12 h the AUC over
    // [0, 12] is zero, which a log ratio cannot take, so the criterion is not evaluable. That is a
    // different failure from an ambiguous order.
    let candidate = &report.candidates[0];
    assert!(candidate.fingerprint.is_some());
    let failure = candidate.failure.as_ref().unwrap();
    assert!(
        failure.starts_with("criterion `auc` not evaluable: 0 failed and 12 not-ok"),
        "{failure}"
    );
    // Issue #420: each not-ok realisation is named, here with the loss that cannot read its value.
    let named = &candidate.criteria[0].not_ok_realisations;
    assert_eq!(named.len(), 12);
    for realisation in named {
        assert!(realisation.world.is_none());
        assert_eq!(realisation.metric, "integral of DV");
        assert_eq!(
            realisation.status,
            Some(mantra_engine::derived_metrics::MetricStatus::Ok)
        );
        assert_eq!(
            realisation.reason.as_deref(),
            Some("the target loss is not defined at the metric's value 0")
        );
    }
    let subjects: std::collections::BTreeSet<_> =
        named.iter().map(|r| r.subject.as_str()).collect();
    assert_eq!(subjects.len(), 12);
}

/// Issue #420: a criterion over realisations whose metric did not converge names each one with
/// its subject, draw, status and the metric's own error estimate against its tolerance, so the
/// realisations can be found and rerun alone.
#[test]
fn a_criterion_names_each_realisation_whose_metric_did_not_converge() {
    let mut request = base();
    request["criteria"] = json!([summary(
        "auc",
        "objective",
        json!({"direction": "minimize"})
    )]);
    request["numerics"] = json!({"maximum_refinements": 1});
    let report = attempt(&parse(request), |_| {}, &UncertaintyInputs::default()).unwrap();
    let criterion = &report.candidates[0].criteria[0];
    let reason = criterion.not_evaluable.as_ref().unwrap();
    let count = criterion.denominators.not_ok;
    assert!(count > 0, "{reason}");
    assert!(
        reason.starts_with(&format!("0 failed and {count} not-ok realisation(s) of")),
        "{reason}"
    );
    let named = &criterion.not_ok_realisations;
    assert_eq!(
        named.len(),
        count.min(mantra_design::NOT_OK_REALISATIONS_NAMED)
    );
    for realisation in named {
        assert_eq!(realisation.metric, "integral of DV");
        assert_eq!(
            realisation.status,
            Some(mantra_engine::derived_metrics::MetricStatus::NotConverged)
        );
        assert_eq!(
            realisation.termination_reason.as_deref(),
            Some("maximum_refinements_reached")
        );
        let (error, tolerance) = (
            realisation.estimated_error.unwrap(),
            realisation.tolerance.unwrap(),
        );
        assert!(error > tolerance, "{realisation:?}");
        assert!(realisation.reason.is_none());
    }
    // In realisation order, and every realisation once.
    let keys: Vec<_> = named
        .iter()
        .map(|r| (r.subject.clone(), r.variability_draw))
        .collect();
    let mut sorted = keys.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(keys, sorted);
}

// ---- strategy guards ----------------------------------------------------------------------------------

#[test]
fn exact_enumeration_refuses_continuous_and_policy_decisions_and_an_oversized_product() {
    assert_refused(
        "decision `dose`: continuous domains cannot be searched by the exact enumeration strategies",
        |r| {
            r["decisions"][0]["domain"] =
                json!({"kind": "continuous", "lower": 5.0, "upper": 50.0});
        },
    );
    assert_refused(
        "decision `dose` is a covariate policy over continuous coefficients; exact enumeration cannot search it",
        |r| {
            r["decisions"][0]["policy"] =
                json!({"kind": "power", "covariate": "WT", "reference": 70.0});
        },
    );
    // 2 values over a shared decision of arity 1: 2 candidates; a cap of 1 refuses, never truncates.
    assert_refused(
        "the discrete product has 2 candidates, above `max_candidates` = 1",
        |r| {
            r["strategy"] = json!({"kind": "enumerate", "max_candidates": 1});
        },
    );
    // A banded decision has one slot per band: 3 bands of 2 values is 2^3 = 8.
    assert_refused(
        "the discrete product has 8 candidates, above `max_candidates` = 7",
        |r| {
            r["decisions"][0]["bands"] = json!({"covariate": "WT", "cutpoints": [20.0, 40.0]});
            r["strategy"] = json!({"kind": "enumerate", "max_candidates": 7});
        },
    );
}

#[test]
fn a_schema_version_and_an_empty_criteria_list_are_refused() {
    assert_refused(
        "decision request schema_version must be `mantra.decision-request/v1alpha1`",
        |r| r["schema_version"] = json!("mantra.decision-request/v0"),
    );
    assert_refused("a decision request needs at least one criterion", |r| {
        r["criteria"] = json!([]);
    });
}

// ---- criteria ------------------------------------------------------------------------------------------------

#[test]
fn a_criterion_is_refused_for_each_rule_of_its_role() {
    assert_refused("duplicate criterion id `auc`", |r| {
        let again = r["criteria"][0].clone();
        r["criteria"].as_array_mut().unwrap().push(again);
    });
    assert_refused(
        "criterion `auc`: an objective takes no relation/bound",
        |r| {
            r["criteria"][0]["relation"] = json!("<=");
            r["criteria"][0]["bound"] = json!(1.0);
        },
    );
    assert_refused(
        "criterion `peak`: an objective on this statistic needs an explicit direction",
        |r| {
            r["criteria"] = json!([summary("peak", "objective", json!({}))]);
        },
    );
    assert_refused(
        "criterion `rep`: a report criterion takes no relation, bound or direction",
        |r| {
            r["criteria"].as_array_mut().unwrap().push(summary(
                "rep",
                "report",
                json!({"direction": "minimize"}),
            ));
        },
    );
    assert_refused(
        "criterion `cap`: a constraint needs `relation` and `bound`",
        |r| {
            r["criteria"].as_array_mut().unwrap().push(summary(
                "cap",
                "hard_constraint",
                json!({"relation": "<="}),
            ));
        },
    );
    assert_refused("criterion `cap`: a constraint takes no direction", |r| {
        r["criteria"].as_array_mut().unwrap().push(summary(
            "cap",
            "hard_constraint",
            json!({"relation": "<=", "bound": 5.0, "direction": "minimize"}),
        ));
    });
    assert_refused(
        "criterion `soft`: a soft constraint needs an explicit penalty `weight` and `scale`",
        |r| {
            r["criteria"].as_array_mut().unwrap().push(summary(
                "soft",
                "soft_constraint",
                json!({"relation": "<=", "bound": 5.0, "weight": 2.0}),
            ));
        },
    );
    assert_refused("criterion `auc`: weight must be positive and finite", |r| {
        r["criteria"][0]["weight"] = json!(-1.0);
    });
    assert_refused("criterion `auc`: scale must be positive and finite", |r| {
        r["criteria"][0]["scale"] = json!(0.0);
    });
}

#[test]
fn a_non_finite_target_or_bound_is_refused_where_json_cannot_even_state_it() {
    // JSON has no NaN, but the typed request does, and the evaluator must not be the first place
    // it is noticed.
    let mut request = parse(base());
    if let Statistic::TargetLoss { target, .. } = &mut request.criteria[0].statistic {
        *target = f64::NAN;
    }
    let error = attempt(&request, |_| {}, &UncertaintyInputs::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("criterion `auc`: target must be finite"),
        "{error}"
    );

    let mut request = base();
    request["criteria"].as_array_mut().unwrap().push(summary(
        "cap",
        "hard_constraint",
        json!({"relation": "<=", "bound": 5.0}),
    ));
    let mut request = parse(request);
    request.criteria[1].bound = Some(f64::INFINITY);
    let error = attempt(&request, |_| {}, &UncertaintyInputs::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("criterion `cap`: bound must be finite"),
        "{error}"
    );
}

#[test]
fn a_target_loss_needs_a_target_its_error_can_be_taken_against_and_attainment_needs_conditions() {
    assert_refused("a log_ratio error needs a positive target", |r| {
        r["criteria"][0]["statistic"]["target"] = json!(0.0);
    });
    assert_refused("a log_ratio error needs a positive target", |r| {
        r["criteria"][0]["statistic"]["target"] = json!(-3.0);
    });
    assert_refused("a relative error needs a non-zero target", |r| {
        r["criteria"][0]["statistic"]["error"] = json!("relative");
        r["criteria"][0]["statistic"]["target"] = json!(0.0);
    });
    assert_refused("attainment needs at least one condition", |r| {
        r["criteria"].as_array_mut().unwrap().push(json!({
            "id": "att", "role": "report",
            "statistic": {"kind": "attainment", "conditions": []}}));
    });
    // An absolute error against a zero target is a plain difference and is admitted.
    let mut request = base();
    request["criteria"][0]["statistic"]["error"] = json!("absolute");
    request["criteria"][0]["statistic"]["target"] = json!(0.0);
    assert!(attempt(&parse(request), |_| {}, &UncertaintyInputs::default()).is_ok());
}

#[test]
fn a_scope_must_name_subjects_a_banded_decision_or_a_tag_that_exists() {
    let scoped = |scope: Value| {
        move |r: &mut Value| {
            r["criteria"].as_array_mut().unwrap().push(summary(
                "rep",
                "report",
                json!({"scope": scope.clone()}),
            ));
        }
    };
    assert_refused(
        "scope names unknown subject ghost",
        scoped(json!({"kind": "subjects", "subjects": ["child-01", "ghost"]})),
    );
    assert_refused(
        "scope refers to `dose`, which is not a banded decision",
        scoped(json!({"kind": "band", "decision": "dose", "index": 0})),
    );
    assert_refused(
        "a criterion scope resolves to no subject",
        scoped(json!({"kind": "dose_tag", "tag": "GROUP", "level": "NOBODY"})),
    );
    // A band beyond the last has no subject either.
    assert_refused("a criterion scope resolves to no subject", |r| {
        r["decisions"][0]["bands"] = json!({"covariate": "WT", "cutpoints": [30.0]});
        r["criteria"].as_array_mut().unwrap().push(summary(
            "rep",
            "report",
            json!({"scope": {"kind": "band", "decision": "dose", "index": 5}}),
        ));
    });
}

// ---- combination rules ---------------------------------------------------------------------------------------------

#[test]
fn each_combination_rule_refuses_the_objectives_it_cannot_combine() {
    let with = |combination: Value, criteria: Vec<Value>| {
        move |r: &mut Value| {
            r["combination"] = combination.clone();
            r["criteria"] = json!(criteria.clone());
        }
    };
    let weighted = |id: &str, weight: Option<f64>, scale: Option<f64>| {
        let mut criterion = loss(id);
        if let Some(w) = weight {
            criterion["weight"] = json!(w);
        }
        if let Some(s) = scale {
            criterion["scale"] = json!(s);
        }
        criterion
    };
    assert_refused(
        "`constrained_objective` needs exactly one objective, found 2",
        with(
            json!({"kind": "constrained_objective"}),
            vec![loss("a"), loss("b")],
        ),
    );
    assert_refused(
        "`constrained_objective` needs exactly one objective, found 0",
        with(
            json!({"kind": "constrained_objective"}),
            vec![summary("rep", "report", json!({}))],
        ),
    );
    assert_refused(
        "`weighted` needs at least one objective",
        with(
            json!({"kind": "weighted"}),
            vec![summary("rep", "report", json!({}))],
        ),
    );
    assert_refused(
        "`weighted` needs an explicit `weight` and `scale` on every objective",
        with(
            json!({"kind": "weighted"}),
            vec![
                weighted("a", Some(1.0), Some(1.0)),
                weighted("b", Some(1.0), None),
            ],
        ),
    );
    assert_refused(
        "`pareto` needs at least two objectives",
        with(json!({"kind": "pareto"}), vec![loss("a")]),
    );
    assert_refused(
        "`lexicographic` needs at least one objective",
        with(
            json!({"kind": "lexicographic"}),
            vec![summary("rep", "report", json!({}))],
        ),
    );
    assert_refused(
        "`lexicographic` needs a `priority` on every objective",
        with(json!({"kind": "lexicographic"}), vec![loss("a")]),
    );
    let mut first = loss("a");
    first["priority"] = json!(1);
    let mut second = loss("b");
    second["priority"] = json!(1);
    assert_refused(
        "duplicate objective priority 1",
        with(json!({"kind": "lexicographic"}), vec![first, second]),
    );
}

// ---- epistemic inputs -------------------------------------------------------------------------------------------------

fn draws(count: usize) -> ParameterDraws {
    let (plan, _) = plan();
    ParameterDraws {
        draws: (0..count)
            .map(|source_draw| ParameterDraw {
                source_draw,
                model: Ok(plan.clone()),
            })
            .collect(),
        source: BTreeMap::new(),
    }
}

fn scenarios(ids: &[&str]) -> Vec<(String, ExecutableModelPlan)> {
    let (plan, _) = plan();
    ids.iter()
        .map(|id| ((*id).to_string(), plan.clone()))
        .collect()
}

fn treatment(name: &str) -> impl FnOnce(&mut Value) + '_ {
    move |r| r["parameter_treatment"] = json!(name)
}

#[test]
fn inputs_and_options_a_treatment_cannot_use_are_refused() {
    let error = refusal_with(
        |_| {},
        UncertaintyInputs {
            draws: None,
            scenarios: scenarios(&["a"]),
        },
    );
    assert!(
        error.contains("`conditional_point_estimate`: they would be ignored"),
        "{error}"
    );
    let error = refusal_with(
        |_| {},
        UncertaintyInputs {
            draws: Some(draws(2)),
            scenarios: Vec::new(),
        },
    );
    assert!(error.contains("they would be ignored"), "{error}");
    assert_refused(
        "`robustness.tail_fraction` applies to `worst_case_over_draws` only",
        |r| {
            r["robustness"] = json!({"tail_fraction": 0.5});
        },
    );
    assert_refused(
        "population `parameter_uncertainty` needs parameter draws",
        |r| {
            r["population"] =
                json!({"kind": "parameter_uncertainty", "variability_draws": 2, "seed": 1});
        },
    );
    assert_refused(
        "`reoptimize_per_world` needs an epistemic treatment with more than one world",
        |r| r["robustness"] = json!({"reoptimize_per_world": true}),
    );
}

#[test]
fn draw_treatments_need_a_non_empty_draw_set_and_a_tail_fraction_in_range() {
    let error = refusal_with(
        treatment("expected_over_parameter_draws"),
        UncertaintyInputs::default(),
    );
    assert!(error.contains("needs outer parameter draws"), "{error}");
    let error = refusal_with(
        treatment("expected_over_parameter_draws"),
        UncertaintyInputs {
            draws: Some(draws(0)),
            scenarios: Vec::new(),
        },
    );
    assert!(error.contains("the parameter-draw set is empty"), "{error}");
    let error = refusal_with(
        treatment("worst_case_over_draws"),
        UncertaintyInputs {
            draws: Some(draws(2)),
            scenarios: scenarios(&["a"]),
        },
    );
    assert!(
        error.contains("scenario models apply to `scenario_set` only"),
        "{error}"
    );
    for fraction in [0.0, 1.5, -0.25] {
        let error = refusal_with(
            |r| {
                r["parameter_treatment"] = json!("worst_case_over_draws");
                r["robustness"] = json!({"tail_fraction": fraction});
            },
            UncertaintyInputs {
                draws: Some(draws(2)),
                scenarios: Vec::new(),
            },
        );
        assert!(
            error.contains(&format!("`tail_fraction` {fraction} must lie in (0, 1]")),
            "{error}"
        );
    }
}

#[test]
fn a_scenario_set_needs_declared_weights_and_exactly_the_models_it_declares() {
    let scenario_request = |declared: Value| {
        move |r: &mut Value| {
            r["parameter_treatment"] = json!("scenario_set");
            r["robustness"] = json!({"scenarios": declared.clone()});
        }
    };
    let error = refusal_with(
        scenario_request(json!([{"id": "a", "weight": 1.0}])),
        UncertaintyInputs {
            draws: Some(draws(2)),
            scenarios: scenarios(&["a"]),
        },
    );
    assert!(
        error.contains("parameter draws apply to the draw treatments only"),
        "{error}"
    );
    let error = refusal_with(
        scenario_request(json!([])),
        UncertaintyInputs {
            draws: None,
            scenarios: scenarios(&["a"]),
        },
    );
    assert!(
        error.contains("`scenario_set` needs declared `robustness.scenarios` weights"),
        "{error}"
    );
    let error = refusal_with(
        scenario_request(json!([{"id": "a", "weight": 1.0}])),
        UncertaintyInputs::default(),
    );
    assert!(
        error.contains("`scenario_set` needs declared `robustness.scenarios` weights"),
        "{error}"
    );
    for weight in [0.0, -1.0] {
        let error = refusal_with(
            scenario_request(json!([{"id": "a", "weight": weight}])),
            UncertaintyInputs {
                draws: None,
                scenarios: scenarios(&["a"]),
            },
        );
        assert!(
            error.contains("scenario `a`: weight must be positive and finite"),
            "{error}"
        );
    }
    let error = refusal_with(
        scenario_request(json!([{"id": "a", "weight": 1.0}, {"id": "b", "weight": 1.0}])),
        UncertaintyInputs {
            draws: None,
            scenarios: scenarios(&["a"]),
        },
    );
    assert!(
        error.contains("scenario `b` has no supplied model"),
        "{error}"
    );
    let error = refusal_with(
        scenario_request(json!([{"id": "a", "weight": 1.0}])),
        UncertaintyInputs {
            draws: None,
            scenarios: scenarios(&["a", "stray"]),
        },
    );
    assert!(
        error.contains("scenario model `stray` has no declared weight in `robustness.scenarios`"),
        "{error}"
    );
}

#[test]
fn a_scenario_set_normalises_its_declared_weights_and_minimax_takes_the_worst() {
    let mut request = base();
    request["parameter_treatment"] = json!("scenario_set");
    request["robustness"] = json!({"scenarios": [{"id": "a", "weight": 3.0}, {"id": "b", "weight": 1.0}],
               "scenario_rule": "minimax"});
    let inputs = UncertaintyInputs {
        draws: None,
        scenarios: scenarios(&["a", "b"]),
    };
    let report = attempt(&parse(request), |_| {}, &inputs).unwrap();
    assert_eq!(report.provenance.aggregation, "worst_case");
    let by_world = &report.candidates[0].criteria[0].by_world;
    let weights: Vec<f64> = by_world.iter().map(|w| w.weight).collect();
    assert_eq!(weights, vec![0.75, 0.25]);
}

#[test]
fn reoptimizing_per_world_needs_a_main_decision_to_measure_regret_against() {
    // No candidate satisfies the constraint, so the main strategy selects nothing, and a regret
    // is a difference from a selection that does not exist.
    let mut request = base();
    request["parameter_treatment"] = json!("expected_over_parameter_draws");
    request["robustness"] = json!({"reoptimize_per_world": true});
    request["criteria"].as_array_mut().unwrap().push(summary(
        "cap",
        "hard_constraint",
        json!({"relation": "<=", "bound": 1e-9}),
    ));
    let inputs = UncertaintyInputs {
        draws: Some(draws(2)),
        scenarios: Vec::new(),
    };
    let error = attempt(&parse(request), |_| {}, &inputs)
        .unwrap_err()
        .to_string();
    assert_eq!(
        error,
        "validation error: `reoptimize_per_world` needs a selected main decision to measure regret against; the main strategy found none"
    );
}

#[test]
fn every_world_not_evaluable_inside_stays_a_named_failure_of_the_aggregate() {
    // Both doses moved to 12 h leave AUC(0-12) at zero in every world, which a log ratio cannot
    // take: the criterion is not evaluable per world, and the aggregate says so rather than
    // averaging over the worlds that happened to have a value.
    let mut request = base();
    request["parameter_treatment"] = json!("expected_over_parameter_draws");
    set_kind(&mut request, "event_time");
    request["decisions"][0]["domain"]["values"] = json!([12.0]);
    let inputs = UncertaintyInputs {
        draws: Some(draws(2)),
        scenarios: Vec::new(),
    };
    let report = attempt(
        &parse(request),
        |template| {
            for record in &mut template.records {
                if matches!(record.event, EventKind::Dose { .. }) {
                    record.order = Some(if record.time == 0.0 { 0 } else { 1 });
                }
            }
        },
        &inputs,
    )
    .unwrap();
    let criterion = &report.candidates[0].criteria[0];
    assert!(criterion.value.is_none());
    let reason = criterion.not_evaluable.as_ref().unwrap();
    assert!(
        reason.starts_with("2 of 2 worlds not evaluable (a failed world stays in the denominator, never dropped): draw_0: 0 failed and 12 not-ok"),
        "{reason}"
    );
    assert!(
        reason.contains("; draw_1: 0 failed and 12 not-ok"),
        "{reason}"
    );
    assert_eq!(criterion.by_world.len(), 2);
    assert!(criterion
        .by_world
        .iter()
        .all(|w| w.value.is_none() && !w.in_aggregate));
    // Both worlds' denominators are summed.
    assert_eq!(criterion.denominators.requested, 24);
    assert_eq!(criterion.denominators.not_ok, 24);
    // And each world's not-ok realisations are named under the world (issue #420).
    let worlds: Vec<_> = criterion
        .not_ok_realisations
        .iter()
        .map(|r| r.world.as_deref().unwrap())
        .collect();
    assert_eq!(worlds.len(), 24);
    assert!(worlds[..12].iter().all(|w| *w == "draw_0"));
    assert!(worlds[12..].iter().all(|w| *w == "draw_1"));
}

#[test]
fn a_runtime_policy_every_evaluation_would_refuse_is_refused_before_any_candidate() {
    // Issue #444: checked once at the start, by name, never per candidate.
    let (plan, hash) = plan();
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.tolerances.rtol = 0.5;
    let error = run_decision_with(
        &plan,
        &document(),
        &parse(base()),
        &policy,
        &hash,
        &UncertaintyInputs::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("generic_ode rtol must be finite and in (0, 0.01]"),
        "{error}"
    );
}
