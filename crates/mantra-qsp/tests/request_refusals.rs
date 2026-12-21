//! The slice-4 and slice-5 requests' own checks (issue #329; `docs/qsp-vpop.md`,
//! `docs/qsp-sbi.md`): every number of a cohort, VPop, surrogate-cohort or ABC request that is not
//! declared well, and every read of an output the protocol does not declare, is refused by name
//! before anything is simulated; a ledger of another schema is refused; and a rule reading the
//! least value over its times reads exactly that.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::abc::AbcRequest;
use mantra_qsp::cohort::{read_ledger, run, CohortRequest};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::surrogate::SurrogateCohortRequest;
use mantra_qsp::vpop::VpopRequest;
use serde_json::{json, Value};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);
const TIMES: [f64; 4] = [0.5, 2.0, 8.0, 40.0];

fn package() -> ModelPackage {
    load_model_package(&std::fs::read(FIXTURE).unwrap())
        .unwrap()
        .package
}

fn protocol() -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-requests",
        "context_of_use": {
            "question": "Which requests are well declared?",
            "intended_outputs": ["complex concentration"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{
            "id": "baseline",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {"policy": "declared"},
            "interventions": [],
            "outputs": [{"endpoint": "COMPLEX", "times": TIMES}]
        }]
    }))
    .unwrap()
}

fn axes() -> Value {
    json!([
        {"parameter": "KON", "unit": "L/(nmol.h)", "lower": 0.05, "upper": 5.0,
         "measure": {"kind": "uniform", "chart": "natural"}},
        {"parameter": "KOFF", "unit": "1/h", "lower": 0.02, "upper": 2.0,
         "measure": {"kind": "log_normal", "median": 0.2, "sd_log": 1.5}}
    ])
}

fn cohort_value() -> Value {
    json!({
        "schema_version": "mantra.qsp-cohort-request/v1alpha1",
        "axes": axes(),
        "constraints": [{"id": "affinity", "expression": {"op": "divide",
            "numerator": {"op": "fixed", "id": "KOFF"},
            "denominator": {"op": "fixed", "id": "KON"}}, "upper": 2.0}],
        "rules": [{"id": "least", "experiment": "baseline", "endpoint": "COMPLEX",
                   "read": {"kind": "minimum_over", "times": [2.0, 8.0, 40.0]}, "lower": 0.2}],
        "candidates": 6,
        "seed": 11
    })
}

fn policy() -> RuntimePolicy {
    let mut policy = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

#[test]
fn a_cohort_request_not_declared_well_is_refused_by_name() {
    let protocol = protocol();
    let refused = |edit: &dyn Fn(&mut Value), needle: &str| {
        let mut value = cohort_value();
        edit(&mut value);
        let request: CohortRequest = serde_json::from_value(value).unwrap();
        let error = request.validate(&protocol).unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    let valid: CohortRequest = serde_json::from_value(cohort_value()).unwrap();
    assert!(valid.validate(&protocol).is_ok());
    refused(
        &|v| v["schema_version"] = json!("mantra.qsp-cohort-request/v0"),
        "cohort request schema",
    );
    refused(&|v| v["axes"] = json!([]), "at least one axis");
    refused(
        &|v| v["axes"][0]["upper"] = json!(0.01),
        "axis `KON` needs finite bounds with lower below upper",
    );
    refused(
        &|v| v["axes"][1]["measure"]["median"] = json!(-0.2),
        "axis `KOFF`'s log-normal measure needs a positive finite median",
    );
    refused(
        &|v| v["axes"][1]["measure"]["sd_log"] = json!(0.0),
        "positive finite median and sd_log",
    );
    refused(
        &|v| {
            let first = v["constraints"][0].clone();
            v["constraints"].as_array_mut().unwrap().push(first);
        },
        "constraint id `affinity` is used twice",
    );
    refused(
        &|v| {
            v["constraints"][0].as_object_mut().unwrap().remove("upper");
        },
        "`affinity` declares neither bound",
    );
    refused(
        &|v| v["constraints"][0]["lower"] = json!(3.0),
        "`affinity`'s lower bound is not below its upper bound",
    );
    refused(
        &|v| v["rules"][0]["read"]["times"] = json!([]),
        "rule `least` reads no time",
    );
    refused(
        &|v| v["rules"][0]["experiment"] = json!("washout"),
        "reads experiment `washout`, which the protocol does not declare",
    );
}

#[test]
fn a_minimum_rule_reads_the_least_value_at_its_times_and_a_natural_axis_its_box() {
    let request: CohortRequest = serde_json::from_value(cohort_value()).unwrap();
    let cohort = run(&package(), &protocol(), &request, &policy()).unwrap();
    let ledger = read_ledger(&cohort.ledger, None).unwrap();
    let mut simulated = 0;
    for row in &ledger.rows {
        // The natural chart is uniform over the box itself.
        assert!((0.05..=5.0).contains(&row.point[0]));
        if row.outputs.is_empty() {
            continue;
        }
        simulated += 1;
        let values = &row.outputs[0].values;
        let least = values[1].min(values[2]).min(values[3]);
        assert_eq!(row.rules[0].value, least);
        assert_eq!(row.rules[0].margin, least - 0.2);
    }
    assert!(simulated > 0);

    // A ledger whose header names another schema is refused, digest or not.
    let text = String::from_utf8(cohort.ledger).unwrap();
    let renamed = text.replacen(
        "mantra.qsp-cohort-ledger/v1alpha1",
        "mantra.qsp-cohort-ledger/v0",
        1,
    );
    let error = read_ledger(renamed.as_bytes(), None)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("ledger schema"), "{error}");
}

#[test]
fn a_constraint_that_is_not_finite_at_the_package_values_is_refused() {
    // KOFF / (KON - KON) is not finite anywhere, the package's values included.
    let mut value = cohort_value();
    value["constraints"][0]["expression"]["denominator"] = json!({"op": "subtract",
        "left": {"op": "fixed", "id": "KON"}, "right": {"op": "fixed", "id": "KON"}});
    let request: CohortRequest = serde_json::from_value(value).unwrap();
    let error = run(&package(), &protocol(), &request, &policy())
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("constraint `affinity` cannot be evaluated from the parameters alone")
            && error.contains("non-finite"),
        "{error}"
    );
}

fn vpop_value() -> Value {
    json!({
        "schema_version": "mantra.qsp-vpop-request/v1alpha1",
        "ledger_sha256": "0",
        "targets": [
            {"id": "mean", "experiment": "baseline", "endpoint": "COMPLEX", "time": 40.0,
             "split": "calibration", "statistic": {"kind": "mean", "value": 1.0,
                                                    "standard_error": 0.1}},
            {"id": "median", "experiment": "baseline", "endpoint": "COMPLEX", "time": 40.0,
             "split": "held_out", "statistic": {"kind": "quantile", "probability": 0.5,
                 "value": 1.0, "probability_standard_error": 0.05}},
            {"id": "high", "experiment": "baseline", "endpoint": "COMPLEX", "time": 40.0,
             "split": "held_out", "statistic": {"kind": "fraction", "lower": 1.5,
                 "value": 0.2, "standard_error": 0.05}}
        ],
        "regularization": 0.1,
        "ess_floor": 1.0
    })
}

#[test]
fn a_vpop_request_not_declared_well_is_refused_by_name() {
    let refused = |edit: &dyn Fn(&mut Value), needle: &str| {
        let mut value = vpop_value();
        edit(&mut value);
        let request: VpopRequest = serde_json::from_value(value).unwrap();
        let error = request.validate().unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    let valid: VpopRequest = serde_json::from_value(vpop_value()).unwrap();
    assert!(valid.validate().is_ok());
    refused(
        &|v| v["schema_version"] = json!("mantra.qsp-vpop-request/v0"),
        "vpop request schema",
    );
    refused(
        &|v| v["targets"][1]["id"] = json!("mean"),
        "target id `mean` is used twice",
    );
    refused(
        &|v| v["targets"][0]["statistic"]["standard_error"] = json!(0.0),
        "target `mean` needs a finite value and a positive standard error",
    );
    refused(
        &|v| v["targets"][1]["statistic"]["probability"] = json!(1.0),
        "target `median`'s quantile probability is in (0, 1)",
    );
    refused(
        &|v| {
            v["targets"][2]["statistic"]
                .as_object_mut()
                .unwrap()
                .remove("lower");
        },
        "target `high`'s fraction declares neither bound",
    );
    refused(
        &|v| v["targets"][2]["statistic"]["value"] = json!(1.5),
        "target `high`'s fraction is in [0, 1]",
    );
}

fn surrogate_value() -> Value {
    json!({
        "schema_version": "mantra.qsp-surrogate-cohort-request/v1alpha1",
        "cohort": cohort_value(),
        "pilot": 6,
        "holdout": 0,
        "surrogate": {"length_scales": [0.1, 0.5], "sweeps": 1, "nugget": 1e-6, "z": 1.0}
    })
}

#[test]
fn a_surrogate_cohort_request_not_declared_well_is_refused_by_name() {
    let protocol = protocol();
    let refused = |edit: &dyn Fn(&mut Value), needle: &str| {
        let mut value = surrogate_value();
        edit(&mut value);
        let request: SurrogateCohortRequest = serde_json::from_value(value).unwrap();
        let error = request.validate(&protocol).unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    let valid: SurrogateCohortRequest = serde_json::from_value(surrogate_value()).unwrap();
    assert!(valid.validate(&protocol).is_ok());
    refused(
        &|v| v["schema_version"] = json!("mantra.qsp-surrogate-cohort-request/v0"),
        "surrogate cohort request schema",
    );
    refused(
        &|v| v["cohort"]["candidates"] = json!(0),
        "at least one candidate",
    );
    refused(&|v| v["cohort"]["rules"] = json!([]), "at least one rule");
    refused(
        &|v| v["pilot"] = json!(5),
        "a pilot of 5 candidates cannot train a surrogate over 2 axes (at least 6)",
    );
    refused(
        &|v| v["holdout"] = json!(1),
        "the pilot and hold-out exceed the candidates",
    );
    refused(
        &|v| v["surrogate"]["length_scales"] = json!([0.1, -0.5]),
        "length scales are positive and finite",
    );
    refused(
        &|v| v["surrogate"]["sweeps"] = json!(0),
        "at least one sweep",
    );
    refused(
        &|v| v["surrogate"]["nugget"] = json!(0.0),
        "nugget is positive and finite",
    );
    // JSON holds no infinity: the screen's `z` is made infinite on the parsed request.
    let mut infinite: SurrogateCohortRequest = serde_json::from_value(surrogate_value()).unwrap();
    infinite.surrogate.z = f64::INFINITY;
    let error = infinite.validate(&protocol).unwrap_err().to_string();
    assert!(error.contains("the screen's `z` is finite"), "{error}");
}

fn abc_value() -> Value {
    json!({
        "schema_version": "mantra.qsp-abc-request/v1alpha1",
        "axes": axes(),
        "distance": {"kind": "scaled_euclidean", "scales": {"COMPLEX": 0.1}},
        "schedule": {"kind": "fixed", "tolerances": [5.0, 1.0]},
        "kernel": {"kind": "gaussian", "covariance_scale": 2.0},
        "particles": 4,
        "max_attempts_per_particle": 10,
        "levels": [0.05, 0.5, 0.95],
        "seed": 3
    })
}

#[test]
fn an_abc_request_not_declared_well_is_refused_by_name() {
    let refused = |edit: &dyn Fn(&mut Value), needle: &str| {
        let mut value = abc_value();
        edit(&mut value);
        let request: AbcRequest = serde_json::from_value(value).unwrap();
        let error = request.validate().unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    };
    let valid: AbcRequest = serde_json::from_value(abc_value()).unwrap();
    assert!(valid.validate().is_ok());
    refused(
        &|v| v["schema_version"] = json!("mantra.qsp-abc-request/v0"),
        "ABC request schema",
    );
    refused(&|v| v["axes"] = json!([]), "at least one axis");
    refused(
        &|v| v["axes"][1]["parameter"] = json!("KON"),
        "axis `KON` is declared twice",
    );
    refused(
        &|v| v["axes"][0]["lower"] = json!(9.0),
        "axis `KON` needs finite bounds",
    );
    refused(&|v| v["particles"] = json!(1), "at least two particles");
    refused(
        &|v| v["max_attempts_per_particle"] = json!(0),
        "`max_attempts_per_particle` must be positive",
    );
    refused(
        &|v| v["levels"] = json!([0.5, 1.5]),
        "every level must lie in [0, 1]",
    );
    refused(
        &|v| v["distance"]["scales"]["COMPLEX"] = json!(0.0),
        "the distance's scale of `COMPLEX` is 0",
    );
    for tolerances in [json!([]), json!([1.0, 5.0]), json!([1.0, -1.0])] {
        refused(
            &|v| v["schedule"]["tolerances"] = tolerances.clone(),
            "positive, finite and strictly decreasing",
        );
    }
    let quantile = |alpha: f64, generations: usize, final_tolerance: Option<f64>| {
        let mut schedule = json!({"kind": "quantile", "alpha": alpha, "generations": generations});
        if let Some(t) = final_tolerance {
            schedule["final_tolerance"] = json!(t);
        }
        schedule
    };
    refused(
        &|v| v["schedule"] = quantile(1.0, 3, None),
        "`alpha` lies in (0, 1)",
    );
    refused(
        &|v| v["schedule"] = quantile(0.5, 1, None),
        "at least two generations",
    );
    refused(
        &|v| v["schedule"] = quantile(0.5, 3, Some(-1.0)),
        "`final_tolerance` must be positive and finite",
    );
    refused(
        &|v| v["kernel"]["covariance_scale"] = json!(0.0),
        "`covariance_scale` must be positive and finite",
    );
}
