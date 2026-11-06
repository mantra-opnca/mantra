//! The request document (issue #86): what validates, the documented defaults, and the digest.

use mantra_benchmark::*;
use serde_json::json;

fn parse(extra: serde_json::Value) -> serde_json::Result<FitBenchmarkRequest> {
    let mut document = json!({
        "schema_version": FIT_BENCHMARK_REQUEST_SCHEMA,
        "fit": {"schema_version": "mantra.fit-stage-request/v1alpha1", "stage_id": "b", "optimizer": "rtr"},
        "seed": 1,
        "data": {"mode": "actual"}
    });
    for (key, value) in extra.as_object().unwrap() {
        document[key] = value.clone();
    }
    serde_json::from_value(document)
}

fn refused(extra: serde_json::Value) -> String {
    parse(extra).unwrap().validate().unwrap_err()
}

#[test]
fn the_defaults_are_three_attempts_one_repeat_every_thread_and_a_prewarmed_pool() {
    let request = parse(json!({})).unwrap();
    request.validate().unwrap();
    assert_eq!(request.budget.attempted_iterations, 3);
    assert_eq!(request.repeats, 1);
    assert_eq!(request.arm_order, ArmOrder::AsListed);
    assert_eq!(request.warmup, Warmup::PrewarmPool);
    assert_eq!(request.thread_counts(4), vec![1, 2, 3, 4]);
    // An explicit list is kept in its own order.
    let listed = parse(json!({"threads": [4, 1, 2]})).unwrap();
    assert_eq!(listed.thread_counts(8), vec![4, 1, 2]);
    assert_eq!(request.digest().unwrap(), request.digest().unwrap());
    assert_ne!(request.digest().unwrap(), listed.digest().unwrap());
}

#[test]
fn a_malformed_request_is_refused_by_name() {
    assert!(refused(json!({"schema_version": "mantra.fit-benchmark-request/v0"})).contains("not"));
    assert!(
        refused(json!({"budget": {"attempted_iterations": 0}})).contains("attempted_iterations")
    );
    assert!(refused(json!({"repeats": 0})).contains("repeats"));
    assert!(refused(json!({"threads": []})).contains("at least one"));
    assert!(refused(json!({"threads": [1, 0]})).contains("positive"));
    assert!(refused(json!({"threads": [2, 1, 2]})).contains("listed twice"));
    let synthetic = |extra: serde_json::Value| {
        let mut data = json!({"mode": "synthetic", "subjects": 5, "random_effects": true,
                              "residual_noise": true});
        for (key, value) in extra.as_object().unwrap() {
            data[key] = value.clone();
        }
        json!({ "data": data })
    };
    assert!(refused(synthetic(json!({"subjects": 0}))).contains("subjects"));
    assert!(refused(synthetic(json!({"residual_noise_multiplier": -1.0}))).contains("multiplier"));
    assert!(refused(synthetic(
        json!({"identifiability": {"virtual_subjects": 1}})
    ))
    .contains("virtual_subjects"));
    assert!(refused(synthetic(
        json!({"start": {"source": "perturbation", "seed": 1, "magnitudes": {}}})
    ))
    .contains("magnitude"));
    assert!(refused(synthetic(
        json!({"start": {"source": "perturbation", "seed": 1, "magnitudes": {"fixed": -0.1}}})
    ))
    .contains("fixed"));
    // An unknown field is an error, not a silently ignored setting.
    assert!(parse(json!({"unexpected": true})).is_err());
}
