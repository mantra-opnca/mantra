//! Populations, calibration requests and credibility plans (issue #342, slice 2).

mod common;

use mantra_model::RuntimePolicy;
use mantra_pbpk::credibility::{self, Category, CredibilityInputs, Status};
use mantra_pbpk::population::{self, PbpkPopulation};
use mantra_pbpk::request::PbpkAnalysisRequest;
use mantra_pbpk::{CredibilityPlan, NOT_AN_ENDORSEMENT};
use serde_json::{json, Value};

fn edit<T: serde::Serialize + serde::de::DeserializeOwned>(
    value: &T,
    f: impl FnOnce(&mut Value),
) -> T {
    let mut v = serde_json::to_value(value).unwrap();
    f(&mut v);
    serde_json::from_value(v).unwrap()
}

fn small_population() -> PbpkPopulation {
    edit(
        &common::read::<PbpkPopulation>("demo.population.json"),
        |p| p["size"] = json!(8),
    )
}

#[test]
fn a_population_counts_every_candidate_and_is_reproducible() {
    let demo = common::demo_oral();
    let protocol = common::protocol("demo_oral.protocol.json");
    let pop = small_population();
    let one = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    let three = RuntimePolicy {
        num_threads: Some(3),
        ..RuntimePolicy::default()
    };
    let (report, ledger) =
        population::run(&pop, &demo.compiled, &protocol, &demo.model, &one).unwrap();
    let (again, ledger_again) =
        population::run(&pop, &demo.compiled, &protocol, &demo.model, &three).unwrap();
    assert_eq!(
        ledger, ledger_again,
        "the ledger does not depend on the threads"
    );
    assert_eq!(report.ledger_sha256, again.ledger_sha256);
    assert_eq!(report.requested, 8);
    let rejected: usize = report.rejected.values().sum();
    let failed: usize = report.failed.values().sum();
    assert_eq!(report.accepted + rejected + failed, 8, "{report:?}");
    assert_eq!(
        report.axes,
        vec!["BW", "demo_oral_FU", "demo_oral_CLINT_REF"]
    );
    let parsed = population::read_ledger(&ledger).unwrap();
    assert_eq!(parsed.rows.len(), 8);
    assert_eq!(population::accepted_points(&parsed).len(), report.accepted);
    assert!(report.accepted > 0);
    // A different seed draws different points.
    let other = edit(&pop, |p| p["seed"] = json!(7));
    let (_, other_ledger) =
        population::run(&other, &demo.compiled, &protocol, &demo.model, &one).unwrap();
    assert_ne!(ledger, other_ledger);
}

#[test]
fn implausible_and_out_of_bounds_candidates_are_rejected_by_rule() {
    let demo = common::demo_oral();
    let protocol = common::protocol("demo_oral.protocol.json");
    // A plausibility window nothing satisfies: every simulated candidate is implausible.
    let strict = edit(&small_population(), |p| {
        p["plausibility"][0]["lower"] = json!(1e6);
        p["plausibility"][0]["upper"] = json!(1e7);
    });
    let (report, _) = population::run(
        &strict,
        &demo.compiled,
        &protocol,
        &demo.model,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(report.accepted, 0);
    assert_eq!(
        report.rejected.get("implausible").copied().unwrap_or(0)
            + report
                .rejected
                .get("impossible_bounds")
                .copied()
                .unwrap_or(0),
        8
    );
    // Bounds nothing fits: every draw is impossible before any simulation.
    let narrow = edit(&small_population(), |p| {
        p["variation"][0]["lower"] = json!(69.999);
        p["variation"][0]["upper"] = json!(70.001);
    });
    let (report, _) = population::run(
        &narrow,
        &demo.compiled,
        &protocol,
        &demo.model,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(
        report
            .rejected
            .get("impossible_bounds")
            .copied()
            .unwrap_or(0),
        8
    );
}

#[test]
fn population_refusals_are_by_name() {
    let demo = common::demo_oral();
    let protocol = common::protocol("demo_oral.protocol.json");
    let unknown = edit(&small_population(), |p| {
        p["variation"][0]["parameter"] = json!("HEIGHT")
    });
    let error = population::run(
        &unknown,
        &demo.compiled,
        &protocol,
        &demo.model,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("HEIGHT"), "{error}");
    // A protocol with a perpetrator arm is refused for a population.
    let ddi = common::demo_ddi();
    let ddi_protocol = common::protocol("demo_ddi.protocol.json");
    let pop = edit(&small_population(), |p| {
        p["variation"] = json!([{"parameter": "demo_oral_FU", "measure": {"kind": "log_normal_cv", "cv": 0.3}, "lower": 0.05, "upper": 0.6}]);
        p["constraints"] = json!([]);
        p["plausibility"] = json!([]);
    });
    let error = population::run(
        &pop,
        &ddi.compiled,
        &ddi_protocol,
        &ddi.model,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("perpetrator"), "{error}");
}

#[test]
fn a_calibration_request_holds_every_other_parameter() {
    let demo = common::demo_iv();
    let request: PbpkAnalysisRequest = common::read("demo.analysis-request.json");
    let calibration = request.to_calibration_request(&demo.compiled).unwrap();
    assert_eq!(calibration.objective, request.objective);
    let held = calibration.held.as_ref().unwrap();
    let total = demo.compiled.package.scientific_model.parameters.len();
    assert_eq!(held.held.len(), total - 2);
    assert!(!held.held.iter().any(
        |t| matches!(t, mantra_model::held::HeldTarget::Parameter { id } if id.0 == "demo_iv_CLINT")
    ));
    let unknown = edit(&request, |r| {
        r["estimated"] = json!(["demo_iv_CLINT", "NOT_A_PARAMETER"])
    });
    let error = unknown
        .to_calibration_request(&demo.compiled)
        .unwrap_err()
        .to_string();
    assert!(error.contains("NOT_A_PARAMETER"), "{error}");
    // The protocol becomes a QSP protocol: one experiment per arm, one baseline condition.
    let protocol = common::protocol("demo_iv.protocol.json");
    let qsp = protocol.to_qsp_protocol(&demo.model).unwrap();
    assert_eq!(qsp.experiments.len(), 2);
    assert_eq!(qsp.conditions.len(), 1);
    assert_eq!(qsp.experiments[0].outputs[0].endpoint, "cp");
}

#[test]
fn calibration_recovers_the_clearance_the_measurements_were_simulated_from() {
    let demo = common::demo_iv();
    let protocol = common::protocol("demo_iv.protocol.json");
    let request: PbpkAnalysisRequest = common::read("demo.analysis-request.json");
    let measurements: mantra_qsp::QspMeasurements = common::read("demo_iv.measurements.json");
    let qsp = protocol.to_qsp_protocol(&demo.model).unwrap();
    let calibration = request.to_calibration_request(&demo.compiled).unwrap();
    let result = mantra_qsp::fit::fit(
        &demo.compiled.package,
        &qsp,
        &measurements,
        &calibration,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert!(result.failures.is_empty());
    assert!(result.fit.is_some(), "a likelihood fit");
    let estimate = |id: &str| {
        result
            .estimates
            .iter()
            .find(|p| p.parameter == id)
            .unwrap_or_else(|| panic!("{id}"))
            .value
    };
    // The fixture was simulated at CLINT 65 L/h and KP_rest 1.3 with 5% proportional noise.
    let clint = estimate("demo_iv_CLINT");
    let kp = estimate("demo_iv_KP_rest");
    assert!((clint - 65.0).abs() / 65.0 < 0.1, "{clint}");
    assert!((kp - 1.3).abs() / 1.3 < 0.1, "{kp}");
}

#[test]
fn a_credibility_report_keeps_its_categories_apart_and_is_not_an_endorsement() {
    let demo = common::demo_iv();
    let protocol = common::protocol("demo_iv.protocol.json");
    let plan: CredibilityPlan = common::read("demo.credibility-plan.json");
    let policy = RuntimePolicy::default();
    let inputs = CredibilityInputs {
        system: &demo.system,
        model: &demo.model,
        compounds: &demo.compounds,
        compiled: &demo.compiled,
        protocol: &protocol,
        policy: &policy,
    };
    let report = credibility::evaluate(&plan, &inputs).unwrap();
    assert_eq!(report.statement, NOT_AN_ENDORSEMENT);
    for word in ["validated", "qualified"] {
        assert!(
            !serde_json::to_string(&report)
                .unwrap()
                .to_lowercase()
                .contains(&format!("is {word}")),
            "{word}"
        );
    }
    assert_eq!(
        report.results.len(),
        plan.verification.len() + plan.validation.len()
    );
    let verification: Vec<_> = report
        .results
        .iter()
        .filter(|r| r.category == Category::Verification)
        .collect();
    assert_eq!(verification.len(), plan.verification.len());
    assert!(
        verification.iter().all(|r| r.status == Status::Held),
        "{verification:?}"
    );
    assert_eq!(report.summary.verification_held, plan.verification.len());
    assert_eq!(report.summary.verification_failed, 0);
    assert_eq!(
        report.summary.validation_held + report.summary.validation_failed,
        plan.validation.len()
    );
    // The plan's observed AUC is made up: whether it holds is its own criterion, reported with
    // the prediction as evidence.
    let auc = report
        .results
        .iter()
        .find(|r| r.id == "auc_within_twofold")
        .unwrap();
    assert_eq!(auc.category, Category::Validation);
    assert!(auc.evidence.as_ref().unwrap()["predicted"]
        .as_f64()
        .is_some());
    // An observation far from the prediction fails by its criterion.
    let failing = edit(&plan, |p| p["validation"][0]["observed"] = json!(1e6));
    let failed = credibility::evaluate(&failing, &inputs).unwrap();
    assert_eq!(
        failed
            .results
            .iter()
            .find(|r| r.id == "auc_within_twofold")
            .unwrap()
            .status,
        Status::Failed
    );
    assert_eq!(
        failed.summary.validation_failed,
        report.summary.validation_failed + 1
    );
    // A plan with no validation activity says so: the summary holds only verification.
    let verification_only = edit(&plan, |p| p["validation"] = json!([]));
    let report = credibility::evaluate(&verification_only, &inputs).unwrap();
    assert_eq!(
        report.summary.validation_held + report.summary.validation_failed,
        0
    );
    assert_eq!(report.statement, NOT_AN_ENDORSEMENT);
}

#[test]
fn credibility_refusals_are_by_name() {
    let demo = common::demo_iv();
    let protocol = common::protocol("demo_iv.protocol.json");
    let plan: CredibilityPlan = common::read("demo.credibility-plan.json");
    let policy = RuntimePolicy::default();
    let inputs = CredibilityInputs {
        system: &demo.system,
        model: &demo.model,
        compounds: &demo.compounds,
        compiled: &demo.compiled,
        protocol: &protocol,
        policy: &policy,
    };
    let bad_arm = edit(&plan, |p| p["validation"][0]["arm"] = json!("nowhere"));
    let error = credibility::evaluate(&bad_arm, &inputs)
        .unwrap_err()
        .to_string();
    assert!(error.contains("nowhere"), "{error}");
    let bad_metric = edit(&plan, |p| {
        p["validation"][0]["metric"] = json!("auc_0_1000")
    });
    let error = credibility::evaluate(&bad_metric, &inputs)
        .unwrap_err()
        .to_string();
    assert!(error.contains("auc_0_1000"), "{error}");
    let bad_fold = edit(&plan, |p| p["validation"][0]["fold"] = json!(0.5));
    let error = credibility::evaluate(&bad_fold, &inputs)
        .unwrap_err()
        .to_string();
    assert!(error.contains("fold"), "{error}");
}
