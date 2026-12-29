//! The trial paths the demonstrators' own tests leave out (issue #342): every observation matrix,
//! a population ledger's candidates as the trial's subjects, a short perpetrator arm, the typical
//! subject's predictions, and the audit report. Each is a short solve in a debug build.

mod common;

use common::Demo;
use mantra_model::RuntimePolicy;
use mantra_pbpk::population::{self, PbpkPopulation};
use mantra_pbpk::trial::{self, TrialInputs, TrialReport};
use mantra_pbpk::{audit, compile, PbpkProtocol};
use serde_json::{json, Value};

fn tight() -> RuntimePolicy {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.tolerances.rtol = 1e-9;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

fn edit<T: serde::Serialize + serde::de::DeserializeOwned>(
    value: &T,
    f: impl FnOnce(&mut Value),
) -> T {
    let mut v = serde_json::to_value(value).unwrap();
    f(&mut v);
    serde_json::from_value(v).unwrap()
}

fn sample(report: &TrialReport, arm: &str, subject: &str, observation: &str, time: f64) -> f64 {
    report
        .samples
        .iter()
        .find(|r| {
            r.arm == arm
                && r.subject == subject
                && r.observation == observation
                && (r.time - time).abs() < 1e-12
        })
        .unwrap_or_else(|| panic!("sample {arm}/{subject}/{observation}@{time}"))
        .value
        .expect("a value")
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-12)
}

fn observation(id: &str, matrix: Value, error: Value) -> Value {
    json!({"id": id, "analyte": {"kind": "parent"}, "matrix": matrix, "error": error})
}

/// Blood is plasma times the blood-to-plasma ratio and the unbound plasma its unbound fraction,
/// at every time: a matrix read from the wrong pool or scaled the other way fails here.
#[test]
fn every_matrix_is_the_same_pool_on_its_own_basis() {
    let base = common::demo_iv();
    let compound = edit(&base.compounds[0], |c| {
        c["blood_to_plasma_ratio"] = json!(2.0)
    });
    let proportional = json!({"kind": "proportional", "sigma_prop": 0.1});
    let model = edit(&base.model, |m| {
        let observations = m["observations"].as_array_mut().unwrap();
        observations.push(observation(
            "c_blood",
            json!({"kind": "venous_blood"}),
            json!({"kind": "combined", "sigma_add": 0.02, "sigma_prop": 0.1}),
        ));
        observations.push(observation(
            "c_unbound",
            json!({"kind": "venous_plasma_unbound"}),
            proportional.clone(),
        ));
        observations.push(observation(
            "c_arterial_blood",
            json!({"kind": "arterial_blood"}),
            proportional.clone(),
        ));
        observations.push(observation(
            "c_liver_unbound",
            json!({"kind": "tissue_unbound", "organ": "liver"}),
            proportional.clone(),
        ));
    });
    let compiled = compile(&base.system, &model, std::slice::from_ref(&compound)).unwrap();
    // A combined error is two residual parameters named by the observation.
    let value = |id: &str| {
        compiled
            .package
            .scientific_model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap_or_else(|| panic!("parameter {id}"))
            .value
    };
    assert_eq!(value("SIGMA_ADD_c_blood"), 0.02);
    assert_eq!(value("SIGMA_PROP_c_blood"), 0.1);
    let demo = Demo {
        system: base.system.clone(),
        model,
        compounds: vec![compound],
        compiled,
    };
    let sampling: Vec<Value> = [
        "cp",
        "c_blood",
        "c_unbound",
        "c_arterial",
        "c_arterial_blood",
        "c_liver",
        "c_liver_unbound",
    ]
    .iter()
    .map(|o| json!({"observation": o, "times": [0.5, 2.0, 8.0]}))
    .collect();
    let protocol: PbpkProtocol = serde_json::from_value(json!({
        "schema_version": "mantra.pbpk-protocol/v1alpha1",
        "id": "matrices",
        "context_of_use": {"question": "matrices", "intended_outputs": ["each matrix"]},
        "arms": [{"id": "bolus",
            "regimens": [{"administration": "iv", "amount": 100.0, "start": 0.0, "doses": 1}],
            "sampling": sampling}],
        "exposure_metrics": [],
        "exposure_ratios": []
    }))
    .unwrap();
    let policy = tight();
    let report = trial::run(&demo.trial_inputs(&protocol, &policy)).unwrap();
    for time in [0.5, 2.0, 8.0] {
        let read = |o: &str| sample(&report, "bolus", trial::TYPICAL_SUBJECT, o, time);
        let plasma = read("cp");
        assert!(plasma > 0.0);
        assert!(
            rel(read("c_blood"), 2.0 * plasma) < 1e-12,
            "blood at {time}"
        );
        assert!(
            rel(read("c_unbound"), 0.3 * plasma) < 1e-12,
            "unbound at {time}"
        );
        assert!(
            rel(read("c_arterial_blood"), 2.0 * read("c_arterial")) < 1e-12,
            "arterial blood at {time}"
        );
        // The tissue's unbound concentration is its total over Kp, unbound as in plasma.
        assert!(
            rel(read("c_liver_unbound"), read("c_liver") * 0.3 / 2.5) < 1e-12,
            "liver unbound at {time}: {} of {}",
            read("c_liver_unbound"),
            read("c_liver")
        );
    }
}

fn small_population(f: impl FnOnce(&mut Value)) -> PbpkPopulation {
    edit(
        &common::read::<PbpkPopulation>("demo.population.json"),
        |p| {
            p["size"] = json!(4);
            f(p)
        },
    )
}

/// One arm of the oral protocol, sampled to 8 h.
fn short_oral_protocol() -> PbpkProtocol {
    edit(&common::protocol("demo_oral.protocol.json"), |p| {
        p["arms"].as_array_mut().unwrap().truncate(1);
        p["arms"][0]["sampling"] = json!([{"observation": "cp", "times": [1.0, 4.0, 8.0]}]);
        p["exposure_metrics"] = json!([{"id": "auc_0_8", "observation": "cp", "kind": "auc",
            "window": {"start": 0.0, "end": 8.0}}]);
        p["exposure_ratios"] = json!([]);
    })
}

#[test]
fn a_ledgers_accepted_candidates_are_the_trials_subjects() {
    let demo = common::demo_oral();
    let protocol = short_oral_protocol();
    let policy = RuntimePolicy::default();
    let pop = small_population(|p| {
        p["plausibility"][0]["read"] = json!({"kind": "at", "time": 8.0});
        p["plausibility"][0]["lower"] = json!(1e-9);
        p["plausibility"][0]["upper"] = json!(1e3);
    });
    let (summary, bytes) =
        population::run(&pop, &demo.compiled, &protocol, &demo.model, &policy).unwrap();
    let ledger = population::read_ledger(&bytes).unwrap();
    let accepted = population::accepted_points(&ledger);
    assert!(summary.accepted > 0);
    assert_eq!(accepted.len(), summary.accepted);
    let typical = trial::run(&demo.trial_inputs(&protocol, &policy)).unwrap();
    let inputs = TrialInputs {
        ledger: Some(&ledger),
        ..demo.trial_inputs(&protocol, &policy)
    };
    let report = trial::run(&inputs).unwrap();
    let source = report.population.as_ref().expect("the ledger is named");
    assert_eq!(source.ledger_sha256, summary.ledger_sha256);
    assert_eq!(source.accepted, accepted.len());
    assert_eq!(report.subjects.len(), accepted.len());
    for (subject, (candidate, point)) in report.subjects.iter().zip(&accepted) {
        assert_eq!(subject.id, format!("vp_{candidate}"));
        assert_eq!(subject.candidate, Some(*candidate));
        assert_eq!(&subject.parameters, point);
    }
    assert_eq!(report.arms[0].subjects_requested, accepted.len());
    assert_eq!(report.arms[0].subjects_simulated, accepted.len());
    // A candidate is simulated at its own point: its exposure is not the typical subject's.
    let auc = |report: &TrialReport, subject: &str| {
        report
            .metrics
            .iter()
            .find(|m| m.subject == subject && m.metric == "auc_0_8")
            .unwrap()
            .value
            .unwrap()
    };
    let reference = auc(&typical, trial::TYPICAL_SUBJECT);
    for subject in &report.subjects {
        assert!(rel(auc(&report, &subject.id), reference) > 1e-6);
    }
    // A ledger drawn for another model is refused.
    let other = common::demo_iv();
    let iv_protocol = common::protocol("demo_iv.protocol.json");
    let error = trial::run(&TrialInputs {
        ledger: Some(&ledger),
        ..other.trial_inputs(&iv_protocol, &policy)
    })
    .unwrap_err()
    .to_string();
    assert!(error.contains("ledger"), "{error}");
}

#[test]
fn a_population_draws_each_declared_measure_inside_its_bounds() {
    let demo = common::demo_oral();
    let protocol = short_oral_protocol();
    let policy = RuntimePolicy::default();
    let pop = small_population(|p| {
        p["variation"] = json!([
            {"parameter": "BW", "measure": {"kind": "log_normal", "median": 80.0, "sd_log": 0.01},
                "lower": 75.0, "upper": 85.0},
            {"parameter": "demo_oral_FU", "measure": {"kind": "uniform", "chart": "natural"},
                "lower": 0.19, "upper": 0.21},
            {"parameter": "demo_oral_CLINT_REF", "measure": {"kind": "uniform", "chart": "log"},
                "lower": 100.0, "upper": 110.0}]);
        p["constraints"] = json!([]);
        p["plausibility"] = json!([]);
    });
    let (summary, bytes) =
        population::run(&pop, &demo.compiled, &protocol, &demo.model, &policy).unwrap();
    assert_eq!(summary.requested, 4);
    let ledger = population::read_ledger(&bytes).unwrap();
    let points = population::accepted_points(&ledger);
    assert_eq!(points.len(), summary.accepted);
    assert!(!points.is_empty());
    for (_, point) in &points {
        assert!((75.0..=85.0).contains(&point["BW"]), "{point:?}");
        assert!((0.19..=0.21).contains(&point["demo_oral_FU"]), "{point:?}");
        assert!(
            (100.0..=110.0).contains(&point["demo_oral_CLINT_REF"]),
            "{point:?}"
        );
    }
    // A log-uniform measure has no value at a bound of zero, and a rule reads only what its arm
    // samples.
    let zero = edit(&pop, |p| p["variation"][2]["lower"] = json!(0.0));
    let error = zero.validate().unwrap_err().to_string();
    assert!(error.contains("needs positive bounds"), "{error}");
    let unsampled = small_population(|p| p["plausibility"][0]["observation"] = json!("cp_m1"));
    let error = population::run(&unsampled, &demo.compiled, &protocol, &demo.model, &policy)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("reads observation `cp_m1`, which arm `oral` does not"),
        "{error}"
    );
}

/// The victim alone and with one perpetrator dose four hours before, read over four hours.
fn short_ddi_protocol() -> PbpkProtocol {
    edit(&common::protocol("demo_ddi.protocol.json"), |p| {
        for arm in p["arms"].as_array_mut().unwrap() {
            arm["sampling"] = json!([{"observation": "cp", "times": [1.0, 2.0, 4.0]}]);
        }
        p["arms"][1]["perpetrator"] = json!({"compound": "demo_inhibitor",
            "regimens": [{"administration": "extravascular", "amount": 200.0, "start": -4.0,
                "doses": 1}],
            "series_step": 1.0});
        p["exposure_metrics"] = json!([{"id": "auc_0_4", "observation": "cp", "kind": "auc",
            "window": {"start": 0.0, "end": 4.0}}]);
        p["exposure_ratios"] = json!([{"id": "auc_ratio", "metric": "auc_0_4",
            "arm": "with_inhibitor", "reference": "alone"}]);
    })
}

#[test]
fn a_perpetrator_dosed_before_the_victim_raises_its_early_exposure() {
    let demo = common::demo_ddi();
    let protocol = short_ddi_protocol();
    let policy = RuntimePolicy::default();
    let inputs = demo.trial_inputs(&protocol, &policy);
    let report = trial::run(&inputs).unwrap();
    let ratio = report
        .ratio_summaries
        .iter()
        .find(|r| r.ratio == "auc_ratio")
        .unwrap()
        .distribution
        .geometric_mean
        .unwrap();
    assert!(ratio > 1.05, "{ratio}");
    let arm = &report.arms[1];
    assert!(arm.failures.is_empty(), "{:?}", arm.failures);
    let perpetrator = arm.perpetrator.as_ref().expect("the perpetrator's series");
    assert_eq!(perpetrator.compound, "demo_inhibitor");
    // The grid runs from the perpetrator's first dose to the arm's horizon by the declared step.
    assert_eq!(perpetrator.series_points, 9);
    assert_eq!(perpetrator.typical_series.first().unwrap().0, -4.0);
    assert_eq!(perpetrator.typical_series.last().unwrap().0, 4.0);
    assert_eq!(
        perpetrator.typical_series[0].1, 0.0,
        "nothing before the dose"
    );
    assert!(perpetrator.typical_series[4].1 > 0.0);
    assert!(report.arms[0].perpetrator.is_none());
    // The typical subject's predictions are the trial's own samples, the series included.
    let with = &protocol.arms[1];
    let predicted = trial::typical_predictions(&inputs, with, "cp", &[1.0, 4.0]).unwrap();
    for (time, value) in [1.0, 4.0].into_iter().zip(predicted) {
        let sampled = sample(
            &report,
            "with_inhibitor",
            trial::TYPICAL_SUBJECT,
            "cp",
            time,
        );
        assert!(
            rel(value.unwrap(), sampled) < 1e-9,
            "{value:?} vs {sampled}"
        );
    }
    let error = trial::typical_predictions(&inputs, with, "cp", &[1.0, 1.0])
        .unwrap_err()
        .to_string();
    assert!(error.contains("the times are not distinct"), "{error}");
    // A compound list without the perpetrator cannot give its series.
    let alone = Demo {
        system: demo.system.clone(),
        model: demo.model.clone(),
        compounds: demo.compounds[..1].to_vec(),
        compiled: demo.compiled.clone(),
    };
    let error = trial::run(&alone.trial_inputs(&protocol, &policy))
        .unwrap_err()
        .to_string();
    assert!(error.contains("demo_inhibitor"), "{error}");
}

#[test]
fn the_audit_closes_flows_volumes_and_mass_along_an_arm() {
    let demo = common::demo_iv();
    let protocol = common::protocol("demo_iv.protocol.json");
    let policy = tight();
    let inputs = demo.trial_inputs(&protocol, &policy);
    let infusion = &protocol.arms[1];
    let population = trial::typical_population(&inputs, infusion, None).unwrap();
    let report = audit::audit(
        &demo.system,
        &demo.compiled,
        Some((&population, 0.0, 24.0, 0.5)),
        &policy,
    )
    .unwrap();
    assert_eq!(report.system, "adult_reduced");
    assert!(report.flows.balanced);
    assert!(report.flows.relative_imbalance.abs() < 1e-12);
    assert_eq!(report.flows.cardiac_output, 390.0);
    // The fixture's organ volumes by hand, and its 70 kg.
    let litres = 1.7 + 3.7 + 0.5 + 1.8 + 1.2 + 0.31 + 60.0;
    assert!(rel(report.volumes.total_volume_l, litres) < 1e-12);
    assert_eq!(report.volumes.body_weight_kg, 70.0);
    assert!(rel(report.volumes.litres_per_kilogram, litres / 70.0) < 1e-12);
    assert_eq!(report.volumes.organ_volumes_l.len(), 7);
    assert!(report.reactions.proved);
    assert_eq!(report.mass_ledgers.len(), 1);
    let ledger = &report.mass_ledgers[0];
    assert_eq!(ledger.compound, "demo_iv");
    assert_eq!(ledger.failed_rows, 0);
    assert!(ledger.max_relative_residual < 1e-6, "{ledger:?}");
    // Half of a one-hour infusion of 100 mg is in by half an hour, all of it from one hour on.
    let row = |time: f64| ledger.rows.iter().find(|r| r.time == time).unwrap();
    assert!(rel(row(0.5).dosed, 50.0) < 1e-12);
    assert_eq!(row(1.0).dosed, 100.0);
    assert_eq!(row(24.0).dosed, 100.0);
    assert!(
        row(24.0).sinks > 50.0,
        "most of the dose is eliminated by 24 h"
    );
    // With no population the report holds the structural audits alone.
    let structural = audit::audit(&demo.system, &demo.compiled, None, &policy).unwrap();
    assert!(structural.mass_ledgers.is_empty());
    assert_eq!(structural.flows, report.flows);
    let error = audit::mass_ledgers(&demo.compiled, &population, 24.0, 0.0, 0.5, &policy)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("is not an increasing finite grid"),
        "{error}"
    );
}
