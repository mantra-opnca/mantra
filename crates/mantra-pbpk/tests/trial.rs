//! Virtual trials (issue #342): the compiled package against closed forms and metamorphic
//! relations, the exposure metrics by the engine's derived metrics, the DDI, and thread
//! invariance. Debug builds solve small stiff systems; every case is a few seconds.

mod common;

use common::Demo;
use mantra_model::RuntimePolicy;
use mantra_pbpk::trial::{self, TrialReport};
use mantra_pbpk::{compile, PbpkProtocol};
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

fn run(demo: &Demo, protocol: &PbpkProtocol, policy: &RuntimePolicy) -> TrialReport {
    trial::run(&demo.trial_inputs(protocol, policy)).expect("trial")
}

fn sample(report: &TrialReport, arm: &str, observation: &str, time: f64) -> f64 {
    report
        .samples
        .iter()
        .find(|r| r.arm == arm && r.observation == observation && (r.time - time).abs() < 1e-12)
        .unwrap_or_else(|| panic!("sample {arm}/{observation}@{time}"))
        .value
        .expect("a value")
}

fn metric(report: &TrialReport, arm: &str, id: &str) -> f64 {
    let row = report
        .metrics
        .iter()
        .find(|r| r.arm == arm && r.metric == id && r.subject == trial::TYPICAL_SUBJECT)
        .unwrap_or_else(|| panic!("metric {arm}/{id}"));
    assert_eq!(row.status, "ok", "{arm}/{id}: {}", row.status);
    row.value.unwrap()
}

fn ratio(report: &TrialReport, id: &str) -> f64 {
    report
        .ratio_summaries
        .iter()
        .find(|r| r.ratio == id)
        .unwrap()
        .distribution
        .geometric_mean
        .unwrap()
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-12)
}

#[test]
fn a_bolus_starts_at_dose_over_the_venous_volume_and_its_metrics_are_read() {
    let demo = common::demo_iv();
    let protocol = common::protocol("demo_iv.protocol.json");
    let report = run(&demo, &protocol, &tight());
    // Cmax of a venous bolus is the dose in the venous pool at time zero: 100 mg / 3.7 L / BP 1.
    let cmax = metric(&report, "bolus", "cmax");
    assert!(rel(cmax, 100.0 / 3.7) < 1e-6, "{cmax}");
    let tmax = metric(&report, "bolus", "tmax");
    assert!(tmax.abs() < 1e-9, "{tmax}");
    // The infusion's Cmax is at its end and far below the bolus's.
    let infusion_tmax = metric(&report, "infusion", "tmax");
    assert!((infusion_tmax - 1.0).abs() < 2e-2, "{infusion_tmax}");
    assert!(ratio(&report, "cmax_ratio") < 0.1);
    // The same total dose gives the same AUC to within the infusion's tail past 24 h.
    let auc_ratio = ratio(&report, "auc_ratio");
    assert!((auc_ratio - 1.0).abs() < 2e-3, "{auc_ratio}");
    // The urine at 24 h is the filtered amount: below the dose, above zero, and it is the
    // `value_at_end` of the urine state.
    let urine = metric(&report, "bolus", "urine_24");
    assert!(urine > 0.0 && urine < 100.0);
    assert!(rel(urine, sample(&report, "bolus", "urine", 24.0)) < 1e-9);
    // Every requested subject is in the denominators.
    for arm in &report.arms {
        assert_eq!(arm.subjects_requested, 1);
        assert_eq!(arm.subjects_simulated, 1);
        assert!(arm.failures.is_empty());
    }
    assert_eq!(
        report.metric_summaries.len(),
        2 * protocol.exposure_metrics.len()
    );
    assert!(report
        .metric_summaries
        .iter()
        .all(|s| s.requested == 1 && s.evaluated == 1));
}

#[test]
fn a_long_infusion_reaches_the_well_stirred_closed_form() {
    let demo = common::demo_iv();
    let protocol: PbpkProtocol = serde_json::from_value(json!({
        "schema_version": "mantra.pbpk-protocol/v1alpha1",
        "id": "steady_state",
        "context_of_use": {"question": "steady state", "intended_outputs": ["arterial plasma at 400 h"]},
        "arms": [{"id": "ss", "regimens": [{"administration": "iv", "amount": 40000.0, "duration": 400.0, "start": 0.0, "doses": 1}],
                  "sampling": [{"observation": "c_arterial", "times": [400.0]}, {"observation": "cp", "times": [400.0]},
                               {"observation": "c_rest", "times": [400.0]}, {"observation": "c_liver", "times": [400.0]}]}],
        "exposure_metrics": [],
        "exposure_ratios": []
    }))
    .unwrap();
    let report = run(&demo, &protocol, &tight());
    // Each eliminating organ's well-stirred blood clearance; the liver's flow is hepatic artery
    // plus portal (gut); the rate 100 mg/h.
    let fu_b = 0.3 / 1.0;
    let q_h = 30.0 + 60.0;
    let cl_h = q_h * fu_b * 50.0 / (q_h + fu_b * 50.0);
    let gfr = 120.0 * 60.0 / 1000.0;
    let cl_r = 72.0 * fu_b * gfr / (72.0 + fu_b * gfr);
    let c_art = 100.0 / (cl_h + cl_r);
    let arterial = sample(&report, "ss", "c_arterial", 400.0);
    assert!(rel(arterial, c_art) < 1e-6, "{arterial} vs {c_art}");
    // The venous pool equals the arterial at steady state: the organs return CO C_art - R and the
    // infusion adds R back, and the lung eliminates nothing.
    assert!(rel(sample(&report, "ss", "cp", 400.0), arterial) < 1e-6);
    // A non-eliminating tissue sits at Kp times the arterial plasma concentration.
    let rest = sample(&report, "ss", "c_rest", 400.0);
    assert!(rel(rest, 1.0 * c_art) < 1e-6, "{rest}");
    // The liver's tissue concentration is Kp times its outflow plasma concentration, below the
    // arterial by the extraction.
    let liver = sample(&report, "ss", "c_liver", 400.0);
    let liver_out = c_art * q_h / (q_h + fu_b * 50.0);
    assert!(rel(liver, 2.5 * liver_out) < 1e-6, "{liver}");
    // A wrong liver (elimination on the inflow concentration) would give a different steady state.
    let wrong = 100.0 / (fu_b * 50.0 + cl_r);
    assert!(rel(arterial, wrong) > 1e-2);
}

#[test]
fn predictions_are_linear_in_the_dose_and_zero_without_one() {
    let demo = common::demo_iv();
    let protocol = common::protocol("demo_iv.protocol.json");
    let policy = tight();
    let one = run(&demo, &protocol, &policy);
    let tripled = edit(&protocol, |p| {
        for arm in p["arms"].as_array_mut().unwrap() {
            arm["regimens"][0]["amount"] = json!(300.0);
        }
    });
    let three = run(&demo, &tripled, &policy);
    for (a, b) in one.samples.iter().zip(three.samples.iter()) {
        assert!(rel(b.value.unwrap(), 3.0 * a.value.unwrap()) < 1e-8);
    }
    // A zero amount is not a dose: refused by name, as the event layer refuses it.
    let refused: PbpkProtocol = edit(&protocol, |p| {
        p["arms"][0]["regimens"][0]["amount"] = json!(0.0);
    });
    let message = refused.validate().unwrap_err().to_string();
    assert!(
        message.contains("not a positive dose"),
        "a zero dose was not refused by name: {message}"
    );
    let zero = edit(&protocol, |p| {
        for arm in p["arms"].as_array_mut().unwrap() {
            arm["regimens"] = json!([]);
        }
        p["exposure_metrics"] = json!([{"id": "auc_0_24", "observation": "cp", "kind": "auc", "window": {"start": 0.0, "end": 24.0}}]);
        p["exposure_ratios"] = json!([]);
    });
    let none = run(&demo, &zero, &policy);
    assert_eq!(none.samples.len(), one.samples.len());
    assert!(none.samples.iter().all(|r| r.value.unwrap().abs() < 1e-12));
    assert_eq!(none.metrics.len(), 2);
    assert!(none
        .metrics
        .iter()
        .all(|r| r.status == "ok" && r.value.unwrap().abs() < 1e-12));
}

#[test]
fn the_two_space_tissue_tends_to_the_perfusion_limited_organ() {
    let demo = common::demo_iv();
    let protocol = edit(&common::protocol("demo_iv.protocol.json"), |p| {
        p["arms"].as_array_mut().unwrap().truncate(1);
        p["exposure_metrics"] = json!([]);
        p["exposure_ratios"] = json!([]);
    });
    let policy = tight();
    let perm_model = edit(&demo.model, |m| {
        m["tissues"] = json!({"rest": "permeability_limited"})
    });
    let kp = 3.0;
    let f = 0.04;
    let kp_eff = 1.0 * f + kp * (1.0 - f);
    let limit_compound = edit(&demo.compounds[0], |c| {
        c["partition"]["coefficients"]["rest"] = json!(kp_eff)
    });
    let limit = compile(&demo.system, &demo.model, &[limit_compound]).unwrap();
    let limit_demo = Demo {
        system: demo.system.clone(),
        model: demo.model.clone(),
        compounds: vec![],
        compiled: limit,
    };
    let limit_report = run(&limit_demo, &protocol, &policy);
    let at = |ps: f64| {
        let compound = edit(&demo.compounds[0], |c| {
            c["partition"]["coefficients"]["rest"] = json!(kp);
            c["permeability"] = json!({"rest": {"value": ps, "unit": "L/h"}});
        });
        let compiled = compile(&demo.system, &perm_model, &[compound]).unwrap();
        let perm_demo = Demo {
            system: demo.system.clone(),
            model: perm_model.clone(),
            compounds: vec![],
            compiled,
        };
        run(&perm_demo, &protocol, &policy)
    };
    let fast = at(1e7);
    let slow = at(20.0);
    let mut worst_fast = 0.0f64;
    let mut worst_slow = 0.0f64;
    for (l, (a, b)) in limit_report
        .samples
        .iter()
        .zip(fast.samples.iter().zip(slow.samples.iter()))
    {
        if l.observation != "cp" {
            continue;
        }
        worst_fast = worst_fast.max(rel(a.value.unwrap(), l.value.unwrap()));
        worst_slow = worst_slow.max(rel(b.value.unwrap(), l.value.unwrap()));
    }
    assert!(worst_fast < 1e-4, "PS -> infinity: {worst_fast}");
    assert!(
        worst_slow > 1e-2,
        "PS = 20 L/h is a different model: {worst_slow}"
    );
}

#[test]
fn the_transit_model_leaves_its_closed_form_fraction_unabsorbed() {
    let demo = common::demo_oral();
    let protocol = common::protocol("demo_oral.protocol.json");
    let report = run(&demo, &protocol, &tight());
    let unabsorbed = (2.0f64 / (1.5 + 2.0)).powi(7);
    let feces = metric(&report, "oral", "feces_48");
    assert!(
        rel(feces, 50.0 * unabsorbed) < 1e-6,
        "{feces} vs {}",
        50.0 * unabsorbed
    );
    // Oral exposure is below intravenous: first pass through the liver and the unabsorbed part.
    let f = ratio(&report, "bioavailability");
    assert!(f > 0.0 && f < 1.0 - unabsorbed, "{f}");
    // The metabolite is observed and its AUC is positive.
    assert!(metric(&report, "oral", "auc_m1_0_48") > 0.0);
    // The whole-body model at the reference body weight: the BW covariate takes its default.
    assert!(report.samples.iter().all(|r| r.value.is_some()));
}

#[test]
fn allometry_scales_a_heavier_subject() {
    let demo = common::demo_oral();
    let protocol = edit(&common::protocol("demo_oral.protocol.json"), |p| {
        p["arms"].as_array_mut().unwrap().truncate(1);
        p["exposure_metrics"] = json!([{"id": "auc_0_48", "observation": "cp", "kind": "auc", "window": {"start": 0.0, "end": 48.0}}]);
        p["exposure_ratios"] = json!([]);
    });
    let policy = tight();
    let reference = run(&demo, &protocol, &policy);
    let heavy = {
        let point = std::collections::BTreeMap::from([("BW".to_string(), 140.0)]);
        let package = trial::package_at(&demo.compiled.package, &point).unwrap();
        let plan = package.compile().unwrap();
        Demo {
            system: demo.system.clone(),
            model: demo.model.clone(),
            compounds: demo.compounds.clone(),
            compiled: mantra_pbpk::Compiled {
                package,
                plan,
                certificate: demo.compiled.certificate.clone(),
                construct_map: demo.compiled.construct_map.clone(),
            },
        }
    };
    let heavier = run(&heavy, &protocol, &policy);
    // Volumes double, clearance and flows scale by 2^0.75: a lower exposure.
    let a = metric(&reference, "oral", "auc_0_48");
    let b = metric(&heavier, "oral", "auc_0_48");
    assert!(b < a, "{b} < {a}");
    // Not simply halved: the clearance exponent is 0.75, not 1.
    assert!(rel(b, a / 2.0) > 1e-2);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_perpetrator_raises_the_victims_exposure_and_lowers_its_metabolite() {
    let demo = common::demo_ddi();
    let protocol = common::protocol("demo_ddi.protocol.json");
    let report = run(&demo, &protocol, &tight());
    let auc = ratio(&report, "auc_ratio");
    let m1 = ratio(&report, "auc_m1_ratio");
    assert!(auc > 1.5, "{auc}");
    assert!(m1 < 1.0, "{m1}");
    let arm = report
        .arms
        .iter()
        .find(|a| a.id == "with_inhibitor")
        .unwrap();
    let perpetrator = arm.perpetrator.as_ref().unwrap();
    assert_eq!(perpetrator.compound, "demo_inhibitor");
    assert_eq!(perpetrator.series_step, 0.25);
    assert!(perpetrator.typical_series.first().unwrap().0 <= -48.0);
    assert!(perpetrator.typical_series.iter().any(|(_, v)| *v > 0.0));
    assert!(report
        .arms
        .iter()
        .find(|a| a.id == "alone")
        .unwrap()
        .perpetrator
        .is_none());
    // Without any mechanism the perpetrator changes nothing: the ratio is one.
    let inert = edit(&demo.compounds[1], |c| {
        c["perpetrator"] =
            json!({"reversible_inhibition": {"ki": {"value": 1e12, "unit": "mg/L"}}});
    });
    let compiled = compile(
        &demo.system,
        &demo.model,
        &[demo.compounds[0].clone(), inert.clone()],
    )
    .unwrap();
    let inert_demo = Demo {
        system: demo.system.clone(),
        model: demo.model.clone(),
        compounds: vec![demo.compounds[0].clone(), inert],
        compiled,
    };
    let unchanged = run(&inert_demo, &protocol, &tight());
    assert!((ratio(&unchanged, "auc_ratio") - 1.0).abs() < 1e-6);
    assert!((ratio(&unchanged, "auc_m1_ratio") - 1.0).abs() < 1e-6);
}

#[test]
fn the_report_is_the_same_at_any_thread_count() {
    let demo = common::demo_iv();
    let protocol = common::protocol("demo_iv.protocol.json");
    let one = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    let four = RuntimePolicy {
        num_threads: Some(4),
        ..RuntimePolicy::default()
    };
    let a = run(&demo, &protocol, &one);
    let b = run(&demo, &protocol, &four);
    assert_eq!(a.threads, 1);
    assert_eq!(b.threads, 4);
    assert_eq!(
        trial::result_digest(&a).unwrap(),
        trial::result_digest(&b).unwrap()
    );
    assert_ne!(
        trial::report_digest(&a).unwrap(),
        trial::report_digest(&b).unwrap(),
        "the full digest sees the thread count"
    );
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_ddi_report_is_the_same_at_any_thread_count() {
    let demo = common::demo_ddi();
    let protocol = common::protocol("demo_ddi.protocol.json");
    let one = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    let four = RuntimePolicy {
        num_threads: Some(4),
        ..RuntimePolicy::default()
    };
    assert_eq!(
        trial::result_digest(&run(&demo, &protocol, &one)).unwrap(),
        trial::result_digest(&run(&demo, &protocol, &four)).unwrap()
    );
}

#[test]
fn protocol_refusals_are_by_name() {
    let demo = common::demo_iv();
    let protocol = common::protocol("demo_iv.protocol.json");
    let bad = edit(&protocol, |p| {
        p["arms"][0]["sampling"][0]["observation"] = json!("c_brain")
    });
    let error = trial::run(&demo.trial_inputs(&bad, &tight()))
        .unwrap_err()
        .to_string();
    assert!(error.contains("c_brain"), "{error}");
    let bad_ratio = edit(&protocol, |p| {
        p["exposure_ratios"][0]["arm"] = json!("missing")
    });
    let error = trial::run(&demo.trial_inputs(&bad_ratio, &tight()))
        .unwrap_err()
        .to_string();
    assert!(error.contains("missing"), "{error}");
    // An extravascular arm on a model with no extravascular route.
    let oral = edit(&protocol, |p| {
        p["arms"][0]["regimens"][0]["administration"] = json!("extravascular")
    });
    let error = trial::run(&demo.trial_inputs(&oral, &tight()))
        .unwrap_err()
        .to_string();
    assert!(error.contains("extravascular"), "{error}");
}
