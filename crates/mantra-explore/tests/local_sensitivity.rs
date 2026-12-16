//! Local parametric sensitivity (issue #65) on the one-compartment oral fixture, against closed
//! forms written here independently of the engine: the Bateman concentration's elasticities and the
//! AUC / Tmax / Cmax identities. A wrong chart conversion, a missing definition, or a dropped failure
//! each fails one of these.

#![allow(clippy::needless_range_loop, clippy::unnecessary_cast)] // parallel arrays indexed by parameter

use mantra_data::compile_event_document;
use mantra_explore::*;
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_types::math;
use serde_json::json;

const DOSE: f64 = 100.0;
const CL: f64 = 4.2;
const V: f64 = 19.0;
const KA: f64 = 1.1;

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

fn run(request: serde_json::Value) -> Result<SensitivityReport, String> {
    let root = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../validation/explore/fixtures/"
    );
    let package = load_model_package(&std::fs::read(format!("{root}simple.model.json")).unwrap())
        .unwrap()
        .package;
    let plan = package.compile().unwrap();
    let document = mantra_data::load_event_document(
        &std::fs::read(format!("{root}simple.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let population = compile_event_document(&document).unwrap();
    let request: SensitivityRequest = serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_sensitivity(
        &plan,
        &population,
        &request,
        &RuntimePolicy::default(),
        lineage(),
        "model",
    )
}

fn trajectory(times: &[f64], definition: serde_json::Value, chart: &str) -> serde_json::Value {
    json!({
        "schema_version": "mantra.local-sensitivity-request/v1alpha1",
        "anchor": {"kind": "model"},
        "target": {"kind": "trajectory", "trace": {
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": {"kind": "typical_for_subject"},
            "schedule": {"kind": "times", "values": times, "event_side": "after"}}},
        "parameters": ["CL", "V", "Ka"],
        "definition": definition,
        "chart": chart,
    })
}

fn conc(t: f64) -> f64 {
    let k = CL / V;
    DOSE * KA / (V * (KA - k)) * (math::exp(-k * t) - math::exp(-KA * t))
}

/// `d C / d ln theta` for CL, V, Ka from the product rule, no differencing.
fn dlog(t: f64) -> [f64; 3] {
    let k = CL / V;
    let (f, g) = (DOSE * KA / V, 1.0 / (KA - k));
    let h = math::exp(-k * t) - math::exp(-KA * t);
    let c = f * g * h;
    let dk = f * (g * g * h - g * t * math::exp(-k * t));
    let dka = DOSE / V * g * h + f * (-g * g * h + g * t * math::exp(-KA * t));
    [CL * dk / V, -c - k * dk, KA * dka]
}

const TIMES: [f64; 4] = [0.3, 1.7, 6.5, 20.0];

#[test]
fn relative_log_chart_curves_are_elasticities_at_non_event_times() {
    let report = run(trajectory(
        &TIMES,
        json!({"kind": "relative"}),
        "model_chart",
    ))
    .unwrap();
    assert_eq!(report.coordinate_labels, ["log_CL", "log_V", "log_Ka"]);
    assert_eq!(report.denominators.failed, 0);
    assert_eq!(report.denominators.undefined_entries, 0);
    for (i, row) in report.trajectory_rows.iter().enumerate() {
        let t = TIMES[i % TIMES.len()];
        let expected = dlog(t);
        for j in 0..3 {
            let want = expected[j] / conc(t);
            let got = row.sensitivities[j].unwrap();
            assert!(
                (got - want).abs() < 1e-7 * want.abs().max(1.0),
                "t={t} j={j}: {got} vs {want}"
            );
        }
        // Dose-proportional exposure: the elasticities of C(t) to dose-free V and CL are bounded,
        // and the random effects, entering as theta * exp(eta), equal the log-chart entries at eta = 0.
        assert_eq!(row.random_effect_sensitivities.len(), 3);
        for j in 0..3 {
            assert!(
                (row.random_effect_sensitivities[j].unwrap() - row.sensitivities[j].unwrap()).abs()
                    < 1e-9
            );
        }
    }
}

#[test]
fn chart_and_definition_conversions_are_each_pinned() {
    let absolute = run(trajectory(
        &TIMES,
        json!({"kind": "absolute"}),
        "model_chart",
    ))
    .unwrap();
    let natural = run(trajectory(&TIMES, json!({"kind": "absolute"}), "natural")).unwrap();
    let scaled = run(trajectory(
        &TIMES,
        json!({"kind": "scaled", "scales": {"CL": 0.3, "V": 0.2, "Ka": 0.5}}),
        "model_chart",
    ))
    .unwrap();
    assert_eq!(natural.coordinate_labels, ["CL", "V", "Ka"]);
    let natural_values = [CL, V, KA];
    let spreads = [0.3, 0.2, 0.5];
    for (i, row) in absolute.trajectory_rows.iter().enumerate() {
        let t = TIMES[i % TIMES.len()];
        for j in 0..3 {
            let a = row.sensitivities[j].unwrap();
            assert!((a - dlog(t)[j]).abs() < 1e-7 * a.abs().max(1.0));
            // d C / d theta = (d C / d ln theta) / theta
            let n = natural.trajectory_rows[i].sensitivities[j].unwrap();
            assert!(
                (n - a / natural_values[j]).abs() < 1e-9 * n.abs().max(1.0),
                "natural t={t} j={j}"
            );
            let s = scaled.trajectory_rows[i].sensitivities[j].unwrap();
            assert!(
                (s - a * spreads[j]).abs() < 1e-9 * s.abs().max(1.0),
                "scaled t={t} j={j}"
            );
        }
    }
}

#[test]
fn undefined_entries_and_failures_are_typed_and_counted_never_zero() {
    // Immediately after an oral dose the central concentration is exactly zero: a relative
    // sensitivity there is undefined, and the row must say so rather than report 0 or infinity.
    let report = run(trajectory(
        &[0.0],
        json!({"kind": "relative"}),
        "model_chart",
    ))
    .unwrap();
    let first = &report.trajectory_rows[0];
    assert_eq!(first.value, Some(0.0));
    assert!(first.sensitivities.iter().all(Option::is_none));
    assert_eq!(
        report.denominators.undefined_entries,
        report.trajectory_rows.len() * 6
    );
    // A scaled definition without a declared spread for a reported parameter is a request error.
    let error = run(trajectory(
        &TIMES,
        json!({"kind": "scaled", "scales": {"CL": 0.3}}),
        "model_chart",
    ))
    .unwrap_err();
    assert!(error.contains("declared scale"), "{error}");
}

#[test]
fn derived_metric_elasticities_match_closed_forms() {
    let request = |population: serde_json::Value| {
        json!({
            "schema_version": "mantra.local-sensitivity-request/v1alpha1",
            "anchor": {"kind": "model"},
            "target": {"kind": "derived_metrics", "finite_difference_step": 1e-4, "request": {
                "schema_version": "mantra.derived-metric-request/v1alpha1",
                "target": {"endpoint": "DV"},
                "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 200.0}, "event_side": "after"},
                "metrics": [
                    {"id": "auc", "kind": "integral"},
                    {"id": "tmax", "kind": "time_of_maximum", "tie": "first"},
                    {"id": "never", "kind": "first_crossing", "threshold": 1.0e6, "direction": "rising"}],
                "population": population}},
            "parameters": ["CL", "V", "Ka"],
            "definition": {"kind": "relative"},
            "chart": "model_chart",
        })
    };
    let report = run(request(json!({"kind": "typical"}))).unwrap();
    let row = |metric: &str, quantity: &str| {
        report
            .metric_rows
            .iter()
            .find(|r| r.subject == "simple-01" && r.metric == metric && r.quantity == quantity)
            .unwrap_or_else(|| panic!("{metric}/{quantity}"))
    };
    // AUC = D / CL: elasticity -1 to CL, 0 to V and Ka.
    let auc = row("auc", "value");
    assert!((auc.value.unwrap() - DOSE / CL).abs() < 1e-5);
    let expected = [-1.0, 0.0, 0.0];
    for j in 0..3 {
        assert!(
            (auc.sensitivities[j].unwrap() - expected[j]).abs() < 1e-6,
            "auc j={j}"
        );
    }
    // Tmax = ln(Ka / k) / (Ka - k) with k = CL / V. Its log-chart derivative is differenced here on
    // the closed form with a different, tight step (the engine's metric is not involved).
    let tmax_of = |cl: f64, v: f64, ka: f64| {
        let k = cl / v;
        math::ln(ka / k) / (ka - k)
    };
    let h: f64 = 1e-6;
    let fd = [
        (tmax_of(CL * math::exp(h), V, KA) - tmax_of(CL * math::exp(-h), V, KA)) / (2.0 * h),
        (tmax_of(CL, V * math::exp(h), KA) - tmax_of(CL, V * math::exp(-h), KA)) / (2.0 * h),
        (tmax_of(CL, V, KA * math::exp(h)) - tmax_of(CL, V, KA * math::exp(-h))) / (2.0 * h),
    ];
    let tmax = row("tmax", "time");
    let t0 = tmax_of(CL, V, KA);
    assert!(
        (tmax.value.unwrap() - t0).abs() < 1e-3 * t0,
        "tmax {} vs {t0}",
        tmax.value.unwrap()
    );
    for j in 0..3 {
        // relative definition: elasticity = (dTmax / d ln theta) / Tmax
        let want = fd[j] / t0;
        let got = tmax.sensitivities[j].unwrap();
        // The extremum time is located to the metric's own numerical tolerance (the Tmax value above
        // is only good to 1e-3 relative), which dominates the central-difference truncation error;
        // the reported step-doubling estimate must account for the disagreement with the closed
        // form to within a small multiple, and the disagreement stays far below the effect size.
        let estimate = tmax.error_estimate[j].unwrap();
        assert!(
            (got - want).abs() < 5.0 * estimate.max(1e-4),
            "tmax j={j}: {got} vs {want} (estimate {estimate})"
        );
        assert!(
            (got - want).abs() < 0.02 * want.abs().max(0.1),
            "tmax j={j}: {got} vs {want}"
        );
    }
    // A metric that fails (no crossing) is a typed failed row in every denominator, for every subject.
    let never = row("never", "value");
    assert_eq!(never.status, "failed");
    assert!(never.sensitivities.is_empty());
    assert_eq!(
        report.denominators.failed,
        report
            .metric_rows
            .iter()
            .filter(|r| r.metric == "never")
            .count()
    );
    assert!(report.denominators.failed >= 8);
    assert_eq!(
        report.denominators.requested,
        report.denominators.ok + report.denominators.failed
    );
    // Individual realisations are an explicit rejection, not an approximation.
    let error = run(request(
        json!({"kind": "individual", "source": {"kind": "explicit_eta", "values": []}}),
    ))
    .unwrap_err();
    assert!(!error.is_empty());
}

#[test]
fn requests_that_leave_the_definition_open_do_not_parse() {
    let mut request = trajectory(&TIMES, json!({"kind": "absolute"}), "model_chart");
    request.as_object_mut().unwrap().remove("definition");
    assert!(run(request).is_err());
    let mut request = trajectory(&TIMES, json!({"kind": "absolute"}), "model_chart");
    request.as_object_mut().unwrap().remove("chart");
    assert!(run(request).is_err());
    // quantities are never differentiated
    let mut request = trajectory(&TIMES, json!({"kind": "absolute"}), "model_chart");
    request["target"]["trace"]["row_quantities"] =
        json!([{"id": "c", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]);
    assert!(run(request)
        .unwrap_err()
        .contains("quantities are not differentiated"));
}

fn iov_events() -> serde_json::Value {
    let record = |time: f64, row: usize, rest: serde_json::Value| {
        let mut record = json!({"subject": "s", "time": time, "order": 0, "source_row": row});
        for (k, v) in rest.as_object().unwrap() {
            record[k] = v.clone();
        }
        record
    };
    let dose = json!({"kind": "dose", "administration": "iv", "amount": 100.0});
    let observation = json!({"kind": "observation", "value": 1.0});
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [
            record(0.0, 0, dose.clone()), record(6.0, 1, observation.clone()),
            record(12.0, 2, dose.clone()), record(18.0, 3, observation.clone()),
            record(24.0, 4, dose), record(30.0, 5, observation)],
    })
}

/// An occasion model is differentiated at the caller's own latent values: the closed forms below
/// are IV-bolus superpositions written here, and a kappa that belongs to an earlier occasion reaches
/// a later read only through the amount carried across the dose.
#[test]
fn occasion_effects_are_reported_per_coordinate_with_carry_over() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let package = load_model_package(
        &std::fs::read(format!(
            "{root}validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let plan = package.compile().unwrap();
    let document = mantra_data::load_event_document(&serde_json::to_vec(&iov_events()).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let (cl0, v0, eta_v, kappa) = (4.3_f64, 44.0_f64, 0.1_f64, [0.3_f64, -0.2, 0.05]);
    let value = |effect: &str, v: f64, index: Option<usize>| {
        let mut entry = json!({"level": if effect == "ETA_V" {"subject"} else {"occasion"},
                               "effect": effect, "value": v});
        if let Some(i) = index {
            entry["index"] = json!(i);
        }
        entry
    };
    let request: SensitivityRequest = serde_json::from_value(json!({
        "schema_version": "mantra.local-sensitivity-request/v1alpha1",
        "anchor": {"kind": "model"},
        "target": {"kind": "trajectory", "trace": {
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": {"kind": "explicit_latents", "subjects": [{"subject": "s", "values": [
                value("ETA_V", eta_v, None),
                value("KAPPA_CL", kappa[0], Some(0)),
                value("KAPPA_CL", kappa[1], Some(1)),
                value("KAPPA_CL", kappa[2], Some(2))]}]},
            "schedule": {"kind": "times", "values": [3.0, 15.0], "event_side": "after"}}},
        "parameters": ["CL", "V"],
        "definition": {"kind": "absolute"},
        "chart": "model_chart",
    }))
    .unwrap();
    let report = run_sensitivity(
        &plan,
        &population,
        &request,
        &RuntimePolicy::default(),
        lineage(),
        "model",
    )
    .unwrap();
    assert_eq!(report.denominators.failed, 0);
    let v = v0 * math::exp(eta_v);
    let k = |g: usize| cl0 * math::exp(kappa[g]) / v;
    let kappa_at = |row: &TrajectorySensitivityRow, g: usize| {
        row.latent_sensitivities
            .iter()
            .find(|l| l.index == Some(g))
            .unwrap()
            .sensitivity
            .unwrap()
    };
    // t = 3, occasion 0: C = D/V exp(-k0 t).
    let first = &report.trajectory_rows[0];
    let c3 = 100.0 / v * math::exp(-k(0) * 3.0);
    assert_eq!(first.occasion_group, Some(0));
    let want = -k(0) * 3.0 * c3;
    assert!((first.sensitivities[0].unwrap() - want).abs() < 1e-7 * want.abs());
    assert!((kappa_at(first, 0) - want).abs() < 1e-7 * want.abs());
    assert_eq!(kappa_at(first, 1), 0.0);
    // t = 15, occasion 1: the dose at 12 adds to what is left of the first.
    let second = &report.trajectory_rows[1];
    let carried = 100.0 * math::exp(-k(0) * 12.0);
    let decay = math::exp(-k(1) * 3.0);
    let c15 = (carried + 100.0) * decay / v;
    assert!((second.value.unwrap() - c15).abs() < 1e-9);
    let d0 = -100.0 * k(0) * 12.0 * math::exp(-k(0) * 12.0) * decay / v;
    let d1 = -(carried + 100.0) * k(1) * 3.0 * decay / v;
    assert!(
        (kappa_at(second, 0) - d0).abs() < 1e-7 * d0.abs(),
        "carry-over"
    );
    assert!((kappa_at(second, 1) - d1).abs() < 1e-7 * d1.abs());
    // CL scales every occasion's clearance alike, so its log-derivative is the sum of the kappas'.
    let total = d0 + d1;
    assert!((second.sensitivities[0].unwrap() - total).abs() < 1e-7 * total.abs());
}

/// A scaled metric sensitivity is the model-chart derivative times the declared spread, and a
/// metric that exists at the anchor but not at a perturbed parameter is a failed row naming that
/// parameter, never a one-sided difference. The crossing threshold sits just below this subject's
/// Cmax, so raising CL by one step (which lowers Cmax by about 1%) leaves it uncrossed.
#[test]
fn scaled_metric_sensitivities_and_a_failed_perturbation_are_each_pinned() {
    let k = CL / V;
    let tmax = math::ln(KA / k) / (KA - k);
    let cmax = conc(tmax);
    let request = |parameters: serde_json::Value| {
        json!({
            "schema_version": "mantra.local-sensitivity-request/v1alpha1",
            "anchor": {"kind": "model"},
            "target": {"kind": "derived_metrics", "finite_difference_step": 0.05, "request": {
                "schema_version": "mantra.derived-metric-request/v1alpha1",
                "target": {"endpoint": "DV"},
                "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 200.0}, "event_side": "after"},
                "metrics": [
                    {"id": "auc", "kind": "integral"},
                    {"id": "near_peak", "kind": "first_crossing", "threshold": 0.999 * cmax, "direction": "rising"}],
                "population": {"kind": "typical"}}},
            "parameters": parameters,
            "definition": {"kind": "scaled", "scales": {"CL": 0.3, "V": 0.2, "Ka": 0.5}},
            "chart": "model_chart",
        })
    };
    let report = run(request(json!(["CL", "V", "Ka"]))).unwrap();
    let row = |metric: &str, quantity: &str| {
        report
            .metric_rows
            .iter()
            .find(|r| r.subject == "simple-01" && r.metric == metric && r.quantity == quantity)
            .unwrap_or_else(|| panic!("{metric}/{quantity}"))
    };
    // AUC = D / CL = D exp(-c): its central difference in c with step h is exactly
    // -AUC sinh(h) / h, times the declared spread 0.3; V and Ka do not enter. The step-doubling
    // estimate is a third of the gap to the 2h difference.
    let auc = row("auc", "value");
    assert_eq!(auc.status, "ok");
    let central = |h: f64| -DOSE / CL * 0.3 * math::sinh(h) / h;
    let expected = [central(0.05), 0.0, 0.0];
    for j in 0..3 {
        assert!(
            (auc.sensitivities[j].unwrap() - expected[j]).abs() < 1e-5,
            "auc j={j}: {:?}",
            auc.sensitivities
        );
    }
    let estimate = (central(0.05) - central(0.1)).abs() / 3.0;
    assert!(
        (auc.error_estimate[0].unwrap() - estimate).abs() < 1e-6,
        "{:?} vs {estimate}",
        auc.error_estimate
    );
    let crossing = row("near_peak", "time");
    assert_eq!(crossing.status, "failed");
    assert!(crossing.value.unwrap() < tmax);
    assert!(crossing.sensitivities.is_empty() && crossing.error_estimate.is_empty());
    let reason = crossing.reason.as_deref().unwrap();
    assert!(
        reason.starts_with("a perturbed evaluation of `CL` failed: "),
        "{reason}"
    );
    assert_eq!(
        report.denominators.requested,
        report.denominators.ok + report.denominators.failed
    );
    // `parameters`, when present, must name one.
    assert_eq!(
        run(request(json!([]))).unwrap_err(),
        "`parameters`, when given, must name at least one parameter"
    );
}
