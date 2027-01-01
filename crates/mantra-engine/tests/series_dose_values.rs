//! Issue #237: a `dose_values` source may read a series-backed (per-period) covariate, resolved at
//! the dose's time.
//!
//! A two-period crossover gives each dose its own formulation through a numeric series `TRT`
//! (0 = reference, 1 = test), read by the dose's bioavailability `F_i = exp(LF_TRT * TRT + b)` and
//! by the absorption rate `Ka_i = KA exp(LKA_TRT * TRT + ETA_KA)`, where `b` is a subject-level
//! eta or an occasion-level kappa (between-occasion variability on F).
//!
//! The oracle is a hand-written piecewise closed form for one-compartment first-order absorption,
//! with no kernel code involved: between consecutive records the depot and central amounts move
//! under the `Ka` in force at the start of the interval, and a dose adds `F D` to the depot with
//! `F` read from the covariate in force at the dose's time (every series record at or before it,
//! the rule the kernels apply to a structural parameter at the same instant).
//!
//! Two wrong implementations are negative controls and must disagree by far more than the
//! tolerance: `F` frozen at the subject's first covariate value (the behaviour a dose context
//! seeded once per subject would give), and `F` read from the covariate *before* a same-time
//! series record.

#![allow(clippy::needless_range_loop)]
use mantra_types::math;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::covariates::{bind_series_backed_covariates, bind_subject_covariates};
use mantra_engine::occasion_execution::{
    simulate_subject_occasion_aware,
    simulate_subject_occasion_aware_with_second_order_sensitivities,
};
use mantra_engine::occasions::build_subject_schedule;
use mantra_engine::{simulate_subject, simulate_subject_with_second_order_sensitivities};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};

const CL: f64 = 3.0;
const V: f64 = 30.0;
const KA: f64 = 1.48;
const LF_TRT: f64 = -0.22314355131420976; // ln 0.8
const LKA_TRT: f64 = 0.3;
const DOSE: f64 = 4.0;
/// Period starts: the reference dose at 0, the test dose at 24 (a short washout, so the first
/// period's depot and central amounts are still present when the second dose comes).
const DOSES: [f64; 2] = [0.0, 24.0];
const OBS: [f64; 9] = [0.5, 1.0, 3.0, 8.0, 23.9, 24.25, 25.0, 30.0, 48.0];
/// `[ETA_KA, b]` for the single-level model, `[ETA_KA, kappa_period1, kappa_period2]` for the
/// occasion-level one.
const ETA: [f64; 2] = [0.12, -0.18];
const LATENT: [f64; 3] = [0.12, -0.1, 0.15];

#[derive(Clone, Copy, PartialEq)]
enum Wrong {
    None,
    /// `F` read once, at the subject's first covariate value, for every dose.
    FrozenAtStart,
    /// `F` read from the covariate before a series record at the dose's own time.
    BeforeSameTimeRecord,
}

/// `TRT` in force at `t` (every record at or before `t`), or strictly before `t`.
fn trt_at(t: f64, strictly_before: bool) -> f64 {
    let changes = [(0.0, 0.0), (DOSES[1], 1.0)];
    changes
        .iter()
        .rfind(|(time, _)| {
            if strictly_before {
                *time < t
            } else {
                *time <= t
            }
        })
        .map_or(0.0, |(_, value)| *value)
}

/// Concentrations at `OBS`. `f_effect(dose_index)` is the part of `ln F` at that dose apart from
/// the formulation's, `lf_trt * TRT`.
fn oracle(eta_ka: f64, f_effect: &dyn Fn(usize) -> f64, wrong: Wrong, lf_trt: f64) -> Vec<f64> {
    let k = CL / V;
    let mut times: Vec<f64> = DOSES.iter().chain(OBS.iter()).copied().collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times.dedup();
    let (mut depot, mut central, mut now) = (0.0, 0.0, 0.0);
    let mut out = Vec::new();
    for t in times {
        // Move to t under the Ka in force at the interval's start.
        let ka = KA * math::exp(LKA_TRT * trt_at(now, false) + eta_ka);
        let h = t - now;
        let (ek, eka) = (math::exp(-k * h), math::exp(-ka * h));
        central = central * ek + depot * ka / (ka - k) * (ek - eka);
        depot *= eka;
        now = t;
        if let Some(index) = DOSES.iter().position(|d| *d == t) {
            let trt = match wrong {
                Wrong::None => trt_at(t, false),
                Wrong::FrozenAtStart => trt_at(0.0, false),
                Wrong::BeforeSameTimeRecord => trt_at(t, true),
            };
            depot += DOSE * math::exp(lf_trt * trt + f_effect(index));
        }
        if OBS.contains(&t) {
            out.push(central / V);
        }
    }
    out
}

fn parameter(id: &str, value: f64, unit: &str, domain: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain,
        "role": "structural"})
}

/// The crossover model. `occasion` puts the random part of `ln F` on an occasion-level kappa
/// (one occasion per dose) instead of a subject-level eta.
fn model(occasion: bool) -> Value {
    let f_effect = if occasion { "KAPPA_F" } else { "ETA_F" };
    let mut random_effects = vec![json!({"id": "IIV", "effects": ["ETA_KA"],
        "covariance": [[0.04]]})];
    if occasion {
        random_effects.push(
            json!({"id": "IOV", "effects": ["KAPPA_F"], "covariance": [[0.01]],
            "level": {"occasion": {"trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}),
        );
    } else {
        random_effects[0] = json!({"id": "IIV", "effects": ["ETA_KA", "ETA_F"],
            "covariance": [[0.04, 0.0], [0.0, 0.01]]});
    }
    let trt = json!({"op": "covariate", "id": "TRT"});
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "series-dose-values-crossover",
            "parameters": [
                parameter("CL", CL, "L/h", "positive"),
                parameter("V", V, "L", "positive"),
                parameter("KA", KA, "1/h", "positive"),
                parameter("LF_TRT", LF_TRT, "1", "real"),
                parameter("LKA_TRT", LKA_TRT, "1", "real"),
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"},
                    "domain": "positive", "role": "residual"}
            ],
            "random_effects": random_effects,
            "covariates": [{"id": "TRT", "imputation": "step_forward"}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "fixed", "id": "CL"}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KA"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "multiply", "args": [{"op": "fixed", "id": "LKA_TRT"}, trt]},
                        {"op": "random_effect", "id": "ETA_KA"}]}}]}},
                {"id": "F_i", "unit": {"symbol": "1"}, "expression": {"op": "exp", "arg":
                    {"op": "add", "args": [
                        {"op": "multiply", "args": [{"op": "fixed", "id": "LF_TRT"}, trt]},
                        {"op": "random_effect", "id": f_effect}]}}}
            ],
            "components": [{
                "kind": "one_compartment_linear", "id": "PK",
                "clearance": "CL_i", "volume": "V_i",
                "routes": {"extravascular": {"absorption_rate": "Ka_i",
                    "dose_values": {"bioavailability": {"source": "individual", "id": "F_i"}}}}
            }],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}]
        },
        "data_bindings": [],
        "capability_requirements": []
    })
}

/// The events. `series_after_dose` puts the period-2 series record after the dose at the same
/// time (a larger `order`), which must not change what the dose reads.
fn events(series_after_dose: bool) -> Value {
    let mut records = Vec::new();
    let mut row = 0;
    let mut push = |time: f64, order: i64, rest: Value| {
        let mut record = json!({"subject": "s", "time": time, "order": order, "source_row": row});
        for (k, v) in rest.as_object().unwrap() {
            record[k] = v.clone();
        }
        row += 1;
        records.push(record);
    };
    for (period, time) in DOSES.iter().enumerate() {
        let series_order = if series_after_dose && period == 1 {
            2
        } else {
            0
        };
        push(
            *time,
            series_order,
            json!({"kind": "series_event", "series": "TRT", "value": period as f64}),
        );
        push(
            *time,
            1,
            json!({"kind": "dose", "administration": "extravascular", "amount": DOSE}),
        );
    }
    for time in OBS {
        push(time, 3, json!({"kind": "observation", "value": 0.1}));
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "TRT", "value": {"type": "numeric", "unit": "1", "lower": 0.0,
            "upper": 1.0}, "missingness": {"policy": "forbidden"}}],
        "records": records
    })
}

fn bound(occasion: bool, series_after_dose: bool) -> (ExecutableModelPlan, SubjectEvents) {
    let plan = load_model_package(&serde_json::to_vec(&model(occasion)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(&serde_json::to_vec(&events(series_after_dose)).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population.subjects[0].clone())
}

fn max_rel(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / y.abs().max(1e-12))
        .fold(0.0, f64::max)
}

fn single_level_oracle(eta: &[f64], wrong: Wrong) -> Vec<f64> {
    let b = eta[1];
    oracle(eta[0], &|_| b, wrong, LF_TRT)
}

fn occasion_oracle(latent: &[f64], wrong: Wrong) -> Vec<f64> {
    let kappa = [latent[1], latent[2]];
    oracle(latent[0], &|dose| kappa[dose], wrong, LF_TRT)
}

#[test]
fn a_dose_reads_the_series_covariate_in_force_at_its_time() {
    for series_after_dose in [false, true] {
        let (plan, subject) = bound(false, series_after_dose);
        let values: Vec<f64> =
            simulate_subject(&plan, &subject, &ETA, GenericOdeSolverPolicy::default())
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect();
        let truth = single_level_oracle(&ETA, Wrong::None);
        assert!(
            max_rel(&values, &truth) < 1e-10,
            "series after dose {series_after_dose}: {values:?} vs {truth:?}"
        );
        for wrong in [Wrong::FrozenAtStart, Wrong::BeforeSameTimeRecord] {
            let control = single_level_oracle(&ETA, wrong);
            assert!(
                max_rel(&control, &truth) > 0.05,
                "the control is not distinguishable"
            );
            assert!(max_rel(&values, &control) > 0.05);
        }
    }
}

#[test]
fn a_dose_reads_a_constant_covariate_beside_a_series_one() {
    // `F` reads the subject's sequence, `Ka` the period's formulation. The value-only dose context
    // once held the parameters alone, and this model was refused for an unresolved covariate.
    const LF_SEQ: f64 = 0.4;
    let mut package = model(false);
    let scientific = &mut package["scientific_model"];
    scientific["parameters"][3] = parameter("LF_SEQ", LF_SEQ, "1", "real");
    scientific["individual_parameters"][3]["expression"] = json!({"op": "exp", "arg":
        {"op": "add", "args": [
            {"op": "multiply", "args": [{"op": "fixed", "id": "LF_SEQ"},
                {"op": "covariate", "id": "SEQ"}]},
            {"op": "random_effect", "id": "ETA_F"}]}});
    let mut data = events(false);
    data["covariates"] = json!([{"id": "SEQ", "value": {"type": "numeric", "unit": "1",
        "lower": 0.0, "upper": 1.0}, "missingness": {"policy": "forbidden"}}]);
    let records = data["records"].as_array_mut().unwrap();
    let row = records.len();
    records.push(
        json!({"subject": "s", "time": 0.0, "order": -1, "source_row": row,
        "kind": "covariate_value", "covariate": "SEQ", "value": 1.0}),
    );
    let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(&serde_json::to_vec(&data).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    let subject = &population.subjects[0];
    let plan = bind_subject_covariates(&plan, subject)
        .unwrap()
        .expect("the plan reads covariates");
    let truth = |eta: &[f64]| oracle(eta[0], &|_| LF_SEQ + eta[1], Wrong::None, 0.0);
    let policy = GenericOdeSolverPolicy::default();
    let values: Vec<f64> = simulate_subject(&plan, subject, &ETA, policy)
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect();
    assert!(max_rel(&values, &truth(&ETA)) < 1e-10, "{values:?}");
    let ignored = oracle(ETA[0], &|_| ETA[1], Wrong::None, 0.0);
    assert!(max_rel(&values, &ignored) > 0.3);
    let carried: Vec<f64> =
        simulate_subject_with_second_order_sensitivities(&plan, subject, &ETA, policy)
            .unwrap()
            .into_iter()
            .map(|p| p.prediction.prediction)
            .collect();
    assert!(max_rel(&carried, &truth(&ETA)) < 1e-10, "{carried:?}");
}

#[test]
fn single_level_derivatives_match_finite_differences_of_the_closed_form() {
    let (plan, subject) = bound(false, false);
    let sensitivities = simulate_subject_with_second_order_sensitivities(
        &plan,
        &subject,
        &ETA,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let h = 1e-5;
    for i in 0..ETA.len() {
        let mut up = ETA;
        let mut down = ETA;
        up[i] += h;
        down[i] -= h;
        let (fu, fd) = (
            single_level_oracle(&up, Wrong::None),
            single_level_oracle(&down, Wrong::None),
        );
        for (r, sensitivity) in sensitivities.iter().enumerate() {
            let fd_gradient = (fu[r] - fd[r]) / (2.0 * h);
            let scale = fd_gradient.abs().max(1e-6);
            assert!(
                (sensitivity.eta_gradient[i] - fd_gradient).abs() / scale < 1e-6,
                "record {r} coordinate {i}: {} vs {fd_gradient}",
                sensitivity.eta_gradient[i]
            );
        }
    }
    // The F coordinate's second derivative: d2C/db2 = C wherever C is linear in F (after the
    // second dose the first dose's share is not scaled by the second F, so only check before it).
    for (r, sensitivity) in sensitivities.iter().enumerate() {
        if OBS[r] < DOSES[1] {
            let c = sensitivity.prediction.prediction;
            assert!((sensitivity.eta_hessian[1][1] - c).abs() / c < 1e-8);
        }
    }
}

#[test]
fn occasion_level_bioavailability_reads_each_period_s_covariate() {
    for series_after_dose in [false, true] {
        let (plan, subject) = bound(true, series_after_dose);
        let schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let values: Vec<f64> = simulate_subject_occasion_aware(
            &plan,
            &subject,
            &schedule,
            &LATENT,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect();
        let truth = occasion_oracle(&LATENT, Wrong::None);
        assert!(
            max_rel(&values, &truth) < 1e-10,
            "series after dose {series_after_dose}: {values:?} vs {truth:?}"
        );
        assert!(max_rel(&values, &occasion_oracle(&LATENT, Wrong::FrozenAtStart)) > 0.05);
        let sensitivities = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &plan,
            &subject,
            &schedule,
            &LATENT,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let h = 1e-5;
        for i in 0..LATENT.len() {
            let mut up = LATENT;
            let mut down = LATENT;
            up[i] += h;
            down[i] -= h;
            let (fu, fd) = (
                occasion_oracle(&up, Wrong::None),
                occasion_oracle(&down, Wrong::None),
            );
            for (r, sensitivity) in sensitivities.iter().enumerate() {
                let fd_gradient = (fu[r] - fd[r]) / (2.0 * h);
                let scale = fd_gradient.abs().max(1e-6);
                assert!(
                    (sensitivity.eta_gradient[i] - fd_gradient).abs() / scale < 1e-6,
                    "record {r} coordinate {i}: {} vs {fd_gradient}",
                    sensitivity.eta_gradient[i]
                );
            }
        }
    }
}

#[test]
fn an_initial_state_or_likelihood_reading_a_series_covariate_stays_refused() {
    // The binding-time refusals other than `dose_values` are unchanged (issue #60).
    let mut package = model(false);
    package["scientific_model"]["endpoints"][0]["likelihood"] = json!({
        "kind": "custom",
        "observed_nll": {"op": "multiply", "args": [
            {"op": "individual", "id": "F_i"}, {"op": "constant", "value": 0.0}]}
    });
    let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(&serde_json::to_vec(&events(false)).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let error = bind_series_backed_covariates(plan, &population.declarations)
        .expect_err("a likelihood reading a series covariate is refused");
    assert!(error.to_string().contains("likelihood"), "{error}");
}

// Issue #237, Stage 0b: derived metrics at a supplied latent vector on an occasion-level plan
// whose dose value reads the series. One single-dose period per formulation, as a paired
// counterfactual reads it: the same subject's eta and kappa under `TRT = 0` and `TRT = 1`.

fn single_dose_events(trt: f64) -> Value {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "TRT", "value": {"type": "numeric", "unit": "1", "lower": 0.0,
            "upper": 1.0}, "missingness": {"policy": "forbidden"}}],
        "records": [
            {"subject": "v", "time": 0.0, "order": 0, "source_row": 0,
                "kind": "series_event", "series": "TRT", "value": trt},
            {"subject": "v", "time": 0.0, "order": 1, "source_row": 1,
                "kind": "dose", "administration": "extravascular", "amount": DOSE},
            {"subject": "v", "time": 2.0, "order": 2, "source_row": 2,
                "kind": "observation", "value": 0.1}
        ]
    })
}

fn metric_request(end: f64) -> mantra_engine::derived_metrics::request::DerivedMetricRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-request/v1alpha2",
        "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": end},
            "event_side": "after", "end_event_side": "before"},
        "metrics": [{"id": "auc", "kind": "integral"}, {"id": "cmax", "kind": "maximum"}],
        "population": {"kind": "typical"},
        "numerics": {"absolute_tolerance": 1e-12, "relative_tolerance": 1e-10,
            "maximum_refinements": 40}
    }))
    .unwrap()
}

fn bound_single_dose(occasion: bool, trt: f64) -> (ExecutableModelPlan, SubjectEvents) {
    let plan = load_model_package(&serde_json::to_vec(&model(occasion)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(&serde_json::to_vec(&single_dose_events(trt)).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population.subjects[0].clone())
}

/// `(AUC over [0, end], Cmax)` of one oral dose by the Bateman closed form.
fn bateman(trt: f64, eta_ka: f64, f_effect: f64, end: f64) -> (f64, f64) {
    let k = CL / V;
    let ka = KA * math::exp(LKA_TRT * trt + eta_ka);
    let f = math::exp(LF_TRT * trt + f_effect);
    let scale = f * DOSE * ka / (V * (ka - k));
    let auc = scale * ((1.0 - math::exp(-k * end)) / k - (1.0 - math::exp(-ka * end)) / ka);
    let tmax = math::ln(ka / k) / (ka - k);
    let cmax = scale * (math::exp(-k * tmax) - math::exp(-ka * tmax));
    (auc, cmax)
}

#[test]
fn metrics_at_a_supplied_occasion_latent_match_the_closed_form() {
    use mantra_engine::derived_metrics::{evaluate_subject_metrics, SubjectLatent};
    let policy = mantra_model::RuntimePolicy::default();
    let (eta_ka, kappa) = (0.12, -0.1);
    for trt in [0.0, 1.0] {
        let (plan, subject) = bound_single_dose(true, trt);
        let latent = SubjectLatent {
            eta: vec![eta_ka],
            occasion: vec![vec![kappa]],
            period: Vec::new(),
            group: Vec::new(),
        };
        let results =
            evaluate_subject_metrics(&plan, &subject, &latent, &metric_request(48.0), &policy)
                .unwrap();
        let (auc, cmax) = bateman(trt, eta_ka, kappa, 48.0);
        let value = |id: &str| {
            results
                .iter()
                .find(|result| result.id == id)
                .and_then(|result| result.value)
                .unwrap()
        };
        assert!(
            (value("auc") - auc).abs() / auc < 1e-8,
            "{} vs {auc}",
            value("auc")
        );
        assert!(
            (value("cmax") - cmax).abs() / cmax < 1e-8,
            "{} vs {cmax}",
            value("cmax")
        );
        // The kappa is read: zero effects give the typical values, which differ.
        let typical = SubjectLatent {
            eta: vec![0.0],
            occasion: vec![vec![0.0]],
            period: Vec::new(),
            group: Vec::new(),
        };
        let at_zero =
            evaluate_subject_metrics(&plan, &subject, &typical, &metric_request(48.0), &policy)
                .unwrap();
        let (auc0, _) = bateman(trt, 0.0, 0.0, 48.0);
        let auc_at_zero = at_zero[0].value.unwrap();
        assert!((auc_at_zero - auc0).abs() / auc0 < 1e-8);
        assert!((auc_at_zero - auc).abs() / auc > 0.05);
    }
}

#[test]
fn a_supplied_latent_must_match_the_scenario_s_schedules() {
    use mantra_engine::derived_metrics::{evaluate_subject_metrics, SubjectLatent};
    let policy = mantra_model::RuntimePolicy::default();
    let (plan, subject) = bound_single_dose(true, 1.0);
    let two_groups = SubjectLatent {
        eta: vec![0.0],
        occasion: vec![vec![0.0], vec![0.0]],
        period: Vec::new(),
        group: Vec::new(),
    };
    let error =
        evaluate_subject_metrics(&plan, &subject, &two_groups, &metric_request(48.0), &policy)
            .unwrap_err()
            .to_string();
    assert!(error.contains("occasion group"), "{error}");
    let (single, subject) = bound_single_dose(false, 1.0);
    let with_kappa = SubjectLatent {
        eta: vec![0.0, 0.0],
        occasion: vec![vec![0.0]],
        period: Vec::new(),
        group: Vec::new(),
    };
    let error = evaluate_subject_metrics(
        &single,
        &subject,
        &with_kappa,
        &metric_request(48.0),
        &policy,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("without an occasion block"), "{error}");
    // The single-level plan, with its dose value reading the series, runs (issue #99's refusal is
    // narrowed to dose values that move an event time).
    let plain = SubjectLatent {
        eta: vec![0.12, -0.18],
        occasion: Vec::new(),
        period: Vec::new(),
        group: Vec::new(),
    };
    let results =
        evaluate_subject_metrics(&single, &subject, &plain, &metric_request(48.0), &policy)
            .unwrap();
    let (auc, _) = bateman(1.0, 0.12, -0.18, 48.0);
    assert!((results[0].value.unwrap() - auc).abs() / auc < 1e-8);
}

#[test]
fn the_population_report_reads_an_occasion_plan_at_its_typical_values() {
    let (plan, _) = bound_single_dose(true, 1.0);
    let document = load_event_document(&serde_json::to_vec(&single_dose_events(1.0)).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let report = mantra_engine::derived_metrics::compute_derived_metrics(
        &plan,
        &population,
        &metric_request(48.0),
        &mantra_model::RuntimePolicy::default(),
        "hash",
    )
    .unwrap();
    let (auc, cmax) = bateman(1.0, 0.0, 0.0, 48.0);
    for (metric, exact) in report.results[0].metrics.iter().zip([auc, cmax]) {
        let value = metric.value.unwrap();
        assert!((value - exact).abs() < 1e-8 * exact, "{value} vs {exact}");
    }
}

#[test]
fn the_integral_to_infinity_at_an_occasion_latent_is_f_dose_over_clearance() {
    use mantra_engine::derived_metrics::{evaluate_subject_metrics, SubjectLatent};
    let mut request = metric_request(24.0);
    request.metrics =
        serde_json::from_value(json!([{"id": "auc_inf", "kind": "integral_to_infinity"}])).unwrap();
    for trt in [0.0, 1.0] {
        let (plan, subject) = bound_single_dose(true, trt);
        let kappa = -0.1;
        let latent = SubjectLatent {
            eta: vec![0.12],
            occasion: vec![vec![kappa]],
            period: Vec::new(),
            group: Vec::new(),
        };
        let results = evaluate_subject_metrics(
            &plan,
            &subject,
            &latent,
            &request,
            &mantra_model::RuntimePolicy::default(),
        )
        .unwrap();
        let exact = math::exp(LF_TRT * trt + kappa) * DOSE / CL;
        let value = results[0].value.unwrap();
        assert!((value - exact).abs() < 1e-9 * exact, "{value} vs {exact}");
    }
}
