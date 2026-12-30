//! Issue #197: model-sourced dose *timing* (`lag`, `duration`) under occasion-level random
//! effects and `iov_lumped`.
//!
//! A dose belongs to the occasion of its nominal record. Its quantities are resolved there, from
//! the pre-dose amounts, under that occasion's parameters; its lagged start and its infusion stop
//! are queued at instants that move with the parameters, and when the loop reaches one it switches
//! back to the dose's own occasion until the next record (the rule a recorded lag has always
//! followed, `tests/occasion_dose_paths_golden.rs`).
//!
//! The oracle is a closed form derived by hand for a one-compartment model with
//! `k_g = CL·exp(eta_CL + kappa_CL_g)/V`, a bioavailability that reads the pre-dose amount
//! (`F = F0/(1 + A/D50)`), and, per dose of occasion `g`,
//!
//! ```text
//!   lag_g = L0·exp(eta_L + kappa_L_g)        a bolus applied at t_g + lag_g
//!   dur_g = D0·exp(eta_D + kappa_D_g)        an infusion at F·AMT/dur_g over [t_g, t_g + dur_g]
//! ```
//!
//! between steps `A` follows `dA/dt = R - k A` under the occasion of the last step, exactly.
//! An implementation that applies a landed dose under the occasion it lands in, drops the
//! instant's derivative, or runs the occasion loop at the instant's value alone fails these tests.
use mantra_types::math;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::block_elimination::{
    evaluate_subject_occasion_aware_block_elimination, BlockSearchDirection,
};
use mantra_engine::iov_lumped::{
    simulate_subject_with_iov_lumped, simulate_subject_with_iov_lumped_second_order_sensitivities,
};
use mantra_engine::occasion_execution::{
    simulate_subject_occasion_aware,
    simulate_subject_occasion_aware_with_second_order_sensitivities,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_engine::simulate_subject;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const CL: f64 = 4.0;
const V: f64 = 20.0;
const F0: f64 = 0.9;
const D50: f64 = 30.0;
const AMT: f64 = 100.0;
const L0: f64 = 2.5;
const D0: f64 = 3.0;

const DOSE_TIMES: [f64; 3] = [0.0, 8.0, 16.0];
const OBS_TIMES: [f64; 7] = [1.0, 4.0, 9.0, 12.0, 17.0, 22.0, 30.0];

/// Which timing quantity the model sources.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Timing {
    Lag,
    Duration,
}

const KERNELS: [&str; 2] = ["analytical", "matrix_exponential"];

/// The kernels whose occasion loops carry a moving instant: the closed forms, and the
/// `generic_ode` integrator's (issue #197, its last stage), held to an integrator's tolerance.
const OCCASION_KERNELS: [&str; 3] = ["analytical", "matrix_exponential", "generic_ode"];

/// The relative tolerance a kernel's values meet against the closed form.
fn tolerance(kernel: &str) -> f64 {
    if kernel == "generic_ode" {
        1e-6
    } else {
        1e-10
    }
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn random(id: &str) -> Value {
    json!({"op": "random_effect", "id": id})
}
fn exp_of(base: &str, effects: &[&str]) -> Value {
    let exponent = match effects {
        [only] => random(only),
        _ => json!({"op": "add", "args": effects.iter().map(|id| random(id)).collect::<Vec<_>>()}),
    };
    json!({"op": "multiply", "args": [fixed(base), {"op": "exp", "arg": exponent}]})
}

fn diagonal(values: &[f64]) -> Value {
    Value::Array(
        (0..values.len())
            .map(|i| {
                Value::Array(
                    (0..values.len())
                        .map(|j| json!(if i == j { values[i] } else { 0.0 }))
                        .collect(),
                )
            })
            .collect(),
    )
}

/// The component for `kernel`, its prediction and the name its central amount is read by.
fn component(kernel: &str, timing: Timing) -> (Value, Value, &'static str) {
    match kernel {
        "analytical" => (
            json!({"kind": "one_compartment_linear", "id": "PK",
                   "administration": if timing == Timing::Duration { "infusion" } else { "iv_bolus" },
                   "clearance": "CL_i", "volume": "V_i"}),
            json!("central_concentration"),
            "central",
        ),
        "generic_ode" => (
            json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                   "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                       {"op": "individual", "id": "K_i"}, {"op": "state", "id": "Central"}]}}],
                   "dosing": {"mode": "direct", "dose_compartment": "Central"}}),
            json!({"compartment": {"id": "Central"}}),
            "Central",
        ),
        _ => (
            json!({"kind": "matrix_exponential", "id": "PK", "compartments": ["Central"],
                   "transfers": [],
                   "eliminations": [{"compartment": "Central", "rate": "K_i"}],
                   "dose_compartment": "Central"}),
            json!({"compartment": {"id": "Central"}}),
            "Central",
        ),
    }
}

/// The occasion model: `ETA_CL`, `ETA_T` subject-level; `KAPPA_CL`, `KAPPA_T` per occasion, where
/// `T` is the timing quantity's own effect.
fn document(kernel: &str, timing: Timing) -> Value {
    let (component, prediction, compartment) = component(kernel, timing);
    let (timing_id, timing_base, timing_unit, slot) = match timing {
        Timing::Lag => ("LAG_i", "L0", "h", "lag"),
        Timing::Duration => ("DUR_i", "D0", "h", "duration"),
    };
    let f_expression = json!({"op": "divide", "numerator": fixed("F0"),
        "denominator": {"op": "add", "args": [
            {"op": "constant", "value": 1.0},
            {"op": "divide", "numerator": {"op": "state", "id": compartment},
             "denominator": fixed("D50")}]}});
    let mut dose_values = json!({"bioavailability": {"source": "individual", "id": "F_i"}});
    dose_values[slot] = json!({"source": "individual", "id": timing_id});
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "occasion-dose-timing",
            "parameters": [
                {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "F0", "value": F0, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "D50", "value": D50, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "L0", "value": L0, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"},
                {"id": "D0", "value": D0, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_T"], "covariance": diagonal(&[0.09, 0.04])},
                {"id": "IOV", "effects": ["KAPPA_CL", "KAPPA_T"], "covariance": diagonal(&[0.04, 0.05]),
                 "level": {"occasion": {"trigger": {"kind": "dose"},
                                        "sharing": {"mode": "independent"},
                                        "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": exp_of("CL", &["ETA_CL", "KAPPA_CL"])},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": fixed("V")},
                {"id": "K_i", "unit": {"symbol": "1/h"},
                 "expression": {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                                "denominator": {"op": "individual", "id": "V_i"}}},
                {"id": "F_i", "unit": {"symbol": "1"}, "expression": f_expression},
                {"id": timing_id, "unit": {"symbol": timing_unit},
                 "expression": exp_of(timing_base, &["ETA_T", "KAPPA_T"])}
            ],
            "components": [component],
            "dose_values": dose_values,
            "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).map_err(|e| e.to_string())?)
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

fn plan(document: &Value) -> ExecutableModelPlan {
    compile(document).unwrap()
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

/// The doses record their amount; `recorded_lag` is a lag carried by every dose record.
fn subject(recorded_lag: Option<f64>) -> SubjectEvents {
    let mut timeline: Vec<(f64, EventKind)> = Vec::new();
    for time in DOSE_TIMES {
        timeline.push((
            time,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(AMT),
                rate: None,
                duration: None,
                lag: recorded_lag,
                bioavailability: None,
                tags: Default::default(),
            },
        ));
    }
    for (index, time) in OBS_TIMES.iter().enumerate() {
        timeline.push((
            *time,
            EventKind::Observation {
                value: 1.0 + 0.05 * index as f64,
            },
        ));
    }
    timeline.sort_by(|a, b| a.0.total_cmp(&b.0));
    let records: Vec<EventRecord> = timeline
        .into_iter()
        .enumerate()
        .map(|(row, (time, event))| record(row, time, event))
        .collect();
    compile_events(&records).unwrap().subjects.remove(0)
}

fn schedule(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> SubjectOccasionSchedule {
    build_subject_schedule(
        plan.occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        subject,
    )
    .unwrap()
}

/// `[eta_CL, eta_T; kappa_CL, kappa_T per occasion]`. The first dose's lag
/// (`2.5·exp(0.35 + 0.95) ≈ 9.2`) lands it in occasion 1, after the observation at 9.
fn latent() -> Vec<f64> {
    vec![0.12, 0.35, 0.30, 0.95, -0.25, 0.20, 0.10, -0.30]
}

/// Which occasion a moved step is applied under.
#[derive(Clone, Copy, PartialEq)]
enum Apply {
    /// The dose's own (nominal) occasion: the engine's rule.
    Nominal,
    /// The occasion it lands in (the control).
    Landing,
}

#[derive(Clone, Copy)]
enum Step {
    Nominal(usize),
    Moved(usize),
    Observe(usize),
}

/// Amounts at `OBS_TIMES`.
fn oracle(latent: &[f64], timing: Timing, apply: Apply) -> Vec<f64> {
    let (eta_cl, eta_t) = (latent[0], latent[1]);
    let kappa = |group: usize| (latent[2 + 2 * group], latent[3 + 2 * group]);
    let quantity = |group: usize| match timing {
        Timing::Lag => L0 * math::exp(eta_t + kappa(group).1),
        Timing::Duration => D0 * math::exp(eta_t + kappa(group).1),
    };
    let occasion_at = |time: f64| DOSE_TIMES.iter().rposition(|t| *t <= time).unwrap_or(0);
    let mut steps: Vec<(f64, Step)> = Vec::new();
    for (group, time) in DOSE_TIMES.iter().enumerate() {
        steps.push((*time, Step::Nominal(group)));
        steps.push((time + quantity(group), Step::Moved(group)));
    }
    for (index, time) in OBS_TIMES.iter().enumerate() {
        steps.push((*time, Step::Observe(index)));
    }
    steps.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = vec![0.0; OBS_TIMES.len()];
    let mut resolved = [0.0; 3];
    let (mut amount, mut rate, mut now, mut active) = (0.0_f64, 0.0_f64, 0.0_f64, 0_usize);
    for (time, step) in steps {
        let k = CL * math::exp(eta_cl + kappa(active).0) / V;
        let decay = math::exp(-k * (time - now));
        amount = amount * decay + rate / k * (1.0 - decay);
        now = time;
        active = match (step, apply) {
            (Step::Nominal(group) | Step::Moved(group), Apply::Nominal) => group,
            (Step::Moved(_), Apply::Landing) => occasion_at(time),
            (Step::Nominal(group), Apply::Landing) => group,
            (Step::Observe(_), _) => occasion_at(time),
        };
        match step {
            Step::Nominal(group) => {
                let f = F0 / (1.0 + amount / D50);
                resolved[group] = f * AMT;
                if timing == Timing::Duration {
                    rate += resolved[group] / quantity(group);
                }
            }
            Step::Moved(group) => match timing {
                Timing::Lag => amount += resolved[group],
                Timing::Duration => rate -= resolved[group] / quantity(group),
            },
            Step::Observe(index) => out[index] = amount,
        }
    }
    out
}

fn scale(kernel: &str) -> f64 {
    if kernel == "analytical" {
        V
    } else {
        1.0
    }
}

fn values(
    plan: &ExecutableModelPlan,
    kernel: &str,
    subject: &SubjectEvents,
    x: &[f64],
) -> Vec<f64> {
    simulate_subject_occasion_aware(
        plan,
        subject,
        &schedule(plan, subject),
        x,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .into_iter()
    .map(|p| p.prediction * scale(kernel))
    .collect()
}

fn max_relative(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / y.abs().max(1e-12))
        .fold(0.0, f64::max)
}

#[test]
fn a_model_sourced_lag_or_duration_under_occasions_matches_the_closed_form_on_each_kernel() {
    let subject = subject(None);
    let latent = latent();
    for timing in [Timing::Lag, Timing::Duration] {
        let truth = oracle(&latent, timing, Apply::Nominal);
        let landing = oracle(&latent, timing, Apply::Landing);
        // The control differs: the first dose's moved step lands in occasion 1.
        assert!(
            max_relative(&landing, &truth) > 1e-3,
            "{timing:?}: the fixture never moves a step across an occasion"
        );
        for kernel in OCCASION_KERNELS {
            let plan = plan(&document(kernel, timing));
            let got = values(&plan, kernel, &subject, &latent);
            let error = max_relative(&got, &truth);
            assert!(
                error < tolerance(kernel),
                "{kernel} {timing:?}: value error {error:e}"
            );
            assert!(max_relative(&got, &landing) > 1e-4);
        }
    }
}

#[test]
fn moving_instants_under_occasions_carry_gradients_and_hessians() {
    let subject = subject(None);
    let latent = latent();
    let h = 1e-5;
    for timing in [Timing::Lag, Timing::Duration] {
        for kernel in OCCASION_KERNELS {
            let plan = plan(&document(kernel, timing));
            let schedule = schedule(&plan, &subject);
            // The integrator's own error sets the floor of the differences.
            let (gradient_tolerance, hessian_tolerance) = if kernel == "generic_ode" {
                (1e-4, 1e-2)
            } else {
                (1e-6, 1e-4)
            };
            let pass_at = |x: &[f64]| {
                simulate_subject_occasion_aware_with_second_order_sensitivities(
                    &plan,
                    &subject,
                    &schedule,
                    x,
                    GenericOdeSolverPolicy::default(),
                )
                .unwrap()
            };
            let pass = pass_at(&latent);
            let s = scale(kernel);
            for i in 0..latent.len() {
                let mut up = latent.clone();
                let mut down = latent.clone();
                up[i] += h;
                down[i] -= h;
                let plus = oracle(&up, timing, Apply::Nominal);
                let minus = oracle(&down, timing, Apply::Nominal);
                let (plus_pass, minus_pass) = (pass_at(&up), pass_at(&down));
                for (r, row) in pass.iter().enumerate() {
                    let expected = (plus[r] - minus[r]) / (2.0 * h);
                    let got = row.eta_gradient[i] * s;
                    assert!(
                        (got - expected).abs() < gradient_tolerance * (1.0 + expected.abs()),
                        "{kernel} {timing:?}: dA[{r}]/dx[{i}]: {got} vs {expected}"
                    );
                    for j in 0..latent.len() {
                        let expected = (plus_pass[r].eta_gradient[j]
                            - minus_pass[r].eta_gradient[j])
                            / (2.0 * h)
                            * s;
                        let got = row.eta_hessian[j][i] * s;
                        assert!(
                            (got - expected).abs() < hessian_tolerance * (1.0 + expected.abs()),
                            "{kernel} {timing:?}: d2A[{r}]/dx[{j}]dx[{i}]: {got} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_literal_model_lag_is_bitwise_the_recorded_lag_under_occasions() {
    for kernel in KERNELS {
        let mut literal = document(kernel, Timing::Lag);
        literal["scientific_model"]["dose_values"]["lag"] =
            json!({"source": "literal", "value": 9.25});
        let mut recorded = literal.clone();
        recorded["scientific_model"]["dose_values"]
            .as_object_mut()
            .unwrap()
            .remove("lag");
        let (literal, recorded) = (plan(&literal), plan(&recorded));
        let (model_subject, data_subject) = (subject(None), subject(Some(9.25)));
        let latent = latent();
        let a = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &literal,
            &model_subject,
            &schedule(&literal, &model_subject),
            &latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let b = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &recorded,
            &data_subject,
            &schedule(&recorded, &data_subject),
            &latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(
                x.prediction.prediction.to_bits(),
                y.prediction.prediction.to_bits(),
                "{kernel}"
            );
            for (gx, gy) in x.eta_gradient.iter().zip(&y.eta_gradient) {
                assert_eq!(gx.to_bits(), gy.to_bits(), "{kernel} gradient");
            }
        }
    }
}

#[test]
fn equal_occasion_draws_reproduce_the_single_level_model() {
    // With the same draw `c` in every occasion the switch back is invisible: the occasion model
    // at `[eta; c, c, c]` is the plain model at `eta + c`, which the single-level loops compute.
    let subject = subject(None);
    for timing in [Timing::Lag, Timing::Duration] {
        for kernel in OCCASION_KERNELS {
            let occasion = plan(&document(kernel, timing));
            let mut plain_document = document(kernel, timing);
            let scientific = &mut plain_document["scientific_model"];
            scientific["random_effects"].as_array_mut().unwrap().pop();
            for parameter in scientific["individual_parameters"].as_array_mut().unwrap() {
                match parameter["id"].as_str().unwrap() {
                    "CL_i" => parameter["expression"] = exp_of("CL", &["ETA_CL"]),
                    "LAG_i" => parameter["expression"] = exp_of("L0", &["ETA_T"]),
                    "DUR_i" => parameter["expression"] = exp_of("D0", &["ETA_T"]),
                    _ => {}
                }
            }
            let plain = plan(&plain_document);
            let (c_cl, c_t) = (0.2, -0.3);
            let latent = [0.12, 0.35, c_cl, c_t, c_cl, c_t, c_cl, c_t];
            let got = values(&occasion, kernel, &subject, &latent);
            let single: Vec<f64> = simulate_subject(
                &plain,
                &subject,
                &[0.12 + c_cl, 0.35 + c_t],
                GenericOdeSolverPolicy::default(),
            )
            .unwrap()
            .into_iter()
            .map(|p| p.prediction * scale(kernel))
            .collect();
            let error = max_relative(&got, &single);
            assert!(error < tolerance(kernel), "{kernel} {timing:?}: {error:e}");
        }
    }
}

/// The `iov_lumped` twin: each occasion's draw is its own subject-level eta, masked outside it.
fn lumped_document(kernel: &str, timing: Timing) -> Value {
    let mut document = document(kernel, timing);
    let scientific = &mut document["scientific_model"];
    let timing_id = match timing {
        Timing::Lag => "LAG_i",
        Timing::Duration => "DUR_i",
    };
    scientific["random_effects"] = json!([
        {"id": "IIV",
         "effects": ["ETA_CL", "ETA_T", "ETA_CL_1", "ETA_CL_2", "ETA_CL_3",
                     "ETA_T_1", "ETA_T_2", "ETA_T_3"],
         "covariance": diagonal(&[0.09, 0.04, 0.03, 0.03, 0.03, 0.05, 0.05, 0.05]),
         "structure": {"kind": "block_diagonal", "blocks": [
             ["ETA_CL", "ETA_T"], ["ETA_CL_1", "ETA_T_1"], ["ETA_CL_2", "ETA_T_2"],
             ["ETA_CL_3", "ETA_T_3"]]}}
    ]);
    let rule = json!({"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                      "before_first_boundary": "own_occasion"});
    scientific["iov_lumped"] = json!([
        {"id": "CL_IOV", "parameter": "CL_i", "rule": rule, "max_groups": 3,
         "group_etas": ["ETA_CL_1", "ETA_CL_2", "ETA_CL_3"]},
        {"id": "T_IOV", "parameter": timing_id, "rule": rule, "max_groups": 3,
         "group_etas": ["ETA_T_1", "ETA_T_2", "ETA_T_3"]}
    ]);
    for parameter in scientific["individual_parameters"].as_array_mut().unwrap() {
        match parameter["id"].as_str().unwrap() {
            "CL_i" => {
                parameter["expression"] =
                    exp_of("CL", &["ETA_CL", "ETA_CL_1", "ETA_CL_2", "ETA_CL_3"]);
            }
            "LAG_i" => {
                parameter["expression"] = exp_of("L0", &["ETA_T", "ETA_T_1", "ETA_T_2", "ETA_T_3"]);
            }
            "DUR_i" => {
                parameter["expression"] = exp_of("D0", &["ETA_T", "ETA_T_1", "ETA_T_2", "ETA_T_3"]);
            }
            _ => {}
        }
    }
    document
}

#[test]
fn iov_lumped_model_timing_matches_the_occasion_closed_form_on_each_kernel() {
    let subject = subject(None);
    let latent = latent();
    // `[ETA_CL, ETA_T, ETA_CL_1..3, ETA_T_1..3]` from `[eta; kappa per occasion]`.
    let eta: Vec<f64> = [latent[0], latent[1]]
        .into_iter()
        .chain((0..3).map(|g| latent[2 + 2 * g]))
        .chain((0..3).map(|g| latent[3 + 2 * g]))
        .collect();
    let h = 1e-5;
    for timing in [Timing::Lag, Timing::Duration] {
        let truth = oracle(&latent, timing, Apply::Nominal);
        for kernel in KERNELS {
            let plan = plan(&lumped_document(kernel, timing));
            let got: Vec<f64> = simulate_subject_with_iov_lumped(&plan, &subject, &eta)
                .unwrap()
                .into_iter()
                .map(|p| p.prediction * scale(kernel))
                .collect();
            let error = max_relative(&got, &truth);
            assert!(error < 1e-10, "lumped {kernel} {timing:?}: {error:e}");
            let pass =
                simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &eta)
                    .unwrap();
            for i in 0..eta.len() {
                let at = |delta: f64| -> Vec<f64> {
                    let mut x = eta.clone();
                    x[i] += delta;
                    simulate_subject_with_iov_lumped(&plan, &subject, &x)
                        .unwrap()
                        .into_iter()
                        .map(|p| p.prediction * scale(kernel))
                        .collect()
                };
                let (plus, minus) = (at(h), at(-h));
                for (r, row) in pass.iter().enumerate() {
                    let expected = (plus[r] - minus[r]) / (2.0 * h);
                    let got = row.eta_gradient[i] * scale(kernel);
                    assert!(
                        (got - expected).abs() < 1e-6 * (1.0 + expected.abs()),
                        "lumped {kernel} {timing:?}: dA[{r}]/deta[{i}]: {got} vs {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_truncated_derivative_scope_refuses_a_moving_instant_by_name() {
    let subject = subject(None);
    let plan = plan(&document("analytical", Timing::Lag));
    let schedule = schedule(&plan, &subject);
    let error = evaluate_subject_occasion_aware_block_elimination(
        &plan,
        &subject,
        &schedule,
        None,
        BlockSearchDirection::TruncatedHessian,
        1e-6,
        200,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("truncated occasion derivative scope"),
        "{error}"
    );
    assert!(error.contains("issue #197"), "{error}");
    // A literal lag does not move: the same scope carries it.
    let mut literal = document("analytical", Timing::Lag);
    literal["scientific_model"]["dose_values"]["lag"] = json!({"source": "literal", "value": 0.5});
    let literal = plan_of(&literal);
    evaluate_subject_occasion_aware_block_elimination(
        &literal,
        &subject,
        &schedule,
        None,
        BlockSearchDirection::TruncatedHessian,
        1e-6,
        200,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
}

fn plan_of(document: &Value) -> ExecutableModelPlan {
    plan(document)
}

#[test]
fn generic_ode_occasion_timing_and_lumped_dose_values_stay_refused_by_name() {
    let ode = json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                     "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                         {"op": "individual", "id": "K_i"}, {"op": "state", "id": "Central"}]}}],
                     "dosing": {"mode": "direct", "dose_compartment": "Central"}});
    let mut lumped = lumped_document("matrix_exponential", Timing::Lag);
    lumped["scientific_model"]["components"] = json!([ode]);
    let error = compile(&lumped).unwrap_err();
    assert!(
        error.contains("iov_lumped") && error.contains("issue #183"),
        "{error}"
    );
}

// --------------------------------------------------------------------------------------------
// A depot release window and a transit lag that move under occasions (issue #197)
// --------------------------------------------------------------------------------------------

/// A one-compartment disposition fed by extravascular doses, with `CL` and the timing quantity
/// each carrying a subject eta and an occasion kappa: a `mammillary_linear` depot whose release
/// lasts `TR_i` (`release` once refused under occasions, issue #171), or a three-stage
/// `transit_absorption_linear` whose dose lag is `LAG_i`.
fn extravascular_document(kind: &str, occasions: bool) -> Value {
    let (base, id) = match kind {
        "depot_release" => ("TR", "TR_i"),
        _ => ("L0", "LAG_i"),
    };
    let cl_effects: &[&str] = if occasions {
        &["ETA_CL", "KAPPA_CL"]
    } else {
        &["ETA_CL"]
    };
    let t_effects: &[&str] = if occasions {
        &["ETA_T", "KAPPA_T"]
    } else {
        &["ETA_T"]
    };
    let mut random_effects = vec![
        json!({"id": "IIV", "effects": ["ETA_CL", "ETA_T"], "covariance": diagonal(&[0.09, 0.04])}),
    ];
    if occasions {
        random_effects.push(json!({"id": "IOV", "effects": ["KAPPA_CL", "KAPPA_T"],
            "covariance": diagonal(&[0.04, 0.05]),
            "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                                   "before_first_boundary": "own_occasion"}}}));
    }
    let mut scientific = json!({
        "id": "occasion-moving-windows",
        "parameters": [
            {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
            {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
            {"id": "KA", "value": 0.8, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
            {"id": base, "value": 3.0, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"},
            {"id": "SIGMA_ADD", "value": 0.1, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
        ],
        "random_effects": random_effects,
        "individual_parameters": [
            {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": exp_of("CL", cl_effects)},
            {"id": "V_i", "unit": {"symbol": "L"}, "expression": fixed("V")},
            {"id": "KA_i", "unit": {"symbol": "1/h"}, "expression": fixed("KA")},
            {"id": id, "unit": {"symbol": "h"}, "expression": exp_of(base, t_effects)}
        ],
        "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                       "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
    });
    scientific["components"] = match kind {
        "depot_release" => json!([{"kind": "mammillary_linear", "id": "PK",
            "central_clearance": "CL_i", "central_volume": "V_i", "peripherals": [],
            "dosing": {"mode": "depot", "depots": [{"rate_constant": "KA_i", "dosing": "bolus",
                "release": {"duration": {"source": "individual", "id": "TR_i"}}}]}}]),
        _ => {
            scientific["dose_values"] = json!({"lag": {"source": "individual", "id": "LAG_i"}});
            json!([{"kind": "transit_absorption_linear", "id": "PK",
                "central_clearance": "CL_i", "central_volume": "V_i",
                "absorption": {"model": "transit", "rate": "KA_i", "n": 3.0}}])
        }
    };
    json!({"schema_version": "mantra.model-package/v1alpha5", "scientific_model": scientific,
           "data_bindings": [], "capability_requirements": [], "extensions": {}})
}

/// Extravascular doses at `DOSE_TIMES`, recording their amount, observed at `OBS_TIMES`.
fn extravascular_subject() -> SubjectEvents {
    let mut timeline: Vec<(f64, EventKind)> = Vec::new();
    for time in DOSE_TIMES {
        timeline.push((
            time,
            EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(AMT),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ));
    }
    for time in OBS_TIMES {
        timeline.push((time, EventKind::Observation { value: 1.0 }));
    }
    timeline.sort_by(|a, b| a.0.total_cmp(&b.0));
    let records: Vec<EventRecord> = timeline
        .into_iter()
        .enumerate()
        .map(|(row, (time, event))| record(row, time, event))
        .collect();
    compile_events(&records).unwrap().subjects.remove(0)
}

#[test]
fn a_moving_release_window_and_a_moving_transit_lag_run_under_occasions() {
    let subject = extravascular_subject();
    // A large kappa on the first occasion pushes its window or lag past the next dose.
    let latent = [0.12, 0.2, 0.3, 1.1, -0.25, 0.2, 0.1, -0.3];
    let h = 1e-5;
    for kind in ["depot_release", "transit_lag"] {
        let occasion = plan(&extravascular_document(kind, true));
        let plain = plan(&extravascular_document(kind, false));
        let schedule = schedule(&occasion, &subject);
        let value_at = |x: &[f64]| -> Vec<f64> {
            simulate_subject_occasion_aware(
                &occasion,
                &subject,
                &schedule,
                x,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap()
            .into_iter()
            .map(|p| p.prediction)
            .collect()
        };
        // Equal draws: the single-level kernel at `eta + c`.
        let (c_cl, c_t) = (0.2, -0.3);
        let equal = value_at(&[0.12, 0.2, c_cl, c_t, c_cl, c_t, c_cl, c_t]);
        let single: Vec<f64> = simulate_subject(
            &plain,
            &subject,
            &[0.12 + c_cl, 0.2 + c_t],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect();
        let error = max_relative(&equal, &single);
        assert!(error < 1e-10, "{kind}: equal draws {error:e}");
        // Unequal draws differ, and the gradient matches differences of the value pass.
        assert!(max_relative(&value_at(&latent), &value_at(&equal_draws(&latent))) > 1e-3);
        let pass = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &occasion,
            &subject,
            &schedule,
            &latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for i in 0..latent.len() {
            let mut up = latent;
            let mut down = latent;
            up[i] += h;
            down[i] -= h;
            let (plus, minus) = (value_at(&up), value_at(&down));
            for (r, row) in pass.iter().enumerate() {
                let expected = (plus[r] - minus[r]) / (2.0 * h);
                let got = row.eta_gradient[i];
                assert!(
                    (got - expected).abs() < 1e-6 * (1.0 + expected.abs()),
                    "{kind}: d prediction[{r}]/dx[{i}]: {got} vs {expected}"
                );
            }
        }
    }
}

/// `latent` with every occasion's draws replaced by the first occasion's.
fn equal_draws(latent: &[f64]) -> Vec<f64> {
    let mut x = latent.to_vec();
    for g in 1..3 {
        x[2 + 2 * g] = latent[2];
        x[3 + 2 * g] = latent[3];
    }
    x
}

#[test]
fn a_moving_boundary_over_an_absorption_history_is_refused_by_name() {
    // A complex administration keeps its submodel share as a history; a model lag that carries a
    // dose past the next occasion's start moves the boundary the history is folded at.
    let mut document = extravascular_document("transit_lag", true);
    let scientific = &mut document["scientific_model"];
    scientific["parameters"].as_array_mut().unwrap().push(
        json!({"id": "FA", "value": 0.4, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"}),
    );
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .extend([
            json!({"id": "FA_i", "unit": {"symbol": "1"}, "expression": fixed("FA")}),
            json!({"id": "FD_i", "unit": {"symbol": "1"},
                   "expression": {"op": "subtract", "left": {"op": "constant", "value": 1.0},
                                  "right": fixed("FA")}}),
        ]);
    scientific["components"] = json!([{"kind": "mammillary_linear", "id": "PK",
        "central_clearance": "CL_i", "central_volume": "V_i", "peripherals": [],
        "dosing": {"mode": "complex",
            "depots": [{"rate_constant": "KA_i", "dosing": "bolus", "dose_fraction": "FD_i"}],
            "absorption": {"dose_fraction": "FA_i",
                "model": {"model": "first_order", "amount": {"source": "event"},
                          "rate": {"source": "individual", "id": "KA_i"},
                          "lag": {"source": "literal", "value": 0.0},
                          "bioavailability": {"source": "event"}}}}}]);
    let plan = plan(&document);
    let subject = extravascular_subject();
    let schedule = schedule(&plan, &subject);
    // A short lag stays inside its occasion and runs at every order.
    simulate_subject_occasion_aware_with_second_order_sensitivities(
        &plan,
        &subject,
        &schedule,
        &[0.12, 0.2, 0.3, -1.5, -0.25, -1.5, 0.1, -1.5],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    // The second dose's long lag (`3·exp(1.3) ≈ 11`) lands it in the third occasion while the
    // first dose's share is still absorbing. A value run carries no
    // derivative in the instant and runs; a derivative pass refuses.
    simulate_subject_occasion_aware(
        &plan,
        &subject,
        &schedule,
        &[0.12, 0.2, 0.3, -1.5, -0.25, 1.1, 0.1, -0.3],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let error = simulate_subject_occasion_aware_with_second_order_sensitivities(
        &plan,
        &subject,
        &schedule,
        &[0.12, 0.2, 0.3, -1.5, -0.25, 1.1, 0.1, -0.3],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("absorption history"), "{error}");
    assert!(error.contains("issue #197"), "{error}");
}

#[test]
fn a_generic_ode_spread_dose_runs_under_occasions_and_a_truncated_scope_refuses_its_instant() {
    // A spread is an inflow over a window around the lagged time: with equal occasion draws it is
    // the single-level model's spread at `eta + c`.
    let subject = subject(None);
    let spread = |occasions: bool| {
        let mut document = document("generic_ode", Timing::Lag);
        document["scientific_model"]["dose_values"]["lag_spread"] =
            json!({"width": 0.5, "unit": {"symbol": "h"}});
        if !occasions {
            let scientific = &mut document["scientific_model"];
            scientific["random_effects"].as_array_mut().unwrap().pop();
            for parameter in scientific["individual_parameters"].as_array_mut().unwrap() {
                match parameter["id"].as_str().unwrap() {
                    "CL_i" => parameter["expression"] = exp_of("CL", &["ETA_CL"]),
                    "LAG_i" => parameter["expression"] = exp_of("L0", &["ETA_T"]),
                    _ => {}
                }
            }
        }
        plan(&document)
    };
    let occasion = spread(true);
    let (c_cl, c_t) = (0.2, -0.3);
    let got = values(
        &occasion,
        "generic_ode",
        &subject,
        &[0.12, 0.35, c_cl, c_t, c_cl, c_t, c_cl, c_t],
    );
    let single: Vec<f64> = simulate_subject(
        &spread(false),
        &subject,
        &[0.12 + c_cl, 0.35 + c_t],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .into_iter()
    .map(|p| p.prediction)
    .collect();
    let error = max_relative(&got, &single);
    assert!(error < 1e-6, "spread under occasions: {error:e}");

    // The generic_ode's truncated scope refuses a moving instant by name too.
    let plan = plan(&document("generic_ode", Timing::Lag));
    let schedule = schedule(&plan, &subject);
    let error = evaluate_subject_occasion_aware_block_elimination(
        &plan,
        &subject,
        &schedule,
        None,
        BlockSearchDirection::TruncatedHessian,
        1e-6,
        200,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("issue #197"), "{error}");
}

// Evidence for validation/state_dependent_dosing (MANTRA_STATE_DEPENDENT_TABLE_DIR)
// --------------------------------------------------------------------------------------------

/// Writes, per timing quantity and kernel, the engine's amounts at the records beside the closed
/// form, the landing-occasion control, and the first-order deviation from central differences of
/// the closed form.
#[test]
fn writes_the_occasion_timing_evidence() {
    let Some(directory) = std::env::var("MANTRA_STATE_DEPENDENT_TABLE_DIR")
        .ok()
        .map(std::path::PathBuf::from)
    else {
        return;
    };
    std::fs::create_dir_all(&directory).unwrap();
    let subject = subject(None);
    let latent = latent();
    let h = 1e-5;
    for timing in [Timing::Lag, Timing::Duration] {
        let truth = oracle(&latent, timing, Apply::Nominal);
        let landing = oracle(&latent, timing, Apply::Landing);
        for kernel in OCCASION_KERNELS {
            let plan = plan(&document(kernel, timing));
            let got = values(&plan, kernel, &subject, &latent);
            let pass = simulate_subject_occasion_aware_with_second_order_sensitivities(
                &plan,
                &subject,
                &schedule(&plan, &subject),
                &latent,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            let (mut deviation, mut largest) = (0.0_f64, 0.0_f64);
            for i in 0..latent.len() {
                let (mut up, mut down) = (latent.clone(), latent.clone());
                up[i] += h;
                down[i] -= h;
                let (plus, minus) = (
                    oracle(&up, timing, Apply::Nominal),
                    oracle(&down, timing, Apply::Nominal),
                );
                for (r, row) in pass.iter().enumerate() {
                    let expected = (plus[r] - minus[r]) / (2.0 * h);
                    deviation =
                        deviation.max((row.eta_gradient[i] * scale(kernel) - expected).abs());
                    largest = largest.max(expected.abs());
                }
            }
            let (quantity, label) = match timing {
                Timing::Lag => ("lag", "lag"),
                Timing::Duration => ("duration", "infusion duration"),
            };
            let name = format!("occasion_timing_{quantity}_{kernel}");
            let report = json!({
                "name": name,
                "kernel": format!("`{kernel}`, model {label} under occasions"),
                "tolerance": tolerance(kernel),
                "times": OBS_TIMES, "dose_times": DOSE_TIMES,
                "engine": got, "oracle": truth,
                "control_label": "the landing occasion's parameters", "control": landing,
                "sensitivities": [{"label": "d amount / d (eta, kappa)", "points":
                    pass.len() * latent.len(), "finite_difference_step": h,
                    "max_abs_deviation": deviation, "max_abs_derivative": largest}],
            });
            std::fs::write(
                directory.join(format!("{name}.json")),
                serde_json::to_string_pretty(&report).unwrap() + "\n",
            )
            .unwrap();
        }
    }
}
