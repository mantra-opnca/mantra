//! Issue #99: model-sourced dose values under occasion-level random effects and `iov_lumped`.
//!
//! A dose belongs to the occasion of its *nominal* record, and its magnitude (`amount`,
//! `bioavailability`) is resolved from the pre-dose compartment amounts under that occasion's own
//! parameters. The oracle is a closed form derived by hand for the one-compartment IV-bolus model:
//! with `k_g = CL·exp(eta + kappa_CL_g)/V`,
//!
//! ```text
//!   F_g   = F0·exp(kappa_F_g) / (1 + A_pre/D50)      (event-scoped: reads the pre-dose amount)
//!   AMT_g = AMT·exp(kappa_A_g)                        (an ordinary individual parameter)
//!   A(t_g+) = A_pre + F_g·AMT_g,    A decays with k_g through occasion g
//! ```
//!
//! An implementation that seeds one dose context for the whole subject, caches a group's
//! non-event-scoped amount, lowers the dose statically with its data value, unmasks another
//! `iov_lumped` group's eta, or drops the state-through-`F` derivative fails one of these tests.
use mantra_types::math;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::iov_lumped::{
    simulate_subject_with_iov_lumped,
    simulate_subject_with_iov_lumped_joint_derivatives_through_order,
    simulate_subject_with_iov_lumped_joint_second_order_sensitivities,
    simulate_subject_with_iov_lumped_second_order_sensitivities,
    simulate_subject_with_iov_lumped_sensitivities,
};
use mantra_engine::occasion_execution::{
    conditional_nll_occasion_aware_directional_third_order_contraction,
    conditional_nll_occasion_aware_joint_gradient_hessian, simulate_subject_occasion_aware,
    simulate_subject_occasion_aware_with_joint_sensitivities,
    simulate_subject_occasion_aware_with_second_order_sensitivities,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_engine::{simulate_subject, simulate_subject_with_second_order_sensitivities};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const CL: f64 = 4.0;
const V: f64 = 20.0;
const F0: f64 = 0.9;
const D50: f64 = 30.0;
const AMT: f64 = 100.0;

/// Doses at 0, 8 and 16 open occasions 0, 1 and 2.
const DOSE_TIMES: [f64; 3] = [0.0, 8.0, 16.0];
const OBS_TIMES: [f64; 7] = [1.0, 4.0, 9.0, 12.0, 17.0, 22.0, 30.0];

// --------------------------------------------------------------------------------------------
// Model documents
// --------------------------------------------------------------------------------------------

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn random(id: &str) -> Value {
    json!({"op": "random_effect", "id": id})
}
fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}
fn exp_of(base: &str, effects: &[&str]) -> Value {
    // `add` takes at least two arguments; a single effect is its own sum.
    let exponent = match effects {
        [only] => random(only),
        _ => json!({"op": "add", "args": effects.iter().map(|id| random(id)).collect::<Vec<_>>()}),
    };
    json!({"op": "multiply", "args": [fixed(base), {"op": "exp", "arg": exponent}]})
}
/// `F0·exp(effects) / (1 + amount/D50)` where `amount` is the named compartment's pre-dose amount.
fn saturating_f(effects: &[&str], compartment: &str) -> Value {
    json!({"op": "divide",
        "numerator": exp_of("F0", effects),
        "denominator": {"op": "add", "args": [
            {"op": "constant", "value": 1.0},
            {"op": "divide", "numerator": state(compartment), "denominator": fixed("D50")}]}})
}

fn parameters() -> Value {
    json!([
        {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
        {"id": "F0", "value": F0, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
        {"id": "D50", "value": D50, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
        {"id": "AMT", "value": AMT, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
        {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
    ])
}

fn component(kernel: &str) -> (Value, Value, &'static str) {
    match kernel {
        "analytical" => (
            json!({"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                   "clearance": "CL_i", "volume": "V_i"}),
            json!("central_concentration"),
            "central",
        ),
        _ => (
            json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                   "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                       {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                        "denominator": {"op": "individual", "id": "V_i"}},
                       {"op": "state", "id": "Central"}]}}],
                   "dosing": {"mode": "direct", "dose_compartment": "Central"}}),
            json!({"compartment": {"id": "Central"}}),
            "Central",
        ),
    }
}

/// Which quantities the model sources. `both` is the default: F from the pre-dose amount and the
/// amount from an occasion-dependent individual parameter.
#[derive(Clone, Copy, PartialEq)]
enum Sources {
    Both,
    /// Only bioavailability is model-sourced; the event records its amount.
    FOnly,
}

/// An occasion model: one eta (`ETA_CL`) and three kappas per occasion (`KAPPA_CL`, `KAPPA_F`,
/// `KAPPA_A`). With `occasions == false` the same model without the kappa terms (the twin used to
/// check the kappa-zero limit against the non-occasion path).
fn occasion_document(kernel: &str, sources: Sources, occasions: bool) -> Value {
    let (component, prediction, compartment) = component(kernel);
    let cl_effects: &[&str] = if occasions {
        &["ETA_CL", "KAPPA_CL"]
    } else {
        &["ETA_CL"]
    };
    let f_effects: &[&str] = if occasions { &["KAPPA_F"] } else { &[] };
    let a_effects: &[&str] = if occasions { &["KAPPA_A"] } else { &[] };
    let f_expression = if f_effects.is_empty() {
        json!({"op": "divide", "numerator": fixed("F0"),
               "denominator": {"op": "add", "args": [
                   {"op": "constant", "value": 1.0},
                   {"op": "divide", "numerator": state(compartment), "denominator": fixed("D50")}]}})
    } else {
        saturating_f(f_effects, compartment)
    };
    let amount_expression = if a_effects.is_empty() {
        fixed("AMT")
    } else {
        exp_of("AMT", a_effects)
    };
    let mut random_effects = vec![json!(
        {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]})];
    if occasions {
        random_effects.push(json!(
            {"id": "IOV", "effects": ["KAPPA_CL", "KAPPA_F", "KAPPA_A"],
             "covariance": [[0.04, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.02]],
             "level": {"occasion": {
                 "trigger": {"kind": "dose"},
                 "sharing": {"mode": "independent"},
                 "before_first_boundary": "own_occasion"}}}));
    }
    let mut individual_parameters = vec![
        json!({"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": exp_of("CL", cl_effects)}),
        json!({"id": "V_i", "unit": {"symbol": "L"}, "expression": fixed("V")}),
        json!({"id": "F_i", "unit": {"symbol": "1"}, "expression": f_expression}),
    ];
    let mut dose_values = json!({"bioavailability": {"source": "individual", "id": "F_i"}});
    if sources == Sources::Both {
        individual_parameters.push(
            json!({"id": "AMT_i", "unit": {"symbol": "mg"}, "expression": amount_expression}),
        );
        dose_values["amount"] = json!({"source": "individual", "id": "AMT_i"});
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "occasion-dose-values",
            "parameters": parameters(),
            "random_effects": random_effects,
            "individual_parameters": individual_parameters,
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

fn with_parameter(document: &Value, id: &str, value: f64) -> Value {
    let mut document = document.clone();
    for parameter in document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == id {
            parameter["value"] = json!(value);
        }
    }
    document
}

// --------------------------------------------------------------------------------------------
// Events
// --------------------------------------------------------------------------------------------

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn dose(row: usize, time: f64, amount: Option<f64>) -> EventRecord {
    record(
        row,
        time,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount,
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

fn observe(row: usize, time: f64) -> EventRecord {
    record(
        row,
        time,
        EventKind::Observation {
            value: 1.0 + 0.05 * row as f64,
        },
    )
}

/// Three doses and seven observations; `reset_at` adds a reset record (which wipes every
/// compartment) at that time. `recorded_amount` is what the dose records carry (`None` when the
/// model sources the amount).
fn subject(recorded_amount: Option<f64>, reset_at: Option<f64>) -> SubjectEvents {
    subject_at(&OBS_TIMES, recorded_amount, reset_at)
}

fn subject_at(
    observation_times: &[f64],
    recorded_amount: Option<f64>,
    reset_at: Option<f64>,
) -> SubjectEvents {
    let mut timeline: Vec<(f64, EventKind)> = Vec::new();
    for time in DOSE_TIMES {
        timeline.push((time, dose(0, time, recorded_amount).event));
    }
    for time in observation_times {
        timeline.push((*time, observe(0, *time).event));
    }
    if let Some(time) = reset_at {
        timeline.push((
            time,
            EventKind::Reset {
                compartments: Vec::new(),
            },
        ));
    }
    // Order by time; at equal times a dose precedes an observation so the observation sees it.
    timeline.sort_by(|a, b| a.0.total_cmp(&b.0));
    let records: Vec<EventRecord> = timeline
        .into_iter()
        .enumerate()
        .map(|(row, (time, event))| record(row, time, event))
        .collect();
    compile_events(&records).unwrap().subjects.remove(0)
}

fn schedule(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> SubjectOccasionSchedule {
    build_subject_schedule(&plan.occasion_block.as_ref().unwrap().rule, subject).unwrap()
}

/// `[eta; kappa_CL, kappa_F, kappa_A for each of three occasions]`.
fn latent() -> Vec<f64> {
    vec![
        0.12, // eta
        0.30, -0.35, 0.20, // occasion 0
        -0.25, 0.40, -0.30, // occasion 1
        0.10, -0.20, 0.35, // occasion 2
    ]
}

// --------------------------------------------------------------------------------------------
// Closed-form oracle
// --------------------------------------------------------------------------------------------

/// Which occasion's `kappa_F`/`kappa_A` a dose reads: its own (correct) or occasion 0's for every
/// dose (the stale-context / stale-cache wrong implementations).
#[derive(Clone, Copy, PartialEq)]
enum Reads {
    OwnOccasion,
    StaleF,
    StaleAmount,
    /// Both at once: a single dose context seeded for the first occasion and used throughout.
    StaleBoth,
}

/// One dose as the oracle resolves it: what the closed form read at the dose's nominal time.
struct DoseTrace {
    time: f64,
    occasion: usize,
    kappa_f: f64,
    kappa_a: f64,
    pre_dose_amount: f64,
    bioavailability: f64,
    dose_amount: f64,
}

/// Amounts `A` at `OBS_TIMES` (`recorded_amount` replaces `AMT_g` when the event carries it).
fn oracle_amounts(
    latent: &[f64],
    reset_at: Option<f64>,
    recorded_amount: Option<f64>,
    reads: Reads,
    fixed_f_of_one: bool,
) -> Vec<f64> {
    oracle_trace(
        &OBS_TIMES,
        latent,
        reset_at,
        recorded_amount,
        reads,
        fixed_f_of_one,
    )
    .0
}

fn oracle_trace(
    observation_times: &[f64],
    latent: &[f64],
    reset_at: Option<f64>,
    recorded_amount: Option<f64>,
    reads: Reads,
    fixed_f_of_one: bool,
) -> (Vec<f64>, Vec<DoseTrace>) {
    let eta = latent[0];
    let kappa = |group: usize| &latent[1 + 3 * group..4 + 3 * group];
    #[derive(Clone, Copy)]
    enum Event {
        Dose(usize),
        Reset,
        Observe(usize),
    }
    let mut timeline: Vec<(f64, Event)> = Vec::new();
    for (group, time) in DOSE_TIMES.iter().enumerate() {
        timeline.push((*time, Event::Dose(group)));
    }
    for (index, time) in observation_times.iter().enumerate() {
        timeline.push((*time, Event::Observe(index)));
    }
    if let Some(time) = reset_at {
        timeline.push((time, Event::Reset));
    }
    timeline.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = vec![0.0; observation_times.len()];
    let mut doses = Vec::new();
    let (mut amount, mut now, mut active) = (0.0_f64, 0.0_f64, 0_usize);
    for (time, event) in timeline {
        let k = CL * math::exp(eta + kappa(active)[0]) / V;
        amount *= math::exp(-k * (time - now));
        now = time;
        match event {
            Event::Dose(group) => {
                active = group;
                let stale_f = matches!(reads, Reads::StaleF | Reads::StaleBoth);
                let stale_a = matches!(reads, Reads::StaleAmount | Reads::StaleBoth);
                let kf = if stale_f {
                    kappa(0)[1]
                } else {
                    kappa(group)[1]
                };
                let ka = if stale_a {
                    kappa(0)[2]
                } else {
                    kappa(group)[2]
                };
                let f = if fixed_f_of_one {
                    1.0
                } else {
                    F0 * math::exp(kf) / (1.0 + amount / D50)
                };
                let dose_amount = recorded_amount.unwrap_or(AMT * math::exp(ka));
                doses.push(DoseTrace {
                    time,
                    occasion: group,
                    kappa_f: kf,
                    kappa_a: ka,
                    pre_dose_amount: amount,
                    bioavailability: f,
                    dose_amount,
                });
                amount += f * dose_amount;
            }
            Event::Reset => amount = 0.0,
            Event::Observe(index) => out[index] = amount,
        }
    }
    (out, doses)
}

fn assert_close(actual: &[f64], expected: &[f64], relative: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= relative * (1.0 + e.abs()),
            "{what}[{index}] (t = {}): got {a}, want {e}",
            OBS_TIMES[index]
        );
    }
}

fn max_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn values(plan: &ExecutableModelPlan, subject: &SubjectEvents, latent: &[f64]) -> Vec<f64> {
    simulate_subject_occasion_aware(
        plan,
        subject,
        &schedule(plan, subject),
        latent,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .into_iter()
    .map(|prediction| prediction.prediction)
    .collect()
}

/// Predictions expressed as amounts (the analytical kernel predicts `A / V`).
fn amounts(
    kernel: &str,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    latent: &[f64],
) -> Vec<f64> {
    values(plan, subject, latent)
        .into_iter()
        .map(|value| {
            if kernel == "analytical" {
                value * V
            } else {
                value
            }
        })
        .collect()
}

// --------------------------------------------------------------------------------------------
// Occasion-aware value path
// --------------------------------------------------------------------------------------------

#[test]
fn a_dose_after_a_switch_reads_the_new_occasions_kappa() {
    for (kernel, tolerance) in [("analytical", 1e-11), ("ode", 1e-5)] {
        let plan = plan(&occasion_document(kernel, Sources::Both, true));
        let subject = subject(None, None);
        let latent = latent();
        let actual = amounts(kernel, &plan, &subject, &latent);
        let expected = oracle_amounts(&latent, None, None, Reads::OwnOccasion, false);
        assert_close(&actual, &expected, tolerance, kernel);

        // The oracle must be able to tell the plausible wrong implementations apart: a dose
        // context seeded once for the subject reads occasion 0's kappa_F at every dose, and a
        // per-subject cache of the non-event-scoped amount reuses occasion 0's kappa_A.
        for (stale, what) in [
            (Reads::StaleF, "stale kappa_F"),
            (Reads::StaleAmount, "stale kappa_A"),
        ] {
            let wrong = oracle_amounts(&latent, None, None, stale, false);
            assert!(
                max_gap(&wrong, &expected) > 1e-2 * expected.iter().cloned().fold(0.0, f64::max),
                "{kernel}: the test cannot distinguish {what}"
            );
            assert!(
                max_gap(&actual, &wrong) > 1e-2 * expected.iter().cloned().fold(0.0, f64::max),
                "{kernel}: the engine agrees with {what}"
            );
        }
    }
}

#[test]
fn a_recorded_amount_with_model_sourced_bioavailability_is_not_lowered_with_f_one() {
    // Only F is model-sourced; the event records its amount. Static lowering would apply the
    // recorded amount with F = 1 (silently ignoring the model's F).
    for (kernel, tolerance) in [("analytical", 1e-11), ("ode", 1e-5)] {
        let plan = plan(&occasion_document(kernel, Sources::FOnly, true));
        let subject = subject(Some(AMT), None);
        let latent = latent();
        let actual = amounts(kernel, &plan, &subject, &latent);
        let expected = oracle_amounts(&latent, None, Some(AMT), Reads::OwnOccasion, false);
        assert_close(&actual, &expected, tolerance, kernel);
        let lowered = oracle_amounts(&latent, None, Some(AMT), Reads::OwnOccasion, true);
        assert!(
            max_gap(&actual, &lowered) > 1e-2 * expected.iter().cloned().fold(0.0, f64::max),
            "{kernel}: result equals the F = 1 lowering"
        );
    }
}

#[test]
fn a_reset_inside_an_occasion_restarts_the_state_the_next_dose_reads() {
    // The reset at t = 10 (occasion 1) wipes the amount, so the dose at 16 reads A_pre = 0 and
    // F = F0·exp(kappa_F_2): the baseline and the dose context must both follow the active group.
    for (kernel, tolerance) in [("analytical", 1e-11), ("ode", 1e-5)] {
        let plan = plan(&occasion_document(kernel, Sources::Both, true));
        let subject = subject(None, Some(10.0));
        let latent = latent();
        let actual = amounts(kernel, &plan, &subject, &latent);
        let expected = oracle_amounts(&latent, Some(10.0), None, Reads::OwnOccasion, false);
        assert_close(&actual, &expected, tolerance, kernel);
        let without = oracle_amounts(&latent, None, None, Reads::OwnOccasion, false);
        assert!(max_gap(&expected, &without) > 1.0, "the reset must matter");
    }
}

#[test]
fn analytical_and_generic_ode_kernels_agree_under_occasions() {
    let analytical = plan(&occasion_document("analytical", Sources::Both, true));
    let ode = plan(&occasion_document("ode", Sources::Both, true));
    let subject = subject(None, None);
    let latent = latent();
    let solver = GenericOdeSolverPolicy::default();
    let a = simulate_subject_occasion_aware_with_second_order_sensitivities(
        &analytical,
        &subject,
        &schedule(&analytical, &subject),
        &latent,
        solver,
    )
    .unwrap();
    let o = simulate_subject_occasion_aware_with_second_order_sensitivities(
        &ode,
        &subject,
        &schedule(&ode, &subject),
        &latent,
        solver,
    )
    .unwrap();
    assert_eq!(a.len(), o.len());
    for (index, (a, o)) in a.iter().zip(&o).enumerate() {
        let scale = 1.0 / V;
        assert!(
            (a.prediction.prediction - o.prediction.prediction * scale).abs()
                < 1e-5 * (1.0 + a.prediction.prediction.abs()),
            "value[{index}]"
        );
        for i in 0..latent.len() {
            let (ga, go) = (a.eta_gradient[i], o.eta_gradient[i] * scale);
            assert!(
                (ga - go).abs() < 1e-4 * (1.0 + ga.abs()),
                "gradient[{index}][{i}]: {ga} vs {go}"
            );
            for j in 0..latent.len() {
                let (ha, ho) = (a.eta_hessian[i][j], o.eta_hessian[i][j] * scale);
                assert!(
                    (ha - ho).abs() < 1e-3 * (1.0 + ha.abs()),
                    "hessian[{index}][{i}][{j}]: {ha} vs {ho}"
                );
            }
        }
    }
}

// --------------------------------------------------------------------------------------------
// Occasion-aware derivatives
// --------------------------------------------------------------------------------------------

fn central(f: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64], i: usize, h: f64) -> Vec<f64> {
    let (mut up, mut down) = (x.to_vec(), x.to_vec());
    up[i] += h;
    down[i] -= h;
    f(&up)
        .into_iter()
        .zip(f(&down))
        .map(|(u, d)| (u - d) / (2.0 * h))
        .collect()
}

#[test]
fn second_order_sensitivities_match_finite_differences_in_every_latent_coordinate() {
    for (kernel, h, gradient_tolerance, hessian_tolerance) in
        [("analytical", 1e-6, 1e-6, 1e-4), ("ode", 1e-4, 2e-3, 5e-2)]
    {
        let plan = plan(&occasion_document(kernel, Sources::Both, true));
        let subject = subject(None, None);
        let schedule = schedule(&plan, &subject);
        let latent = latent();
        let solver = GenericOdeSolverPolicy::default();
        let pass = |x: &[f64]| {
            simulate_subject_occasion_aware_with_second_order_sensitivities(
                &plan, &subject, &schedule, x, solver,
            )
            .unwrap()
        };
        let base = pass(&latent);
        let value_path = |x: &[f64]| values(&plan, &subject, x);
        for i in 0..latent.len() {
            let fd = central(&value_path, &latent, i, h);
            for (record, expected) in fd.iter().enumerate() {
                let got = base[record].eta_gradient[i];
                assert!(
                    (got - expected).abs() < gradient_tolerance * (1.0 + expected.abs()),
                    "{kernel}: d prediction[{record}]/d latent[{i}]: got {got}, finite difference {expected}"
                );
            }
        }
        // The Hessian is the finite difference of the gradient.
        let gradient_path =
            |x: &[f64]| -> Vec<f64> { pass(x).into_iter().flat_map(|r| r.eta_gradient).collect() };
        let width = latent.len();
        for j in 0..width {
            let fd = central(
                &gradient_path,
                &latent,
                j,
                if kernel == "ode" { 1e-3 } else { 1e-5 },
            );
            for (record, row) in base.iter().enumerate() {
                for i in 0..width {
                    let expected = fd[record * width + i];
                    let got = row.eta_hessian[i][j];
                    assert!(
                        (got - expected).abs() < hessian_tolerance * (1.0 + expected.abs()),
                        "{kernel}: d2 prediction[{record}]/d latent[{i}]d latent[{j}]: got {got}, fd {expected}"
                    );
                }
            }
        }
        // Each occasion's kappas are live: a state-dependent F must respond to its own kappa_F.
        let kappa_f_of_occasion_1 = 1 + 3 + 1;
        assert!(
            base.iter()
                .any(|r| r.eta_gradient[kappa_f_of_occasion_1].abs() > 1e-3),
            "{kernel}: kappa_F of occasion 1 has no effect"
        );
    }
}

#[test]
fn fixed_effect_sensitivities_flow_through_the_state_dependent_dose() {
    let document = occasion_document("analytical", Sources::Both, true);
    let plan = plan(&document);
    let subject = subject(None, None);
    let schedule = schedule(&plan, &subject);
    let latent = latent();
    let solver = GenericOdeSolverPolicy::default();
    let joint = simulate_subject_occasion_aware_with_joint_sensitivities(
        &plan, &subject, &schedule, &latent, solver,
    )
    .unwrap();
    for id in ["CL", "F0", "D50", "AMT", "V"] {
        let index = plan
            .fixed_parameter_ids
            .iter()
            .position(|parameter| parameter.0 == id)
            .unwrap_or_else(|| panic!("{id} is not an estimated fixed effect"));
        let value = plan
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value;
        let run = |scale: f64| {
            let shifted = compile(&with_parameter(&document, id, value * scale)).unwrap();
            values(&shifted, &subject, &latent)
        };
        let h: f64 = 1e-6;
        let (up, down) = (run(math::exp(h)), run(math::exp(-h)));
        for (record, row) in joint.iter().enumerate() {
            let fd = (up[record] - down[record]) / (2.0 * h);
            let got = row.fixed_log_gradient[index];
            assert!(
                (got - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "d prediction[{record}]/d log {id}: got {got}, finite difference {fd}"
            );
        }
    }
    assert_eq!(joint.len(), OBS_TIMES.len());

    // The joint carrier seeds the dose context in the `[fixed_log; eta; kappa...]` coordinate and
    // embeds it like the individual parameters; its latent block must still be exact.
    let value_path = |x: &[f64]| values(&plan, &subject, x);
    for i in 0..latent.len() {
        let fd = central(&value_path, &latent, i, 1e-6);
        for (record, row) in joint.iter().enumerate() {
            assert!(
                (row.latent_gradient[i] - fd[record]).abs() < 1e-6 * (1.0 + fd[record].abs()),
                "joint carrier d prediction[{record}]/d latent[{i}]: got {}, finite difference {}",
                row.latent_gradient[i],
                fd[record]
            );
        }
    }
}

#[test]
fn directional_third_order_contraction_matches_a_finite_difference_of_the_hessian() {
    let plan = plan(&occasion_document("analytical", Sources::Both, true));
    let subject = subject(None, None);
    let schedule = schedule(&plan, &subject);
    let latent = latent();
    let solver = GenericOdeSolverPolicy::default();
    let p = plan.fixed_parameter_ids.len();
    let s = plan.residual_parameter_ids().len();
    let n = latent.len();
    let direction: Vec<f64> = (0..n).map(|i| 0.3 + 0.1 * i as f64).collect();
    let contraction = conditional_nll_occasion_aware_directional_third_order_contraction(
        &plan,
        &subject,
        &schedule,
        &latent,
        &vec![0.0; p + s],
        &direction,
    )
    .unwrap();
    let hessian = |x: &[f64]| {
        conditional_nll_occasion_aware_joint_gradient_hessian(&plan, &subject, &schedule, x, solver)
            .unwrap()
            .2
    };
    let h = 1e-5;
    let shifted = |sign: f64| -> Vec<f64> {
        latent
            .iter()
            .zip(&direction)
            .map(|(x, d)| x + sign * h * d)
            .collect()
    };
    let (up, down) = (hessian(&shifted(1.0)), hessian(&shifted(-1.0)));
    for a in 0..n {
        for b in 0..n {
            let fd = (up[p + s + a][p + s + b] - down[p + s + a][p + s + b]) / (2.0 * h);
            assert!(
                (contraction[a][b] - fd).abs() < 1e-4 * (1.0 + fd.abs()),
                "D_w H[{a}][{b}]: got {}, finite difference {fd}",
                contraction[a][b]
            );
        }
    }
    // The generic_ode kernel stays an explicit rejection of this primitive (issue #193).
    let ode = self::plan(&occasion_document("ode", Sources::Both, true));
    let error = conditional_nll_occasion_aware_directional_third_order_contraction(
        &ode,
        &subject,
        &self::schedule(&ode, &subject),
        &latent,
        &vec![0.0; p + s],
        &direction,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("generic_ode") || error.contains("analytical"),
        "{error}"
    );
}

#[test]
fn kappa_zero_reproduces_the_non_occasion_path() {
    // With every kappa at zero the occasion-aware path must equal the plain path of the twin model
    // that has no kappa terms at all.
    for (kernel, tolerance) in [("analytical", 1e-12), ("ode", 1e-6)] {
        let occasion = plan(&occasion_document(kernel, Sources::Both, true));
        let twin = plan(&occasion_document(kernel, Sources::Both, false));
        let subject = subject(None, None);
        let schedule = schedule(&occasion, &subject);
        let mut latent = latent();
        for kappa in latent.iter_mut().skip(1) {
            *kappa = 0.0;
        }
        let solver = GenericOdeSolverPolicy::default();
        let eta = [latent[0]];
        let plain = simulate_subject(&twin, &subject, &eta, solver).unwrap();
        let with_occasions =
            simulate_subject_occasion_aware(&occasion, &subject, &schedule, &latent, solver)
                .unwrap();
        for (a, b) in with_occasions.iter().zip(&plain) {
            assert!(
                (a.prediction - b.prediction).abs() < tolerance * (1.0 + b.prediction.abs()),
                "{kernel}: occasion {} vs plain {}",
                a.prediction,
                b.prediction
            );
        }
        let plain_second =
            simulate_subject_with_second_order_sensitivities(&twin, &subject, &eta, solver)
                .unwrap();
        let occasion_second = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &occasion, &subject, &schedule, &latent, solver,
        )
        .unwrap();
        for (a, b) in occasion_second.iter().zip(&plain_second) {
            // The eta coordinate is index 0 in both; the plain path has no kappa coordinates.
            assert!(
                (a.eta_gradient[0] - b.eta_gradient[0]).abs()
                    < 100.0 * tolerance * (1.0 + b.eta_gradient[0].abs()),
                "{kernel}: d/d eta {} vs {}",
                a.eta_gradient[0],
                b.eta_gradient[0]
            );
        }
    }
}

// --------------------------------------------------------------------------------------------
// iov_lumped
// --------------------------------------------------------------------------------------------

/// `F_i` and `CL_i` each take the sum of three occasion-group etas; the `iov_lumped` masking
/// selects the active group's own eta (a summed expression is the documented shape).
fn iov_document(sources: Sources) -> Value {
    let mut document = occasion_document("analytical", sources, false);
    let scientific = &mut document["scientific_model"];
    scientific["random_effects"] = json!([
        {"id": "IIV",
         "effects": ["ETA_CL", "ETA_CL_1", "ETA_CL_2", "ETA_CL_3",
                     "ETA_F_1", "ETA_F_2", "ETA_F_3"],
         "covariance": diagonal(&[0.09, 0.03, 0.03, 0.03, 0.04, 0.04, 0.04])}
    ]);
    let rule = json!({"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                      "before_first_boundary": "own_occasion"});
    scientific["iov_lumped"] = json!([
        {"id": "CL_IOV", "parameter": "CL_i", "rule": rule, "max_groups": 3,
         "group_etas": ["ETA_CL_1", "ETA_CL_2", "ETA_CL_3"]},
        {"id": "F_IOV", "parameter": "F_i", "rule": rule, "max_groups": 3,
         "group_etas": ["ETA_F_1", "ETA_F_2", "ETA_F_3"]}
    ]);
    let individuals = scientific["individual_parameters"].as_array_mut().unwrap();
    for parameter in individuals.iter_mut() {
        match parameter["id"].as_str().unwrap() {
            "CL_i" => {
                parameter["expression"] =
                    exp_of("CL", &["ETA_CL", "ETA_CL_1", "ETA_CL_2", "ETA_CL_3"]);
            }
            "F_i" => {
                parameter["expression"] =
                    saturating_f(&["ETA_F_1", "ETA_F_2", "ETA_F_3"], "central");
            }
            _ => {}
        }
    }
    document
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

/// `[ETA_CL, ETA_CL_1..3, ETA_F_1..3]`.
fn iov_eta() -> Vec<f64> {
    vec![0.12, 0.30, -0.25, 0.10, -0.35, 0.40, -0.20]
}

/// The lumped-IOV oracle: occasion `g` sees `eta_CL + eta_CL_g` and `eta_F_g` only.
fn iov_oracle(eta: &[f64], recorded_amount: Option<f64>) -> Vec<f64> {
    let mut latent = vec![eta[0]];
    for group in 0..3 {
        latent.extend([eta[1 + group], eta[4 + group], 0.0]);
    }
    oracle_amounts(&latent, None, recorded_amount, Reads::OwnOccasion, false)
}

#[test]
fn iov_lumped_dose_reads_only_its_own_groups_eta() {
    let document = iov_document(Sources::FOnly);
    let plan = compile(&document).unwrap_or_else(|error| panic!("{error}"));
    let subject = subject(Some(AMT), None);
    let eta = iov_eta();
    let actual: Vec<f64> = simulate_subject_with_iov_lumped(&plan, &subject, &eta)
        .unwrap()
        .into_iter()
        .map(|p| p.prediction * V)
        .collect();
    let expected = iov_oracle(&eta, Some(AMT));
    assert_close(&actual, &expected, 1e-11, "iov_lumped value");

    // Unmasked etas would let a later group's eta_F move an earlier dose. Perturbing group 3's
    // eta_F must leave every prediction before occasion 2 begins (t = 16) bit-identical.
    let mut perturbed = eta.clone();
    perturbed[4 + 2] += 0.5;
    let moved: Vec<f64> = simulate_subject_with_iov_lumped(&plan, &subject, &perturbed)
        .unwrap()
        .into_iter()
        .map(|p| p.prediction * V)
        .collect();
    for (index, time) in OBS_TIMES.iter().enumerate() {
        if *time < DOSE_TIMES[2] {
            assert_eq!(
                moved[index].to_bits(),
                actual[index].to_bits(),
                "t = {time}"
            );
        } else {
            assert!((moved[index] - actual[index]).abs() > 1e-3, "t = {time}");
        }
    }
}

#[test]
fn iov_lumped_derivatives_agree_across_entry_points_and_with_finite_differences() {
    let document = iov_document(Sources::FOnly);
    let plan = compile(&document).unwrap();
    let subject = subject(Some(AMT), None);
    let eta = iov_eta();
    let value_path = |x: &[f64]| -> Vec<f64> {
        simulate_subject_with_iov_lumped(&plan, &subject, x)
            .unwrap()
            .into_iter()
            .map(|p| p.prediction)
            .collect()
    };
    let second =
        simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &eta).unwrap();
    let joint =
        simulate_subject_with_iov_lumped_joint_second_order_sensitivities(&plan, &subject, &eta)
            .unwrap();
    let first = simulate_subject_with_iov_lumped_sensitivities(&plan, &subject, &eta).unwrap();
    let p = plan.fixed_parameter_ids.len();
    let higher = simulate_subject_with_iov_lumped_joint_derivatives_through_order(
        &plan,
        &subject,
        &eta,
        3,
        GradingPolicy::Dense,
        None,
    )
    .unwrap();
    for i in 0..eta.len() {
        let fd = central(&value_path, &eta, i, 1e-6);
        for record in 0..fd.len() {
            let expectations = [
                ("second order", second[record].eta_gradient[i]),
                ("joint second order", joint[record].gradient[p + i]),
                ("first order", first[record].eta_derivatives[i]),
                ("higher order", higher[record].dual.d1[p + i]),
            ];
            for (entry, got) in expectations {
                assert!(
                    (got - fd[record]).abs() < 1e-6 * (1.0 + fd[record].abs()),
                    "{entry}: d prediction[{record}]/d eta[{i}]: got {got}, finite difference {}",
                    fd[record]
                );
            }
        }
    }
    // A group's eta_F acts only through its own occasion's dose and later carried state.
    let eta_f_3 = 4 + 2;
    for (record, time) in OBS_TIMES.iter().enumerate() {
        if *time < DOSE_TIMES[2] {
            assert_eq!(second[record].eta_gradient[eta_f_3], 0.0, "t = {time}");
        }
    }
    assert!(second
        .iter()
        .zip(OBS_TIMES)
        .any(|(r, time)| time >= DOSE_TIMES[2] && r.eta_gradient[eta_f_3].abs() > 1e-3));

    // Fixed-effect block of the joint carrier against finite differences of the log parameter.
    for id in ["F0", "D50", "CL"] {
        let index = plan
            .fixed_parameter_ids
            .iter()
            .position(|x| x.0 == id)
            .unwrap();
        let value = plan
            .model
            .parameters
            .iter()
            .find(|x| x.id.0 == id)
            .unwrap()
            .value;
        let run = |scale: f64| -> Vec<f64> {
            let shifted = compile(&with_parameter(&document, id, value * scale)).unwrap();
            simulate_subject_with_iov_lumped(&shifted, &subject, &eta)
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect()
        };
        let h: f64 = 1e-6;
        let (up, down) = (run(math::exp(h)), run(math::exp(-h)));
        for record in 0..up.len() {
            let fd = (up[record] - down[record]) / (2.0 * h);
            assert!(
                (joint[record].gradient[index] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "d prediction[{record}]/d log {id}"
            );
        }
    }
}

#[test]
fn iov_lumped_amount_sourced_from_the_group_eta_differs_per_occasion() {
    // The amount is an ordinary individual parameter of the active group's eta (not event-scoped):
    // a cache that reuses group 1's value for every dose fails the closed form.
    let mut document = iov_document(Sources::Both);
    let scientific = &mut document["scientific_model"];
    let individuals = scientific["individual_parameters"].as_array_mut().unwrap();
    for parameter in individuals.iter_mut() {
        if parameter["id"] == "AMT_i" {
            parameter["expression"] = exp_of("AMT", &["ETA_A_1", "ETA_A_2", "ETA_A_3"]);
        }
    }
    scientific["random_effects"][0]["effects"]
        .as_array_mut()
        .unwrap()
        .extend([json!("ETA_A_1"), json!("ETA_A_2"), json!("ETA_A_3")]);
    scientific["random_effects"][0]["covariance"] =
        diagonal(&[0.09, 0.03, 0.03, 0.03, 0.04, 0.04, 0.04, 0.02, 0.02, 0.02]);
    let rule = json!({"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                      "before_first_boundary": "own_occasion"});
    scientific["iov_lumped"].as_array_mut().unwrap().push(json!(
        {"id": "A_IOV", "parameter": "AMT_i", "rule": rule, "max_groups": 3,
         "group_etas": ["ETA_A_1", "ETA_A_2", "ETA_A_3"]}));
    let plan = compile(&document).unwrap();
    let subject = subject(None, None);
    let mut eta = iov_eta();
    eta.extend([0.35, -0.30, 0.20]);
    let actual: Vec<f64> = simulate_subject_with_iov_lumped(&plan, &subject, &eta)
        .unwrap()
        .into_iter()
        .map(|p| p.prediction * V)
        .collect();
    let mut latent = vec![eta[0]];
    for group in 0..3 {
        latent.extend([eta[1 + group], eta[4 + group], eta[7 + group]]);
    }
    let expected = oracle_amounts(&latent, None, None, Reads::OwnOccasion, false);
    assert_close(&actual, &expected, 1e-11, "iov_lumped amount");
    let stale = oracle_amounts(&latent, None, None, Reads::StaleAmount, false);
    assert!(
        max_gap(&actual, &stale) > 1.0,
        "the engine reused occasion 1's amount"
    );
}

// --------------------------------------------------------------------------------------------
// Explicit rejections
// --------------------------------------------------------------------------------------------

#[test]
fn model_sourced_timing_stays_rejected_with_occasion_effects() {
    for (slot, source) in [
        ("lag", json!({"source": "literal", "value": 0.5})),
        ("rate", json!({"source": "literal", "value": 10.0})),
        ("duration", json!({"source": "literal", "value": 1.0})),
        ("lag", json!({"source": "individual", "id": "LAG_i"})),
    ] {
        for document in [
            occasion_document("analytical", Sources::Both, true),
            iov_document(Sources::Both),
        ] {
            let mut document = document;
            // A lag sourced from an individual parameter needs a parameter in a unit of time.
            document["scientific_model"]["individual_parameters"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id": "LAG_i", "unit": {"symbol": "h"},
                             "expression": {"op": "constant", "value": 0.5}}));
            document["scientific_model"]["dose_values"][slot] = source.clone();
            let error = compile(&document).unwrap_err();
            assert!(
                error.contains(&format!("dose_values.{slot}")),
                "dose_values.{slot}: {error}"
            );
            assert!(
                error.contains("occasion-level random effects") || error.contains("iov_lumped"),
                "{error}"
            );
        }
    }
}

#[test]
fn iov_lumped_dose_values_are_limited_to_the_one_compartment_kernel() {
    let mut document = iov_document(Sources::FOnly);
    let (ode, prediction, _) = component("ode");
    document["scientific_model"]["components"] = json!([ode]);
    document["scientific_model"]["endpoints"][0]["prediction"] = prediction;
    // The state reference now names the ODE compartment.
    for parameter in document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if parameter["id"] == "F_i" {
            parameter["expression"] = saturating_f(&["ETA_F_1", "ETA_F_2", "ETA_F_3"], "Central");
        }
    }
    let error = compile(&document).unwrap_err();
    assert!(
        error.contains("iov_lumped") && error.contains("one_compartment_linear"),
        "{error}"
    );
}

#[test]
fn a_model_sourced_amount_with_a_recorded_rate_but_no_duration_is_rejected() {
    // The infusion would stop at amount/rate, a model-dependent time the occasion loops (fixed
    // data times) cannot represent.
    let mut document = occasion_document("analytical", Sources::Both, true);
    document["scientific_model"]["components"][0]["administration"] = json!("infusion");
    let plan = plan(&document);
    let records: Vec<EventRecord> = vec![
        record(
            0,
            0.0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: None,
                rate: Some(20.0),
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ),
        observe(1, 1.0),
    ];
    // `compile_events` already refuses a dose that records only a rate while omitting its amount,
    // so this is reachable only by a caller that builds the subject directly; the loop must still
    // refuse rather than stop the infusion at a model-dependent time it cannot represent.
    let subject = SubjectEvents {
        subject: SubjectId("s1".into()),
        events: records,
    };
    let error = simulate_subject_occasion_aware(
        &plan,
        &subject,
        &schedule(&plan, &subject),
        // One occasion: `[eta; kappa_CL, kappa_F, kappa_A]`.
        &latent()[..4],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("model-dependent time"), "{error}");
}

// --------------------------------------------------------------------------------------------
// Evidence for validation/state_dependent_dosing (MANTRA_STATE_DEPENDENT_TABLE_DIR)
// --------------------------------------------------------------------------------------------

fn evidence_dir() -> Option<std::path::PathBuf> {
    std::env::var("MANTRA_STATE_DEPENDENT_TABLE_DIR")
        .ok()
        .map(std::path::PathBuf::from)
}

/// Observation times that never coincide with a dose time: 0.1, 0.35, ... 23.85.
fn dense_grid() -> Vec<f64> {
    (0..96).map(|k| 0.1 + 0.25 * k as f64).collect()
}

fn deviation(
    label: &str,
    step: f64,
    automatic: &[Vec<f64>],
    finite_difference: &[Vec<f64>],
) -> Value {
    let (mut max_abs, mut scale) = (0.0_f64, 0.0_f64);
    for (a, f) in automatic.iter().zip(finite_difference) {
        for (x, y) in a.iter().zip(f) {
            max_abs = max_abs.max((x - y).abs());
            scale = scale.max(y.abs());
        }
    }
    json!({"label": label, "max_abs_deviation": max_abs, "max_abs_derivative": scale,
           "finite_difference_step": step, "points": automatic.len() * automatic[0].len()})
}

#[allow(clippy::too_many_arguments)]
fn write_report(
    name: &str,
    kernel: &str,
    description: &str,
    tolerance: f64,
    times: &[f64],
    actual: &[f64],
    expected: &[f64],
    sensitivities: Vec<Value>,
    doses: &[DoseTrace],
    control: (&str, Vec<f64>),
) {
    let Some(directory) = evidence_dir() else {
        return;
    };
    let resolved: Vec<Value> = doses
        .iter()
        .map(|d| {
            json!({"time": d.time, "occasion": d.occasion + 1, "kappa_f": d.kappa_f,
                   "kappa_a": d.kappa_a, "pre_dose_amount_mg": d.pre_dose_amount,
                   "bioavailability": d.bioavailability, "dose_amount_mg": d.dose_amount,
                   "absorbed_amount_mg": d.bioavailability * d.dose_amount})
        })
        .collect();
    let report = json!({
        "name": name, "kernel": kernel, "description": description, "tolerance": tolerance,
        "dose_times": DOSE_TIMES, "times": times, "engine": actual, "oracle": expected,
        "sensitivities": sensitivities, "resolved_doses": resolved,
        "control_label": control.0, "control": control.1,
    });
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join(format!("{name}.json")),
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
}

#[test]
fn write_occasion_evidence_reports() {
    if evidence_dir().is_none() {
        return;
    }
    let times = dense_grid();
    let latent = latent();
    let control_label =
        "one dose context for the whole subject (occasion 1's kappa_F and kappa_A at every dose)";

    // Occasion-level effects, both kernels.
    for (name, kernel, description, kind, tolerance, step, scale) in [
        (
            "occasion_one_compartment",
            "one_compartment_linear, occasion-level effects",
            "F reads the pre-dose amount and the amount reads kappa_A, under each dose's own occasion",
            "analytical",
            1e-8,
            1e-6,
            1.0 / V,
        ),
        (
            "occasion_generic_ode",
            "generic_ode, occasion-level effects (diffsol BDF)",
            "the same model as amounts through the ODE kernel",
            "ode",
            1e-5,
            1e-4,
            1.0,
        ),
    ] {
        let plan = plan(&occasion_document(kind, Sources::Both, true));
        let subject = subject_at(&times, None, None);
        let schedule = schedule(&plan, &subject);
        let solver = GenericOdeSolverPolicy::default();
        let actual = values(&plan, &subject, &latent);
        let (oracle, doses) = oracle_trace(&times, &latent, None, None, Reads::OwnOccasion, false);
        let expected: Vec<f64> = oracle.iter().map(|a| a * scale).collect();
        let stale = oracle_trace(&times, &latent, None, None, Reads::StaleBoth, false).0;
        let pass = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &plan, &subject, &schedule, &latent, solver,
        )
        .unwrap();
        let value_path = |x: &[f64]| values(&plan, &subject, x);
        let coordinates = [
            ("d prediction / d eta_CL", 0),
            ("d prediction / d kappa_CL (occasion 1)", 1),
            ("d prediction / d kappa_F (occasion 2)", 5),
            ("d prediction / d kappa_A (occasion 2)", 6),
            ("d prediction / d kappa_F (occasion 3)", 8),
        ];
        let sensitivities = coordinates
            .iter()
            .map(|(label, index)| {
                let automatic = vec![pass.iter().map(|r| r.eta_gradient[*index]).collect::<Vec<_>>()];
                let fd = vec![central(&value_path, &latent, *index, step)];
                deviation(label, step, &automatic, &fd)
            })
            .collect();
        write_report(
            name,
            kernel,
            description,
            tolerance,
            &times,
            &actual,
            &expected,
            sensitivities,
            &doses,
            (control_label, stale.iter().map(|a| a * scale).collect()),
        );
    }

    // iov_lumped: the active group's eta_F (and only it) reaches each dose.
    let plan = compile(&iov_document(Sources::FOnly)).unwrap();
    let subject = subject_at(&times, Some(AMT), None);
    let eta = iov_eta();
    let actual: Vec<f64> = simulate_subject_with_iov_lumped(&plan, &subject, &eta)
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect();
    let mut occasion_latent = vec![eta[0]];
    for group in 0..3 {
        occasion_latent.extend([eta[1 + group], eta[4 + group], 0.0]);
    }
    let (oracle, doses) = oracle_trace(
        &times,
        &occasion_latent,
        None,
        Some(AMT),
        Reads::OwnOccasion,
        false,
    );
    let expected: Vec<f64> = oracle.iter().map(|a| a / V).collect();
    let stale = oracle_trace(
        &times,
        &occasion_latent,
        None,
        Some(AMT),
        Reads::StaleF,
        false,
    )
    .0;
    let second =
        simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &eta).unwrap();
    let value_path = |x: &[f64]| -> Vec<f64> {
        simulate_subject_with_iov_lumped(&plan, &subject, x)
            .unwrap()
            .into_iter()
            .map(|p| p.prediction)
            .collect()
    };
    let sensitivities = [
        ("d prediction / d eta_F (occasion 1)", 4),
        ("d prediction / d eta_F (occasion 2)", 5),
        ("d prediction / d eta_F (occasion 3)", 6),
    ]
    .iter()
    .map(|(label, index)| {
        let automatic = vec![second
            .iter()
            .map(|r| r.eta_gradient[*index])
            .collect::<Vec<_>>()];
        let fd = vec![central(&value_path, &eta, *index, 1e-6)];
        deviation(label, 1e-6, &automatic, &fd)
    })
    .collect();
    write_report(
        "iov_lumped",
        "one_compartment_linear, iov_lumped",
        "each dose resolves F from the pre-dose amount and its own group's masked eta",
        1e-8,
        &times,
        &actual,
        &expected,
        sensitivities,
        &doses,
        (
            "occasion 1's eta_F used for every dose",
            stale.iter().map(|a| a / V).collect(),
        ),
    );
}
