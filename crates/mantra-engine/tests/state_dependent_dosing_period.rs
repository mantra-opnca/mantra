//! Issue #197: model-sourced dose values under a period-level random-effect block.
//!
//! A dose belongs to the (occasion, period) pair of its *nominal* record, and its magnitude is
//! resolved from the pre-dose amounts under that pair's own parameters, period effects included.
//! Before issue #197 the dose contexts were keyed by occasion group alone and every period-level
//! plan with `dose_values` was refused.
//!
//! The oracle is a closed form derived by hand for a one-compartment IV-bolus model. Four doses at
//! `0, 6, 12, 18` open four periods; every second dose opens an occasion (two occasions). With
//! `k = CL·exp(eta + kappa_g + rho_CL_p)/V`,
//!
//! ```text
//!   F_p   = F0·exp(rho_F_p) / (1 + A_pre/D50)     (event-scoped: reads the pre-dose amount)
//!   AMT_p = AMT·exp(rho_A_p)                       (an ordinary individual parameter)
//!   A(t_p+) = A_pre + F_p·AMT_p,    A decays with k through period p
//! ```
//!
//! An implementation that keys a dose's context by occasion alone (the first period of the
//! occasion, or any one period) reads the wrong `rho_F`/`rho_A` for the second dose of each
//! occasion and fails these tests.
use mantra_types::math;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::occasion_execution::{
    simulate_subject_occasion_aware_with_period,
    simulate_subject_occasion_aware_with_second_order_sensitivities_and_period,
};
use mantra_engine::occasions::{
    build_subject_period_schedule, build_subject_schedule, SubjectOccasionSchedule,
    SubjectPeriodSchedule,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const CL: f64 = 4.0;
const V: f64 = 20.0;
const F0: f64 = 0.9;
const D50: f64 = 30.0;
const AMT: f64 = 100.0;

const DOSE_TIMES: [f64; 4] = [0.0, 6.0, 12.0, 18.0];
const OBS_TIMES: [f64; 8] = [1.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 26.0];

/// The kernels the period loops run on: the one-compartment analytical loop
/// (`occasion_execution`), the closed-form drive (`occasion_kernel_loops`, here the matrix
/// exponential) and the `generic_ode` occasion loop.
const KERNELS: [&str; 3] = ["analytical", "matrix_exponential", "generic_ode"];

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

fn rule(every_nth: Option<u32>) -> Value {
    let mut trigger = json!({"kind": "dose"});
    if let Some(n) = every_nth {
        trigger["every_nth"] = json!(n);
    }
    json!({"trigger": trigger, "sharing": {"mode": "independent"},
           "before_first_boundary": "own_occasion"})
}

fn document(kernel: &str) -> Value {
    let (component, prediction, compartment) = match kernel {
        "analytical" => (
            json!({"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                   "clearance": "CL_i", "volume": "V_i"}),
            json!("central_concentration"),
            "central",
        ),
        "matrix_exponential" => (
            json!({"kind": "matrix_exponential", "id": "PK", "compartments": ["Central"],
                   "transfers": [],
                   "eliminations": [{"compartment": "Central", "rate": "K_i"}],
                   "dose_compartment": "Central"}),
            json!({"compartment": {"id": "Central"}}),
            "Central",
        ),
        _ => (
            json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                   "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                       {"op": "individual", "id": "K_i"}, {"op": "state", "id": "Central"}]}}],
                   "dosing": {"mode": "direct", "dose_compartment": "Central"}}),
            json!({"compartment": {"id": "Central"}}),
            "Central",
        ),
    };
    let f_expression = json!({"op": "divide",
        "numerator": exp_of("F0", &["RHO_F"]),
        "denominator": {"op": "add", "args": [
            {"op": "constant", "value": 1.0},
            {"op": "divide", "numerator": {"op": "state", "id": compartment},
             "denominator": fixed("D50")}]}});
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "period-dose-values",
            "parameters": [
                {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "F0", "value": F0, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "D50", "value": D50, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "AMT", "value": AMT, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                 "level": {"occasion": rule(Some(2))}},
                {"id": "IPV", "effects": ["RHO_CL", "RHO_F", "RHO_A"],
                 "covariance": [[0.03, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.02]],
                 "level": {"period": rule(None)}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"},
                 "expression": exp_of("CL", &["ETA_CL", "KAPPA_CL", "RHO_CL"])},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": fixed("V")},
                {"id": "K_i", "unit": {"symbol": "1/h"},
                 "expression": {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                                "denominator": {"op": "individual", "id": "V_i"}}},
                {"id": "F_i", "unit": {"symbol": "1"}, "expression": f_expression},
                {"id": "AMT_i", "unit": {"symbol": "mg"}, "expression": exp_of("AMT", &["RHO_A"])}
            ],
            "components": [component],
            "dose_values": {"bioavailability": {"source": "individual", "id": "F_i"},
                            "amount": {"source": "individual", "id": "AMT_i"}},
            "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn plan(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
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

fn subject() -> SubjectEvents {
    let mut timeline: Vec<(f64, EventKind)> = Vec::new();
    for time in DOSE_TIMES {
        timeline.push((
            time,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: None,
                rate: None,
                duration: None,
                lag: None,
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

fn schedules(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> (SubjectOccasionSchedule, SubjectPeriodSchedule) {
    let occasions = build_subject_schedule(
        plan.occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        subject,
    )
    .unwrap();
    let periods = build_subject_period_schedule(
        &occasions,
        &plan.period_block.as_ref().unwrap().rule,
        subject,
    )
    .unwrap();
    (occasions, periods)
}

/// `[eta; kappa per occasion (2); rho_CL, rho_F, rho_A per period (4)]`.
fn latent() -> Vec<f64> {
    vec![
        0.12, // eta
        0.25, -0.30, // kappa, occasions 0 and 1
        0.10, -0.35, 0.20, // period 0
        -0.20, 0.40, -0.30, // period 1
        0.15, -0.25, 0.35, // period 2
        -0.10, 0.30, -0.15, // period 3
    ]
}

/// Which period's `rho_F`/`rho_A` a dose reads.
#[derive(Clone, Copy, PartialEq)]
enum Reads {
    OwnPeriod,
    /// The first period of the dose's occasion: a context keyed by occasion group alone.
    OccasionsFirstPeriod,
}

/// Amounts at `OBS_TIMES`.
fn oracle(latent: &[f64], reads: Reads) -> Vec<f64> {
    let eta = latent[0];
    let kappa = |occasion: usize| latent[1 + occasion];
    let rho = |period: usize| &latent[3 + 3 * period..6 + 3 * period];
    let mut timeline: Vec<(f64, Option<usize>)> = DOSE_TIMES
        .iter()
        .enumerate()
        .map(|(period, time)| (*time, Some(period)))
        .collect();
    timeline.extend(OBS_TIMES.iter().map(|time| (*time, None)));
    timeline.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::new();
    let (mut amount, mut now, mut period) = (0.0_f64, 0.0_f64, 0_usize);
    for (time, event) in timeline {
        let k = CL * math::exp(eta + kappa(period / 2) + rho(period)[0]) / V;
        amount *= math::exp(-k * (time - now));
        now = time;
        match event {
            Some(dose) => {
                period = dose;
                let read = match reads {
                    Reads::OwnPeriod => dose,
                    Reads::OccasionsFirstPeriod => 2 * (dose / 2),
                };
                let f = F0 * math::exp(rho(read)[1]) / (1.0 + amount / D50);
                amount += f * AMT * math::exp(rho(read)[2]);
            }
            None => out.push(amount),
        }
    }
    out
}

/// The kernel's prediction as an amount (the analytical kernel predicts a concentration).
fn amounts(kernel: &str, predictions: impl Iterator<Item = f64>) -> Vec<f64> {
    let scale = if kernel == "analytical" { V } else { 1.0 };
    predictions.map(|value| value * scale).collect()
}

fn values(kernel: &str, latent: &[f64]) -> Vec<f64> {
    let plan = plan(&document(kernel));
    let subject = subject();
    let (occasions, periods) = schedules(&plan, &subject);
    let predictions = simulate_subject_occasion_aware_with_period(
        &plan,
        &subject,
        &occasions,
        Some(&periods),
        latent,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    amounts(kernel, predictions.into_iter().map(|p| p.prediction))
}

fn max_relative(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / y.abs().max(1e-12))
        .fold(0.0, f64::max)
}

#[test]
fn the_schedule_puts_two_periods_in_each_occasion() {
    let plan = plan(&document("analytical"));
    let subject = subject();
    let (occasions, periods) = schedules(&plan, &subject);
    assert_eq!((occasions.group_count(), periods.group_count()), (2, 4));
}

#[test]
fn a_period_level_plan_resolves_each_dose_under_its_own_periods_effects_on_every_kernel() {
    let latent = latent();
    let truth = oracle(&latent, Reads::OwnPeriod);
    let wrong = oracle(&latent, Reads::OccasionsFirstPeriod);
    // The control: keying by occasion alone is a visibly different answer.
    assert!(max_relative(&wrong, &truth) > 1e-2);
    for kernel in KERNELS {
        let got = values(kernel, &latent);
        let tolerance = if kernel == "generic_ode" { 1e-6 } else { 1e-12 };
        let error = max_relative(&got, &truth);
        assert!(error < tolerance, "{kernel}: value error {error:e}");
        assert!(
            max_relative(&got, &wrong) > 1e-3,
            "{kernel}: matches the wrong keying"
        );
    }
}

#[test]
fn period_level_dose_values_carry_gradients_and_hessians_on_every_kernel() {
    let latent = latent();
    let subject = subject();
    let h = 1e-5;
    for kernel in KERNELS {
        let plan = plan(&document(kernel));
        let (occasions, periods) = schedules(&plan, &subject);
        let pass = simulate_subject_occasion_aware_with_second_order_sensitivities_and_period(
            &plan,
            &subject,
            &occasions,
            Some(&periods),
            &latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let scale = if kernel == "analytical" { V } else { 1.0 };
        let tolerance = if kernel == "generic_ode" { 1e-4 } else { 1e-6 };
        // The gradient against central differences of the closed form.
        for i in 0..latent.len() {
            let at = |delta: f64| {
                let mut x = latent.clone();
                x[i] += delta;
                oracle(&x, Reads::OwnPeriod)
            };
            let (plus, minus) = (at(h), at(-h));
            for (r, row) in pass.iter().enumerate() {
                let expected = (plus[r] - minus[r]) / (2.0 * h);
                let got = row.eta_gradient[i] * scale;
                assert!(
                    (got - expected).abs() < tolerance * (1.0 + expected.abs()),
                    "{kernel}: d A[{r}]/d latent[{i}]: {got} vs {expected}"
                );
            }
        }
        // The Hessian against central differences of the pass's own gradient.
        let gradient_at = |x: &[f64]| -> Vec<Vec<f64>> {
            simulate_subject_occasion_aware_with_second_order_sensitivities_and_period(
                &plan,
                &subject,
                &occasions,
                Some(&periods),
                x,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap()
            .into_iter()
            .map(|row| row.eta_gradient)
            .collect()
        };
        for j in 0..latent.len() {
            let mut up = latent.clone();
            let mut down = latent.clone();
            up[j] += h;
            down[j] -= h;
            let (plus, minus) = (gradient_at(&up), gradient_at(&down));
            for (r, row) in pass.iter().enumerate() {
                for i in 0..latent.len() {
                    let expected = (plus[r][i] - minus[r][i]) / (2.0 * h) * scale;
                    let got = row.eta_hessian[i][j] * scale;
                    assert!(
                        (got - expected).abs() < 1e-3 * (1.0 + expected.abs()),
                        "{kernel}: hessian A[{r}][{i}][{j}]: {got} vs {expected}"
                    );
                }
            }
        }
    }
}
