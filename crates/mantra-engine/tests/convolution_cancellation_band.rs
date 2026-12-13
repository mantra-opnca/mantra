//! Issue #92: the closed-form kernels' convolutions across the band where their quotients cancel.
//!
//! `(exp(-k t) - exp(-ka t)) / (ka - k)`, first-order absorption into one compartment, loses
//! `eps / x^n` of its `n`-th derivative to cancellation at `x = (ka - k) t`: both rates are
//! coordinates, and each differentiation divides by `x` once more. The kernels took a series only
//! within `1e-4` of zero, which left a fourth derivative no digits just outside it and `1e-8` of
//! them at `1e-2`; they now take it within `0.5`. The oracle is
//! `mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity`, a Taylor exponential of
//! the block-augmented sensitivity system that has no branch and no quotient, through the fourth
//! order in `(log CL, log Ka)`.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
use mantra_engine::simulate_subject_with_joint_higher_order_sensitivities;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

const CL: f64 = 4.0;
const V: f64 = 20.0;
const DOSE: f64 = 100.0;
const OBSERVED: [f64; 8] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0];

fn plan(clearance: f64, component: Value) -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "cancellation-band",
            "parameters": [
                {"id": "CL", "value": clearance, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": 1.0, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.05, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "Ka"}}
            ],
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn with_ka(plan: &ExecutableModelPlan, ka: f64) -> ExecutableModelPlan {
    // `Ka` is the third fixed parameter; the plan reads fixed values from its log coordinates.
    let coordinates: Vec<f64> = plan
        .fixed_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, x)| if i == 2 { math::ln(ka) } else { *x })
        .collect();
    plan.with_fixed_log_coordinates(&coordinates).unwrap()
}

fn subject(
    administration: DoseAdministration,
    duration: Option<f64>,
) -> mantra_data::SubjectEvents {
    let record = |row: usize, time: f64, event: EventKind| EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: Some(i32::from(row > 0)),
        source_row: row,
        event,
    };
    let mut records = vec![record(
        0,
        0.0,
        EventKind::Dose {
            administration,
            amount: Some(DOSE),
            rate: None,
            duration,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )];
    for (row, time) in OBSERVED.iter().enumerate() {
        records.push(record(
            row + 1,
            *time,
            EventKind::Observation { value: 1.0 },
        ));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

fn normwise(a: &[f64], b: &[f64]) -> f64 {
    let scale = a.iter().chain(b).fold(0.0_f64, |m, x| m.max(x.abs()));
    if scale == 0.0 {
        return 0.0;
    }
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

/// Per order, the worst normwise error of the kernel's central concentration against the
/// reference in the coordinates `coordinates` of the joint `[fixed_log; eta]` vector.
fn error_against_reference(
    plan: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    coordinates: &[usize],
    generator: &dyn Fn(&[u32]) -> Vec<Vec<f64>>,
    y0: &[f64],
) -> [f64; 5] {
    let passes = simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        subject,
        &vec![0.0; plan.eta_dimension()],
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let a0 = generator(&vec![0; coordinates.len()]);
    let mut worst = [0.0_f64; 5];
    for (pass, t) in passes.iter().zip(OBSERVED) {
        let reference = mantra_reference::ode::linear_ode_state_and_higher_order_sensitivity(
            &a0,
            coordinates.len(),
            4,
            generator,
            y0,
            t,
        );
        let mut per_order: [(Vec<f64>, Vec<f64>); 5] = Default::default();
        for (index, block) in &reference {
            let at: Vec<usize> = index.iter().map(|i| coordinates[*i]).collect();
            let actual = match at.as_slice() {
                [] => pass.dual.value,
                [i] => pass.dual.d1[*i],
                [i, j] => pass.dual.d2[*i][*j],
                [i, j, k] => pass.dual.d3[[*i, *j, *k]],
                [i, j, k, l] => pass.dual.d4[[*i, *j, *k, *l]],
                _ => unreachable!(),
            };
            per_order[at.len()].0.push(actual);
            per_order[at.len()].1.push(block[0] / V);
        }
        for (order, (actual, expected)) in per_order.iter().enumerate() {
            worst[order] = worst[order].max(normwise(actual, expected));
        }
    }
    worst
}

/// `orders`-th derivative factor of the monomial `exp(sum e_i x_i)`, or `None` where it does not
/// depend on a differentiated coordinate.
fn monomial(exponents: &[i32], orders: &[u32]) -> Option<f64> {
    let mut product = 1.0;
    for (exponent, order) in exponents.iter().zip(orders) {
        if *order > 0 {
            if *exponent == 0 {
                return None;
            }
            product *= f64::from(*exponent).powi(*order as i32);
        }
    }
    Some(product)
}

const TOLERANCE: f64 = 1e-9;

/// First-order absorption with `ka = k (1 + delta)`: `delta` from `1e-7` (inside the old series
/// band at every read) through `1e-3` and `1e-2` (outside it, where a fourth derivative had no
/// digits) to `2` (no cancellation).
#[test]
fn first_order_absorption_near_equal_rates_is_exact_through_the_fourth_order() {
    let base = plan(
        CL,
        json!({"kind": "one_compartment_linear", "id": "PK",
               "administration": "extravascular_first_order",
               "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}),
    );
    let subject = subject(DoseAdministration::Extravascular, None);
    let k = CL / V;
    for delta in [1e-7, 1e-5, 1e-3, 1e-2, 0.1, 2.0] {
        let ka = k * (1.0 + delta);
        let plan = with_ka(&base, ka);
        // `[central, gut]`: `K[0][0] = -k`, `K[0][1] = ka`, `K[1][1] = -ka`, in `(log CL, log Ka)`.
        let generator = |orders: &[u32]| {
            let mut a = vec![vec![0.0; 2]; 2];
            if let Some(f) = monomial(&[1, 0], orders) {
                a[0][0] -= f * k;
            }
            if let Some(f) = monomial(&[0, 1], orders) {
                a[0][1] += f * ka;
                a[1][1] -= f * ka;
            }
            a
        };
        let errors = error_against_reference(&plan, &subject, &[0, 2], &generator, &[0.0, DOSE]);
        assert!(
            errors.iter().all(|error| *error < TOLERANCE),
            "delta {delta:e}: {errors:?}"
        );
    }
}
