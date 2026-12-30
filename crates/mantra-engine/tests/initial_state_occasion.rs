//! Issue #105: initial compartment amounts and resets under occasion-level random effects.
//!
//! The oracle is a closed form derived by hand: with `k_g = CL * exp(eta + kappa_cl_g) / V` and a
//! baseline `A0_g = A0 * exp(eta + kappa_a_g)`, a reset in occasion `g` restores `A0_g` (the
//! *active* occasion's baseline), and everything else is piecewise mono-exponential decay under
//! each interval's own occasion's `k`. A kernel that draws the baseline once per subject, keeps
//! occasion 0's kappa at a later reset, or drops the baseline's kappa derivative fails.
use mantra_types::math;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::occasion_execution::{
    simulate_subject_occasion_aware, simulate_subject_occasion_aware_with_joint_sensitivities,
    simulate_subject_occasion_aware_with_second_order_sensitivities,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const CL: f64 = 4.0;
const V: f64 = 20.0;
const A0: f64 = 60.0;
const DOSE: f64 = 100.0;

/// One eta (`ETA_CL`) and two kappas per occasion (`KAPPA_CL`, `KAPPA_A`). The baseline is
/// `A0 * exp(ETA_CL + KAPPA_A)`, so it depends on the subject-level eta *and* on the occasion's
/// own kappa; `CL_i` depends on `ETA_CL + KAPPA_CL`.
fn document(kernel: &str, cl: f64, v: f64, a0: f64) -> Value {
    let component = match kernel {
        "analytical" => json!({
            "kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
            "clearance": "CL_i", "volume": "V_i",
            "initial_state": {"central": {"source": "individual", "id": "A0_i"}}
        }),
        _ => json!({
            "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
            "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                 "denominator": {"op": "individual", "id": "V_i"}},
                {"op": "state", "id": "Central"}]}}],
            "dosing": {"mode": "direct", "dose_compartment": "Central"},
            "initial_state": {"Central": {"source": "individual", "id": "A0_i"}}
        }),
    };
    let prediction = match kernel {
        "analytical" => json!("central_concentration"),
        _ => json!({"compartment": {"id": "Central"}}),
    };
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "occasion-baseline",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "A0", "value": a0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                {"id": "IOV", "effects": ["KAPPA_CL", "KAPPA_A"],
                 "covariance": [[0.04, 0.0], [0.0, 0.05]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}]}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
                {"id": "A0_i", "unit": {"symbol": "mg"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "A0"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_A"}]}}]}}
            ],
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn plan(kernel: &str) -> Result<ExecutableModelPlan, String> {
    plan_with(kernel, CL, V, A0)
}

fn plan_with(kernel: &str, cl: f64, v: f64, a0: f64) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(&document(kernel, cl, v, a0)).unwrap())
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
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

fn dose(row: usize, time: f64) -> EventRecord {
    record(
        row,
        time,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(DOSE),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

fn observe(row: usize, time: f64) -> EventRecord {
    record(row, time, EventKind::Observation { value: 0.0 })
}

fn reset(row: usize, time: f64) -> EventRecord {
    record(
        row,
        time,
        EventKind::Reset {
            compartments: Vec::new(),
            assignment: None,
            steady_state: None,
        },
    )
}

/// Doses at 0, 24 and 48 open occasions 0, 1 and 2; resets at 30 (occasion 1) and 50 (occasion 2).
const OBSERVATION_TIMES: [f64; 7] = [1.0, 12.0, 25.0, 31.0, 40.0, 51.0, 60.0];

fn subject() -> SubjectEvents {
    let records = vec![
        dose(0, 0.0),
        observe(1, 1.0),
        observe(2, 12.0),
        dose(3, 24.0),
        observe(4, 25.0),
        reset(5, 30.0),
        observe(6, 31.0),
        observe(7, 40.0),
        dose(8, 48.0),
        reset(9, 50.0),
        observe(10, 51.0),
        observe(11, 60.0),
    ];
    compile_events(&records).unwrap().subjects.remove(0)
}

fn schedule(model: &ExecutableModelPlan, subject: &SubjectEvents) -> SubjectOccasionSchedule {
    build_subject_schedule(
        model
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        subject,
    )
    .unwrap()
}

/// `[eta; kappa_cl_0, kappa_a_0; kappa_cl_1, kappa_a_1; kappa_cl_2, kappa_a_2]`.
fn latent() -> Vec<f64> {
    vec![0.15, 0.30, -0.25, -0.20, 0.40, 0.10, -0.35]
}

/// The amounts `A(t)` at `OBSERVATION_TIMES`, from the closed form, for the given parameters.
/// `stale_reset_baseline` deliberately re-uses occasion 0's baseline at every reset — the plausible
/// wrong implementation this file must be able to tell apart.
fn oracle_amounts(
    cl: f64,
    v: f64,
    a0: f64,
    latent: &[f64],
    stale_reset_baseline: bool,
) -> [f64; 7] {
    let eta = latent[0];
    let kappa_cl = |g: usize| latent[1 + 2 * g];
    let kappa_a = |g: usize| latent[2 + 2 * g];
    let k = |g: usize| cl * math::exp(eta + kappa_cl(g)) / v;
    let baseline =
        |g: usize| a0 * math::exp(eta + kappa_a(if stale_reset_baseline { 0 } else { g }));

    // Occasion 0: baseline A0_0 at t = 0, then the dose at t = 0.
    let a_0 = baseline(0) + DOSE;
    let at_1 = a_0 * math::exp(-k(0) * 1.0);
    let at_12 = a_0 * math::exp(-k(0) * 12.0);
    // The interval ending at the t = 24 switch decays under the outgoing occasion's k.
    let at_24 = a_0 * math::exp(-k(0) * 24.0) + DOSE;
    let at_25 = at_24 * math::exp(-k(1) * 1.0);
    // Reset at t = 30 in occasion 1 restores occasion 1's own baseline.
    let at_31 = baseline(1) * math::exp(-k(1) * 1.0);
    let at_40 = baseline(1) * math::exp(-k(1) * 10.0);
    // Reset at t = 50 in occasion 2 restores occasion 2's baseline.
    let at_51 = baseline(2) * math::exp(-k(2) * 1.0);
    let at_60 = baseline(2) * math::exp(-k(2) * 10.0);
    [at_1, at_12, at_25, at_31, at_40, at_51, at_60]
}

fn amounts(kernel: &str, model: &ExecutableModelPlan, latent: &[f64]) -> Vec<f64> {
    let subject = subject();
    let schedule = schedule(model, &subject);
    simulate_subject_occasion_aware(
        model,
        &subject,
        &schedule,
        latent,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .into_iter()
    .map(|prediction| match kernel {
        // The analytical kernel predicts concentration `A / V_i`.
        "analytical" => prediction.prediction * V,
        _ => prediction.prediction,
    })
    .collect()
}

fn assert_close(actual: &[f64], expected: &[f64], relative: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= relative * e.abs().max(1e-12),
            "{what}[{index}] (t = {}): got {a}, want {e}",
            OBSERVATION_TIMES[index]
        );
    }
}

#[test]
fn a_reset_redraws_the_baseline_with_the_active_occasions_kappa() {
    let latent = latent();
    let expected = oracle_amounts(CL, V, A0, &latent, false);
    let stale = oracle_amounts(CL, V, A0, &latent, true);
    // The two candidate answers really do differ at every post-reset record, so agreement with
    // one of them is evidence.
    for index in [3, 4, 5, 6] {
        assert!((expected[index] - stale[index]).abs() > 1e-3 * expected[index]);
    }
    for kernel in ["analytical", "ode"] {
        let model = plan(kernel).unwrap();
        // Tolerance: the analytical kernel is exact to rounding; the ODE kernel to solver
        // tolerance.
        let tolerance = if kernel == "analytical" { 1e-12 } else { 1e-6 };
        assert_close(
            &amounts(kernel, &model, &latent),
            &expected,
            tolerance,
            kernel,
        );
    }
}

#[test]
fn the_time_zero_baseline_uses_the_first_occasions_kappa() {
    // One observation before any reset: it decays occasion 0's baseline plus its dose.
    let latent = latent();
    let model = plan("analytical").unwrap();
    let first = amounts("analytical", &model, &latent)[0];
    let expected = (A0 * math::exp(latent[0] + latent[2]) + DOSE)
        * math::exp(-CL * math::exp(latent[0] + latent[1]) / V);
    assert!((first - expected).abs() < 1e-12 * expected);
}

#[test]
fn analytical_and_generic_ode_kernels_agree_at_second_order() {
    let latent = latent();
    let analytical = plan("analytical").unwrap();
    let ode = plan("ode").unwrap();
    let subject = subject();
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
    for (index, (analytical, ode)) in a.iter().zip(&o).enumerate() {
        // Analytical predicts `A / V`, the ODE model `A`, and `V` is constant.
        let scale = 1.0 / V;
        assert!(
            (analytical.prediction.prediction - ode.prediction.prediction * scale).abs()
                < 1e-6 * analytical.prediction.prediction.abs(),
            "value[{index}]"
        );
        for (i, (ga, go)) in analytical
            .eta_gradient
            .iter()
            .zip(&ode.eta_gradient)
            .enumerate()
        {
            assert!(
                (ga - go * scale).abs() < 1e-5 * (ga.abs() + 1e-6),
                "gradient[{index}][{i}]: {ga} vs {}",
                go * scale
            );
        }
        for i in 0..latent.len() {
            for j in 0..latent.len() {
                let (ha, ho) = (analytical.eta_hessian[i][j], ode.eta_hessian[i][j] * scale);
                assert!(
                    (ha - ho).abs() < 1e-4 * (ha.abs() + 1e-6),
                    "hessian[{index}][{i}][{j}]: {ha} vs {ho}"
                );
            }
        }
    }
}

/// Central finite difference of `f` at `x` along coordinate `i`.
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
fn second_order_sensitivities_match_finite_differences_of_the_value_pass() {
    let latent = latent();
    let subject = subject();
    for kernel in ["analytical", "ode"] {
        let model = plan(kernel).unwrap();
        let schedule = schedule(&model, &subject);
        let solver = GenericOdeSolverPolicy::default();
        let value = |x: &[f64]| -> Vec<f64> {
            simulate_subject_occasion_aware(&model, &subject, &schedule, x, solver)
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect()
        };
        let gradient = |x: &[f64]| -> Vec<Vec<f64>> {
            simulate_subject_occasion_aware_with_second_order_sensitivities(
                &model, &subject, &schedule, x, solver,
            )
            .unwrap()
            .into_iter()
            .map(|s| s.eta_gradient)
            .collect()
        };
        let sensitivities = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &model, &subject, &schedule, &latent, solver,
        )
        .unwrap();
        let (h, tolerance) = if kernel == "analytical" {
            (1e-5, 1e-7)
        } else {
            (1e-4, 2e-4)
        };
        for i in 0..latent.len() {
            let fd = central(&value, &latent, i, h);
            for (record, fd) in fd.iter().enumerate() {
                let analytic = sensitivities[record].eta_gradient[i];
                assert!(
                    (analytic - fd).abs() <= tolerance * (analytic.abs() + fd.abs() + 1e-3),
                    "{kernel}: d value[{record}] / d latent[{i}]: analytic {analytic}, fd {fd}"
                );
            }
            // Hessian row `i` from the analytic gradient's own finite difference. Only for the
            // closed-form kernel: differencing an adaptive ODE solve amplifies its tolerance
            // noise, and the ODE Hessian is checked against the analytical kernel's instead
            // (`analytical_and_generic_ode_kernels_agree_at_second_order`).
            if kernel != "analytical" {
                continue;
            }
            for j in 0..latent.len() {
                let fd = central(
                    &|x: &[f64]| gradient(x).into_iter().map(|g| g[i]).collect(),
                    &latent,
                    j,
                    h,
                );
                for (record, fd) in fd.iter().enumerate() {
                    let analytic = sensitivities[record].eta_hessian[i][j];
                    assert!(
                        (analytic - fd).abs()
                            <= 10.0 * tolerance * (analytic.abs() + fd.abs() + 1e-3),
                        "{kernel}: hessian[{record}][{i}][{j}]: analytic {analytic}, fd {fd}"
                    );
                }
            }
        }
    }
}

#[test]
fn fixed_effect_sensitivities_include_the_baselines_dependence_on_a0() {
    // d prediction / d log(A0) through the baseline, against the value pass at A0 * exp(+-h).
    let latent = latent();
    let subject = subject();
    for kernel in ["analytical", "ode"] {
        let model = plan(kernel).unwrap();
        let schedule = schedule(&model, &subject);
        let solver = GenericOdeSolverPolicy::default();
        let joint = simulate_subject_occasion_aware_with_joint_sensitivities(
            &model, &subject, &schedule, &latent, solver,
        )
        .unwrap();
        let a0_slot = model
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "A0")
            .unwrap();
        let h: f64 = 1e-5;
        let at = |a0: f64| -> Vec<f64> {
            let shifted = plan_with(kernel, CL, V, a0).unwrap();
            let schedule = self::schedule(&shifted, &subject);
            simulate_subject_occasion_aware(&shifted, &subject, &schedule, &latent, solver)
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect()
        };
        let up = at(A0 * math::exp(h));
        let down = at(A0 * math::exp(-h));
        let tolerance = if kernel == "analytical" { 1e-7 } else { 2e-4 };
        for (record, (u, d)) in up.iter().zip(&down).enumerate() {
            let fd = (u - d) / (2.0 * h);
            let analytic = joint[record].fixed_log_gradient[a0_slot];
            assert!(
                (analytic - fd).abs() <= tolerance * (analytic.abs() + fd.abs() + 1e-3),
                "{kernel}: d value[{record}] / d log A0: analytic {analytic}, fd {fd}"
            );
        }
        // The sensitivity to log(A0) is not zero at the post-reset records: they *are* the
        // baseline.
        assert!(joint[3].fixed_log_gradient[a0_slot].abs() > 1e-6);
    }
}
