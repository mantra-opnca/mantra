//! Issue #100: the second-order occasion-aware pass (value, gradient and Hessian over `[fixed_log;
//! eta; kappa per occasion group]`) on the Michaelis-Menten, zero-order, mammillary and
//! matrix-exponential kernels, which is what the Laplace objective, the joint Jacobian and fitted
//! conditional modes are built from.
//!
//! Three independent oracles, none of which is the code under test:
//! - the `generic_ode` model of the same dynamics, whose occasion second-order pass runs a
//!   different algorithm (a stiff ODE solver with forward sensitivities, no shared kernel code);
//! - central finite differences of the kernel's own value pass (and of its gradient for the
//!   Hessian), which checks the derivative algebra against the value it differentiates;
//! - a hand-written piecewise closed form for zero-order elimination, differenced numerically.
//!
//! Carry-over is the point of the fixture: three doses open three occasions, the state at each
//! boundary is whatever the previous occasion left, so a derivative that resets at a boundary, or
//! drops the earlier occasions' kappa, disagrees with every oracle.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace, simulate_subject_occasion_aware,
    simulate_subject_occasion_aware_with_joint_sensitivities,
    simulate_subject_occasion_aware_with_second_order_sensitivities,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

const DOSE: f64 = 400.0;
const LATENT: [f64; 4] = [0.1, 0.3, -0.4, 0.2];

fn fixture(name: &str) -> Value {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    serde_json::from_slice(&std::fs::read(format!("{root}fixtures/{name}.model.json")).unwrap())
        .unwrap()
}

fn with_occasion_kappa(mut model: Value, effect: &str) -> Value {
    model["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(
            json!({"id": "IOV", "effects": [effect], "covariance": [[0.04]],
            "level": {"occasion": {"trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}),
        );
    model
}

fn exp_eta_kappa(base: &str, eta: &str, kappa: &str) -> Value {
    json!({"op": "multiply", "args": [{"op": "fixed", "id": base},
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "random_effect", "id": eta}, {"op": "random_effect", "id": kappa}]}}]})
}

fn set_individual(model: &mut Value, id: &str, expression: Value) {
    for p in model["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        if p["id"] == id {
            p["expression"] = expression.clone();
        }
    }
}

fn plan(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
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

/// A dose record; `None` leaves the amount to the model (`dose_values.amount`).
fn dose_of(row: usize, time: f64, amount: Option<f64>) -> EventRecord {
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

/// Doses at 0, 12 and 24 open occasions 0, 1 and 2; reads in every occasion, two before the next
/// dose so the carried state is large.
fn subject() -> SubjectEvents {
    subject_observing(&[1.0; 6])
}

fn subject_observing(observed: &[f64]) -> SubjectEvents {
    timeline(
        [0.0, 12.0, 24.0],
        [3.0, 11.0, 13.0, 23.0, 26.0, 40.0],
        observed,
    )
}

/// Doses 1.5 h apart open the three occasions while each dose is still being absorbed, so a
/// transit chain has amounts in flight at every boundary.
fn close_subject_observing(observed: &[f64]) -> SubjectEvents {
    timeline([0.0, 1.5, 3.0], [0.7, 1.4, 2.0, 2.9, 3.6, 6.0], observed)
}

/// The subject a case is checked on: the transit case needs absorbing doses at its boundaries.
fn case_subject(case: &Case, observed: &[f64]) -> SubjectEvents {
    if case.label == "transit" {
        close_subject_observing(observed)
    } else {
        subject_observing(observed)
    }
}

fn timeline(doses: [f64; 3], times: [f64; 6], observed: &[f64]) -> SubjectEvents {
    timeline_dosed(doses, times, observed, Some(DOSE))
}

fn timeline_dosed(
    doses: [f64; 3],
    times: [f64; 6],
    observed: &[f64],
    amount: Option<f64>,
) -> SubjectEvents {
    let dose = |row: usize, time: f64| dose_of(row, time, amount);
    let observe =
        |row: usize, time: f64, value: f64| record(row, time, EventKind::Observation { value });
    compile_events(&[
        dose(0, doses[0]),
        observe(1, times[0], observed[0]),
        observe(2, times[1], observed[1]),
        dose(3, doses[1]),
        observe(4, times[2], observed[2]),
        observe(5, times[3], observed[3]),
        dose(6, doses[2]),
        observe(7, times[4], observed[4]),
        observe(8, times[5], observed[5]),
    ])
    .unwrap()
    .subjects
    .remove(0)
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

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn values(plan: &ExecutableModelPlan, subject: &SubjectEvents, latent: &[f64]) -> Vec<f64> {
    simulate_subject_occasion_aware(plan, subject, &schedule(plan, subject), latent, solver())
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect()
}

fn second_order(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    latent: &[f64],
) -> Vec<mantra_engine::PredictionSecondOrderSensitivity> {
    simulate_subject_occasion_aware_with_second_order_sensitivities(
        plan,
        subject,
        &schedule(plan, subject),
        latent,
        solver(),
    )
    .unwrap()
}

fn two_compartment_ode(
    central: &str,
    peripheral: &str,
    k10: Value,
    k12: Value,
    k21: Value,
) -> Value {
    json!([{
        "kind": "generic_ode", "id": "PK", "compartments": [central, peripheral],
        "derivatives": [
            {"op": "add", "args": [
                {"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "add", "args": [k10, k12.clone()]}, {"op": "state", "id": central}]}},
                {"op": "multiply", "args": [k21.clone(), {"op": "state", "id": peripheral}]}]},
            {"op": "subtract",
                "left": {"op": "multiply", "args": [k12, {"op": "state", "id": central}]},
                "right": {"op": "multiply", "args": [k21, {"op": "state", "id": peripheral}]}}],
        "dosing": {"mode": "direct", "dose_compartment": central}}])
}

struct Case {
    label: &'static str,
    native: Value,
    /// The same dynamics as a `generic_ode` model, when one is expressible here.
    ode: Option<Value>,
}

fn ind(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn set_param(model: &mut Value, id: &str, value: f64) {
    for p in model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        if p["id"] == id {
            p["value"] = json!(value);
        }
    }
}

fn param(model: &Value, id: &str) -> f64 {
    model["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == id)
        .unwrap()["value"]
        .as_f64()
        .unwrap()
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();

    // Michaelis-Menten: the occasion draw acts on Vmax.
    let mut native = with_occasion_kappa(
        fixture("one_compartment_michaelis_menten_multi_dose"),
        "KAPPA_VMAX",
    );
    set_param(&mut native, "V", 1.0);
    set_individual(
        &mut native,
        "Vmax_i",
        exp_eta_kappa("VMAX", "ETA_VMAX", "KAPPA_VMAX"),
    );
    let mut ode = native.clone();
    ode["scientific_model"]["components"] = json!([{
        "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
        "derivatives": [{"op": "negate", "arg": {"op": "divide",
            "numerator": {"op": "multiply", "args": [ind("Vmax_i"), {"op": "state", "id": "Central"}]},
            "denominator": {"op": "add", "args": [ind("Km_i"), {"op": "state", "id": "Central"}]}}}],
        "dosing": {"mode": "direct", "dose_compartment": "Central"}}]);
    ode["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    cases.push(Case {
        label: "michaelis_menten",
        native,
        ode: Some(ode),
    });

    // Matrix exponential: the draw acts on CL, which feeds k10.
    let mut native = with_occasion_kappa(fixture("two_compartment_matrix_exponential"), "KAPPA_CL");
    set_individual(
        &mut native,
        "CL_i",
        exp_eta_kappa("CL", "ETA_CL", "KAPPA_CL"),
    );
    let mut ode = native.clone();
    ode["scientific_model"]["components"] = two_compartment_ode(
        "Central",
        "Peripheral",
        ind("k10_i"),
        ind("k12_i"),
        ind("k21_i"),
    );
    cases.push(Case {
        label: "matrix_exponential",
        native,
        ode: Some(ode),
    });

    // Mammillary, direct bolus, two compartments.
    let mut native = with_occasion_kappa(fixture("mammillary_two_compartment"), "KAPPA_CL");
    set_param(&mut native, "V", 1.0);
    set_individual(
        &mut native,
        "CL_i",
        exp_eta_kappa("CL", "ETA_CL", "KAPPA_CL"),
    );
    let rate = |num: &str, den: &str| json!({"op": "divide", "numerator": ind(num), "denominator": ind(den)});
    let mut ode = native.clone();
    ode["scientific_model"]["components"] = two_compartment_ode(
        "Central",
        "Peripheral",
        rate("CL_i", "V_i"),
        rate("Q1_i", "V_i"),
        rate("Q1_i", "V2_i"),
    );
    ode["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    cases.push(Case {
        label: "mammillary",
        native,
        ode: Some(ode),
    });

    // Transit absorption with three stages: the occasion draw acts on ktr, so a dose still in the
    // chain when an occasion ends is handed to the next occasion's ktr. The twin is the explicit
    // stage chain as a `generic_ode` model.
    let mut native = with_occasion_kappa(fixture("one_compartment_transit_fixed_n"), "KAPPA_KTR");
    set_param(&mut native, "V", 1.0);
    native["scientific_model"]["random_effects"][0] =
        json!({"id": "IIV", "effects": ["ETA_KTR"], "covariance": [[0.09]]});
    set_individual(&mut native, "CL_i", json!({"op": "fixed", "id": "CL"}));
    set_individual(&mut native, "V_i", json!({"op": "fixed", "id": "V"}));
    set_individual(
        &mut native,
        "KTR_i",
        exp_eta_kappa("KTR", "ETA_KTR", "KAPPA_KTR"),
    );
    let mut ode = native.clone();
    let state = |id: &str| json!({"op": "state", "id": id});
    let ktr_times =
        |expression: Value| json!({"op": "multiply", "args": [ind("KTR_i"), expression]});
    let between =
        |from: &str, to: &str| json!({"op": "subtract", "left": state(from), "right": state(to)});
    ode["scientific_model"]["components"] = json!([{
        "kind": "generic_ode", "id": "PK",
        "compartments": ["Gut1", "Gut2", "Gut3", "Central"],
        "derivatives": [
            {"op": "negate", "arg": ktr_times(state("Gut1"))},
            ktr_times(between("Gut1", "Gut2")),
            ktr_times(between("Gut2", "Gut3")),
            {"op": "subtract",
                "left": ktr_times(state("Gut3")),
                "right": {"op": "multiply", "args": [
                    {"op": "divide", "numerator": ind("CL_i"), "denominator": ind("V_i")},
                    state("Central")]}}],
        "dosing": {"mode": "direct", "dose_compartment": "Gut1"}}]);
    ode["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    cases.push(Case {
        label: "transit",
        native,
        ode: Some(ode),
    });

    // Zero-order elimination: no generic_ode twin (the clamp is a kink); the closed form is below.
    let mut native = with_occasion_kappa(
        fixture("one_compartment_zero_order_elimination_multi_dose"),
        "KAPPA_K0",
    );
    set_param(&mut native, "V", 1.0);
    set_individual(
        &mut native,
        "K0_i",
        exp_eta_kappa("K0", "ETA_K0", "KAPPA_K0"),
    );
    cases.push(Case {
        label: "zero_order",
        native,
        ode: None,
    });
    cases
}

fn assert_close(a: f64, b: f64, relative: f64, absolute: f64, what: &str) {
    assert!(
        (a - b).abs() <= relative * (a.abs() + b.abs()) + absolute,
        "{what}: {a} vs {b}"
    );
}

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
fn values_and_derivatives_match_the_generic_ode_model_across_occasions() {
    for case in cases() {
        let subject = case_subject(&case, &[1.0; 6]);
        let Some(ode) = &case.ode else { continue };
        let (native, ode) = (plan(&case.native), plan(ode));
        let a = second_order(&native, &subject, &LATENT);
        let o = second_order(&ode, &subject, &LATENT);
        assert_eq!(a.len(), o.len(), "{}", case.label);
        for (r, (x, y)) in a.iter().zip(&o).enumerate() {
            let label = format!("{} record {r}", case.label);
            assert_close(
                x.prediction.prediction,
                y.prediction.prediction,
                1e-6,
                1e-9,
                &format!("{label} value"),
            );
            for i in 0..LATENT.len() {
                assert_close(
                    x.eta_gradient[i],
                    y.eta_gradient[i],
                    1e-5,
                    1e-8,
                    &format!("{label} d/d latent[{i}]"),
                );
                for j in 0..LATENT.len() {
                    assert_close(
                        x.eta_hessian[i][j],
                        y.eta_hessian[i][j],
                        1e-4,
                        1e-7,
                        &format!("{label} d2/d latent[{i}]d[{j}]"),
                    );
                }
            }
        }
        // Discriminating: the last record's gradient carries the *first* occasion's kappa, which
        // a pass that resets its derivative at a boundary would zero.
        let last = a.last().unwrap();
        assert!(
            last.eta_gradient[1].abs() > 1e-6 * last.eta_gradient[3].abs().max(1e-12),
            "{}: no carry-over from occasion 0 (gradient {:?})",
            case.label,
            last.eta_gradient
        );
    }
}

#[test]
fn gradients_and_hessians_match_finite_differences_of_the_value_pass() {
    for case in cases() {
        let subject = case_subject(&case, &[1.0; 6]);
        let model = plan(&case.native);
        let value = |x: &[f64]| values(&model, &subject, x);
        let gradient = |x: &[f64]| -> Vec<Vec<f64>> {
            second_order(&model, &subject, x)
                .into_iter()
                .map(|s| s.eta_gradient)
                .collect()
        };
        let sensitivities = second_order(&model, &subject, &LATENT);
        // The value pass and the second-order pass report the same predictions.
        let plain = value(&LATENT);
        for (r, s) in sensitivities.iter().enumerate() {
            assert_close(
                s.prediction.prediction,
                plain[r],
                1e-12,
                1e-14,
                &format!("{} value[{r}]", case.label),
            );
        }
        let h = 1e-5;
        for i in 0..LATENT.len() {
            let fd = central(&value, &LATENT, i, h);
            for (r, fd) in fd.iter().enumerate() {
                assert_close(
                    sensitivities[r].eta_gradient[i],
                    *fd,
                    1e-6,
                    1e-7,
                    &format!("{} d value[{r}]/d latent[{i}]", case.label),
                );
            }
            for j in 0..LATENT.len() {
                let fd = central(
                    &|x: &[f64]| gradient(x).into_iter().map(|g| g[i]).collect(),
                    &LATENT,
                    j,
                    h,
                );
                for (r, fd) in fd.iter().enumerate() {
                    assert_close(
                        sensitivities[r].eta_hessian[i][j],
                        *fd,
                        1e-5,
                        1e-6,
                        &format!("{} hessian[{r}][{i}][{j}]", case.label),
                    );
                }
            }
        }
    }
}

/// `d prediction / d log(theta)` for every fixed effect, against the value pass with the parameter
/// scaled by `exp(+-h)`.
#[test]
fn fixed_effect_sensitivities_match_finite_differences_of_the_value_pass() {
    for case in cases() {
        let subject = case_subject(&case, &[1.0; 6]);
        let model = plan(&case.native);
        let joint = simulate_subject_occasion_aware_with_joint_sensitivities(
            &model,
            &subject,
            &schedule(&model, &subject),
            &LATENT,
            solver(),
        )
        .unwrap();
        let h: f64 = 1e-5;
        for (slot, id) in model.fixed_parameter_ids.iter().enumerate() {
            let scaled = |factor: f64| -> Vec<f64> {
                let mut edited = case.native.clone();
                for p in edited["scientific_model"]["parameters"]
                    .as_array_mut()
                    .unwrap()
                {
                    if p["id"] == id.0.as_str() {
                        p["value"] = json!(p["value"].as_f64().unwrap() * factor);
                    }
                }
                let shifted = plan(&edited);
                values(&shifted, &subject, &LATENT)
            };
            let (up, down) = (scaled(math::exp(h)), scaled(math::exp(-h)));
            for (r, (u, d)) in up.iter().zip(&down).enumerate() {
                assert_close(
                    joint[r].fixed_log_gradient[slot],
                    (u - d) / (2.0 * h),
                    1e-6,
                    1e-7,
                    &format!("{} d value[{r}]/d log {}", case.label, id.0),
                );
            }
        }
        // The pass reports the latent block after the fixed block, identical to the latent-only pass.
        let latent_only = second_order(&model, &subject, &LATENT);
        for (r, s) in joint.iter().enumerate() {
            for (i, g) in s.latent_gradient.iter().enumerate() {
                assert_close(
                    *g,
                    latent_only[r].eta_gradient[i],
                    1e-10,
                    1e-12,
                    &format!("{} latent block[{r}][{i}]", case.label),
                );
            }
        }
    }
}

/// Independent closed form for zero-order elimination: a constant elimination rate per occasion,
/// floored at zero, with each dose adding to what the previous occasion left.
fn zero_order_amount(k0: f64, latent: &[f64], t: f64) -> f64 {
    let rate = |g: usize| k0 * math::exp(latent[0] + latent[1 + g]);
    let (mut a, mut clock, mut g) = (0.0_f64, 0.0_f64, 0usize);
    for (i, td) in [0.0_f64, 12.0, 24.0].iter().enumerate() {
        if *td > t {
            break;
        }
        a = (a - rate(g) * (td - clock)).max(0.0) + DOSE;
        clock = *td;
        g = i;
    }
    (a - rate(g) * (t - clock)).max(0.0)
}

#[test]
fn zero_order_derivatives_match_the_differenced_closed_form() {
    let case = cases()
        .into_iter()
        .find(|c| c.label == "zero_order")
        .unwrap();
    let model = plan(&case.native);
    let (k0, v) = (param(&case.native, "K0"), param(&case.native, "V"));
    let subject = subject();
    let times = [3.0, 11.0, 13.0, 23.0, 26.0, 40.0];
    let closed = |x: &[f64]| -> Vec<f64> {
        times
            .iter()
            .map(|t| zero_order_amount(k0, x, *t) / v)
            .collect()
    };
    let sensitivities = second_order(&model, &subject, &LATENT);
    let h = 1e-6;
    for i in 0..LATENT.len() {
        let fd = central(&closed, &LATENT, i, h);
        for (r, fd) in fd.iter().enumerate() {
            assert_close(
                sensitivities[r].eta_gradient[i],
                *fd,
                1e-6,
                1e-7,
                &format!("zero-order d value[{r}]/d latent[{i}]"),
            );
        }
    }
    // Away from the clamp the amount is `sum(dose) - sum_g r_g * exposure_g(t)` with `r_g = K0
    // exp(eta + kappa_g)`, so every derivative is written down directly: d/d eta and d/d kappa_g
    // of `r_g` are `r_g`, and only same-occasion pairs have curvature.
    let exposure = |g: usize, t: f64| -> f64 {
        let (start, end) = ([0.0_f64, 12.0, 24.0][g], [12.0_f64, 24.0, f64::INFINITY][g]);
        (t.min(end) - start).max(0.0)
    };
    let rate = |g: usize| k0 * math::exp(LATENT[0] + LATENT[1 + g]);
    for (r, t) in times.iter().enumerate() {
        assert!(
            zero_order_amount(k0, &LATENT, *t) > 0.0,
            "clamped at t = {t}"
        );
        let d1 = |x: usize| -> f64 {
            -(0..3)
                .filter(|g| x == 0 || x == 1 + g)
                .map(|g| rate(g) * exposure(g, *t))
                .sum::<f64>()
                / v
        };
        let d2 = |x: usize, y: usize| -> f64 {
            -(0..3)
                .filter(|g| (x == 0 || x == 1 + g) && (y == 0 || y == 1 + g))
                .map(|g| rate(g) * exposure(g, *t))
                .sum::<f64>()
                / v
        };
        for x in 0..LATENT.len() {
            assert_close(
                sensitivities[r].eta_gradient[x],
                d1(x),
                1e-10,
                1e-10,
                &format!("zero-order closed-form gradient[{r}][{x}]"),
            );
            for y in 0..LATENT.len() {
                assert_close(
                    sensitivities[r].eta_hessian[x][y],
                    d2(x, y),
                    1e-10,
                    1e-10,
                    &format!("zero-order closed-form hessian[{r}][{x}][{y}]"),
                );
            }
        }
    }
}

#[test]
fn the_laplace_objective_and_mode_match_the_generic_ode_model() {
    for case in cases() {
        let Some(ode) = &case.ode else { continue };
        // Observations near what the model itself predicts at a small latent draw, so the
        // conditional mode is well inside the region the closed-form kernels are smooth in.
        let reference_plan = plan(&case.native);
        let typical = values(
            &reference_plan,
            &case_subject(&case, &[1.0; 6]),
            &[0.05, 0.0, 0.0, 0.0],
        );
        let observed: Vec<f64> = typical
            .iter()
            .enumerate()
            .map(|(i, v)| v * (1.0 + 0.04 * (i as f64 - 2.0)))
            .collect();
        let subject = case_subject(&case, &observed);
        let run = |plan: &ExecutableModelPlan, tolerance: f64, iterations: usize| {
            evaluate_subject_occasion_aware_laplace(
                plan,
                &subject,
                &schedule(plan, &subject),
                tolerance,
                iterations,
                solver(),
            )
            .unwrap()
        };
        // The native kernel is exact to rounding, so it reaches a tight gradient. The ODE model's
        // own solver tolerance bounds how small its gradient can get, so it is only asked to land
        // near the same mode, which is what is compared.
        let native = run(&plan(&case.native), 1e-6, 100);
        let reference = run(&plan(ode), 1e-2, 60);
        assert!(
            native.converged,
            "{}: native |g| {:e} after {} iterations",
            case.label, native.gradient_norm, native.iterations
        );
        for (i, (a, b)) in native.mode.iter().zip(&reference.mode).enumerate() {
            assert_close(*a, *b, 2e-3, 1e-4, &format!("{} mode[{i}]", case.label));
        }
        for (what, a, b) in [
            (
                "conditional nll",
                native.conditional_nll,
                reference.conditional_nll,
            ),
            ("laplace nll", native.laplace_nll, reference.laplace_nll),
            (
                "hessian log-determinant",
                native.hessian_log_determinant,
                reference.hessian_log_determinant,
            ),
        ] {
            assert_close(a, b, 1e-4, 1e-4, &format!("{} {what}", case.label));
        }
    }
}

/// A transit chain with no finite absorption state (a fractional stage count or one past the cap)
/// keeps an explicit, named compile-time rejection rather than a silent fallback.
#[test]
fn a_transit_without_a_finite_stage_state_is_an_explicit_error() {
    for shape in [json!(2.5), json!(17.0)] {
        let mut model = with_occasion_kappa(fixture("one_compartment_transit_fixed_n"), "KAPPA_X");
        model["scientific_model"]["components"][0]["absorption"]["n"] = shape;
        let refused = serde_json::from_value::<mantra_model::ModelPackage>(model)
            .map_err(|e| e.to_string())
            .and_then(|p| p.compile().map(|_| ()).map_err(|e| e.to_string()))
            .unwrap_err();
        assert!(
            refused.contains("transit_absorption_linear") && refused.contains("integer number"),
            "{refused}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// `iov_lumped` on the same kernels.
//
// A lumped model with group etas `[e1, e2, e3]` reads, in group `g`, only `e_g` (every other
// group's eta is masked to zero), which is exactly the occasion model's `eta + kappa_g`. So the
// lumped model over `[eta; e1; e2; e3]` and the occasion model over `[eta; kappa_0; kappa_1;
// kappa_2]` are the same function of the same four numbers, through two different seedings.
// ---------------------------------------------------------------------------------------------

use mantra_engine::iov_lumped::{
    simulate_subject_with_iov_lumped,
    simulate_subject_with_iov_lumped_joint_second_order_sensitivities,
    simulate_subject_with_iov_lumped_second_order_sensitivities,
    simulate_subject_with_iov_lumped_sensitivities,
};

/// The lumped twin of an occasion case: the occasion block is replaced by three group etas on the
/// same individual parameter.
fn lumped_twin(case: &Case) -> Value {
    let mut model = case.native.clone();
    let blocks = model["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap();
    blocks.retain(|b| b["id"] != "IOV");
    let iiv = blocks.iter_mut().find(|b| b["id"] == "IIV").unwrap();
    let eta = iiv["effects"][0].as_str().unwrap().to_string();
    let omega = iiv["covariance"][0][0].as_f64().unwrap();
    iiv["effects"] = json!([eta, "ETA_OCC1", "ETA_OCC2", "ETA_OCC3"]);
    let mut covariance = vec![vec![0.0; 4]; 4];
    covariance[0][0] = omega;
    for (g, row) in covariance.iter_mut().enumerate().skip(1) {
        row[g] = 0.04;
    }
    iiv["covariance"] = json!(covariance);
    iiv["structure"] = json!({"kind": "block_diagonal",
        "blocks": [[eta], ["ETA_OCC1"], ["ETA_OCC2"], ["ETA_OCC3"]]});
    // The individual parameter that carried `eta + kappa` now carries the three group etas.
    let (individual, base) = match case.label {
        "michaelis_menten" => ("Vmax_i", "VMAX"),
        "zero_order" => ("K0_i", "K0"),
        "transit" => ("KTR_i", "KTR"),
        _ => ("CL_i", "CL"),
    };
    set_individual(
        &mut model,
        individual,
        json!({"op": "multiply", "args": [{"op": "fixed", "id": base},
            {"op": "exp", "arg": {"op": "add", "args": [
                {"op": "random_effect", "id": eta},
                {"op": "random_effect", "id": "ETA_OCC1"},
                {"op": "random_effect", "id": "ETA_OCC2"},
                {"op": "random_effect", "id": "ETA_OCC3"}]}}]}),
    );
    model["scientific_model"]["iov_lumped"] = json!([{
        "id": "IOV_LUMPED", "parameter": individual,
        "rule": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
            "before_first_boundary": "own_occasion"},
        "max_groups": 3, "group_etas": ["ETA_OCC1", "ETA_OCC2", "ETA_OCC3"]}]);
    model
}

#[test]
fn lumped_etas_reproduce_the_occasion_model_to_every_derivative_order() {
    for case in cases() {
        let subject = case_subject(&case, &[1.0; 6]);
        let occasion = plan(&case.native);
        let lumped = plan(&lumped_twin(&case));
        assert!(!lumped.iov_lumped.is_empty(), "{}", case.label);
        // Values.
        let want = values(&occasion, &subject, &LATENT);
        let got: Vec<f64> = simulate_subject_with_iov_lumped(&lumped, &subject, &LATENT)
            .unwrap()
            .into_iter()
            .map(|p| p.prediction)
            .collect();
        assert_eq!(want.len(), got.len(), "{}", case.label);
        for (r, (a, b)) in want.iter().zip(&got).enumerate() {
            assert_close(
                *a,
                *b,
                1e-11,
                1e-13,
                &format!("{} lumped value[{r}]", case.label),
            );
        }
        // Gradient and Hessian over the same four coordinates.
        let reference = second_order(&occasion, &subject, &LATENT);
        let lumped_second =
            simulate_subject_with_iov_lumped_second_order_sensitivities(&lumped, &subject, &LATENT)
                .unwrap();
        for (r, (a, b)) in reference.iter().zip(&lumped_second).enumerate() {
            for i in 0..LATENT.len() {
                assert_close(
                    a.eta_gradient[i],
                    b.eta_gradient[i],
                    1e-9,
                    1e-11,
                    &format!("{} lumped gradient[{r}][{i}]", case.label),
                );
                for j in 0..LATENT.len() {
                    assert_close(
                        a.eta_hessian[i][j],
                        b.eta_hessian[i][j],
                        1e-8,
                        1e-10,
                        &format!("{} lumped hessian[{r}][{i}][{j}]", case.label),
                    );
                }
            }
        }
        // The joint `[fixed_log; eta]` block, and the first-order repack of it.
        let joint_reference = simulate_subject_occasion_aware_with_joint_sensitivities(
            &occasion,
            &subject,
            &schedule(&occasion, &subject),
            &LATENT,
            solver(),
        )
        .unwrap();
        let joint = simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
            &lumped, &subject, &LATENT,
        )
        .unwrap();
        let first_order =
            simulate_subject_with_iov_lumped_sensitivities(&lumped, &subject, &LATENT).unwrap();
        let p = lumped.fixed_parameter_ids.len();
        for (r, a) in joint_reference.iter().enumerate() {
            for k in 0..p {
                assert_close(
                    a.fixed_log_gradient[k],
                    joint[r].gradient[k],
                    1e-9,
                    1e-11,
                    &format!("{} lumped d/d log theta[{r}][{k}]", case.label),
                );
                assert_close(
                    a.fixed_log_gradient[k],
                    first_order[r].fixed_log_derivatives[k],
                    1e-9,
                    1e-11,
                    &format!("{} lumped first-order d/d log theta[{r}][{k}]", case.label),
                );
            }
            for i in 0..LATENT.len() {
                assert_close(
                    a.latent_gradient[i],
                    joint[r].gradient[p + i],
                    1e-9,
                    1e-11,
                    &format!("{} lumped joint latent[{r}][{i}]", case.label),
                );
            }
        }
    }
}

/// The lumped second-order pass against a finite difference of the lumped value pass: the two
/// share no derivative algebra with the occasion model they are compared to above.
#[test]
fn lumped_gradients_match_finite_differences_of_the_lumped_value_pass() {
    for case in cases() {
        let subject = case_subject(&case, &[1.0; 6]);
        let lumped = plan(&lumped_twin(&case));
        let value = |x: &[f64]| -> Vec<f64> {
            simulate_subject_with_iov_lumped(&lumped, &subject, x)
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect()
        };
        let second =
            simulate_subject_with_iov_lumped_second_order_sensitivities(&lumped, &subject, &LATENT)
                .unwrap();
        for i in 0..LATENT.len() {
            let fd = central(&value, &LATENT, i, 1e-5);
            for (r, fd) in fd.iter().enumerate() {
                assert_close(
                    second[r].eta_gradient[i],
                    *fd,
                    1e-6,
                    1e-7,
                    &format!("{} lumped d value[{r}]/d eta[{i}]", case.label),
                );
            }
        }
    }
}

/// The subject-level Laplace objective of a lumped model equals the joint Laplace objective of the
/// occasion model over the same four latent coordinates and the same prior.
#[test]
fn the_lumped_laplace_objective_matches_the_occasion_joint_laplace() {
    for case in cases() {
        let occasion = plan(&case.native);
        let lumped = plan(&lumped_twin(&case));
        let reference_subject = case_subject(&case, &[1.0; 6]);
        let typical = values(&occasion, &reference_subject, &[0.05, 0.0, 0.0, 0.0]);
        let observed: Vec<f64> = typical
            .iter()
            .enumerate()
            .map(|(i, v)| v * (1.0 + 0.04 * (i as f64 - 2.0)))
            .collect();
        let subject = case_subject(&case, &observed);
        // A gradient tolerance of 1e-3: the posterior is sharp (additive error far below the
        // 4% misfit), so a step's predicted gain falls under the resolution of the objective long
        // before the gradient reaches 1e-6, and the mode is already pinned to ~1e-9 by then.
        let joint = evaluate_subject_occasion_aware_laplace(
            &occasion,
            &subject,
            &schedule(&occasion, &subject),
            1e-3,
            200,
            solver(),
        )
        .unwrap();
        let population = mantra_data::SegmentedPopulation {
            subjects: vec![subject.clone()],
            total_records: subject.events.len(),
            declarations: Default::default(),
        };
        let evaluation = mantra_engine::evaluate_population(
            &lumped,
            &population,
            &mantra_model::RuntimePolicy {
                eta_tolerance: 1e-3,
                eta_max_iterations: 200,
                ..mantra_model::RuntimePolicy::default()
            },
        )
        .unwrap();
        let lumped_subject = &evaluation.subjects[0];
        assert!(
            lumped_subject.converged,
            "{}: lumped search |g| {:e} after {} iterations (eta {:?}); occasion converged {} |g| {:e} after {} (mode {:?})",
            case.label,
            lumped_subject.gradient_norm,
            lumped_subject.iterations,
            lumped_subject.eta,
            joint.converged,
            joint.gradient_norm,
            joint.iterations,
            joint.mode
        );
        for (i, (a, b)) in joint.mode.iter().zip(&lumped_subject.eta).enumerate() {
            assert_close(*a, *b, 1e-5, 1e-6, &format!("{} mode[{i}]", case.label));
        }
        assert_close(
            joint.conditional_nll,
            lumped_subject.conditional_nll,
            1e-7,
            1e-7,
            &format!("{} conditional nll", case.label),
        );
        assert_close(
            joint.laplace_nll,
            lumped_subject.laplace_nll,
            1e-7,
            1e-7,
            &format!("{} laplace nll", case.label),
        );
    }
}

// ---------------------------------------------------------------------------------------------
// State-dependent dosing (issue #99) under occasion draws on the same kernels: a dose's
// bioavailability `F = F0 / (1 + A_pre / D50)` is resolved from the compartment's pre-dose amount
// under the occasion in force at the dose's nominal record. The `generic_ode` twin of each case
// resolves the same rule in its own occasion loop, so values, gradients and Hessians are compared
// against that independent implementation; the derivative reaches the dose through the amount.
// ---------------------------------------------------------------------------------------------

fn with_saturating_bioavailability(model: &Value, compartment: &str) -> Value {
    let mut model = model.clone();
    let sm = &mut model["scientific_model"];
    sm["parameters"].as_array_mut().unwrap().extend([
        json!({"id": "F0", "value": 0.8, "unit": {"symbol": "1"}, "domain": "positive",
            "role": "structural"}),
        json!({"id": "D50", "value": 150.0, "unit": {"symbol": "mg"}, "domain": "positive",
            "role": "structural"}),
    ]);
    sm["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
        "id": "F_i", "unit": {"symbol": "1"},
        "expression": {"op": "divide", "numerator": {"op": "fixed", "id": "F0"},
            "denominator": {"op": "add", "args": [{"op": "constant", "value": 1.0},
                {"op": "divide", "numerator": {"op": "state", "id": compartment},
                    "denominator": {"op": "fixed", "id": "D50"}}]}}}));
    sm["dose_values"] = json!({"bioavailability": {"source": "individual", "id": "F_i"}});
    model
}

#[test]
fn a_state_dependent_dose_resolves_under_each_occasion_on_every_kernel() {
    let subject = subject();
    let mut checked = 0;
    for case in cases() {
        let Some(ode) = &case.ode else { continue };
        // A transit's bioavailability is the absorption model's own field, not a dose value.
        if case.label == "transit" {
            continue;
        }
        let (native_compartment, ode_compartment) = match case.label {
            "matrix_exponential" => ("Central", "Central"),
            _ => ("central", "Central"),
        };
        let native = plan(&with_saturating_bioavailability(
            &case.native,
            native_compartment,
        ));
        let twin = plan(&with_saturating_bioavailability(ode, ode_compartment));
        // The dose must actually depend on the state: with the rule off the predictions differ.
        let plain = values(&plan(&case.native), &subject, &LATENT);
        let rule = values(&native, &subject, &LATENT);
        assert!(
            plain
                .iter()
                .zip(&rule)
                .any(|(a, b)| (a - b).abs() > 1e-3 * a.abs()),
            "{}: the bioavailability rule changed nothing",
            case.label
        );
        let a = second_order(&native, &subject, &LATENT);
        let o = second_order(&twin, &subject, &LATENT);
        for (r, (x, y)) in a.iter().zip(&o).enumerate() {
            assert_close(
                x.prediction.prediction,
                y.prediction.prediction,
                1e-6,
                1e-9,
                &format!("{} dosed value[{r}]", case.label),
            );
            for i in 0..LATENT.len() {
                assert_close(
                    x.eta_gradient[i],
                    y.eta_gradient[i],
                    1e-5,
                    1e-8,
                    &format!("{} dosed gradient[{r}][{i}]", case.label),
                );
                for j in 0..LATENT.len() {
                    assert_close(
                        x.eta_hessian[i][j],
                        y.eta_hessian[i][j],
                        1e-4,
                        1e-7,
                        &format!("{} dosed hessian[{r}][{i}][{j}]", case.label),
                    );
                }
            }
        }
        checked += 1;
    }
    assert_eq!(checked, 3);
}

// ---------------------------------------------------------------------------------------------
// Transit absorption carries its in-flight dose across an occasion boundary.
// ---------------------------------------------------------------------------------------------

/// With the same occasion draw `c` in every occasion the ktr never changes, so the stage chain
/// must reproduce the ordinary closed-form convolution kernel of the same model at `eta + c`: two
/// unrelated algorithms (a dense matrix exponential over stage amounts, and a sum of Erlang
/// convolutions over the dose history) on a model whose doses are still in the chain at every
/// boundary.
#[test]
fn transit_with_equal_occasion_draws_reproduces_the_ordinary_kernel() {
    let case = cases().into_iter().find(|c| c.label == "transit").unwrap();
    let occasion = plan(&case.native);
    // The ordinary model: no occasion block, `ktr = KTR exp(ETA_KTR)`.
    let mut plain_document = case.native.clone();
    plain_document["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap()
        .retain(|b| b["id"] != "IOV");
    set_individual(
        &mut plain_document,
        "KTR_i",
        json!({"op": "multiply", "args": [{"op": "fixed", "id": "KTR"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KTR"}}]}),
    );
    let plain = plan(&plain_document);
    let subject = close_subject_observing(&[1.0; 6]);
    for (eta, c) in [(0.1, 0.0), (0.1, 0.35), (-0.2, -0.3)] {
        let staged = values(&occasion, &subject, &[eta, c, c, c]);
        let ordinary: Vec<f64> =
            mantra_engine::simulate_subject(&plain, &subject, &[eta + c], solver())
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect();
        assert_eq!(staged.len(), ordinary.len());
        for (r, (a, b)) in staged.iter().zip(&ordinary).enumerate() {
            assert_close(
                *a,
                *b,
                1e-9,
                1e-12,
                &format!("eta {eta}, draw {c}, record {r}"),
            );
        }
    }
    // The fixture really does leave absorbing doses at each boundary: unequal draws change the
    // later reads, so agreement above is not vacuous.
    let equal = values(&occasion, &subject, &[0.1, 0.2, 0.2, 0.2]);
    let unequal = values(&occasion, &subject, &[0.1, 0.2, -0.6, 0.2]);
    assert!(
        equal
            .iter()
            .zip(&unequal)
            .skip(2)
            .any(|(a, b)| (a - b).abs() > 1e-3 * a.abs()),
        "the occasion draws never mattered"
    );
}

/// A transit dose whose amount the model sources from the pre-dose central amount, `AMT / (1 +
/// A_pre / D50)`, resolved under the occasion in force at each dose's nominal record. The
/// `generic_ode` chain resolves the same rule in its own occasion loop.
#[test]
fn a_model_sourced_transit_dose_amount_is_resolved_under_each_occasion() {
    let case = cases().into_iter().find(|c| c.label == "transit").unwrap();
    let with_amount_rule = |model: &Value, compartment: &str| {
        let mut model = model.clone();
        let sm = &mut model["scientific_model"];
        sm["parameters"].as_array_mut().unwrap().extend([
            json!({"id": "AMT", "value": 300.0, "unit": {"symbol": "mg"}, "domain": "positive",
                "role": "structural"}),
            json!({"id": "D50", "value": 150.0, "unit": {"symbol": "mg"}, "domain": "positive",
                "role": "structural"}),
        ]);
        sm["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .push(json!({
            "id": "AMT_i", "unit": {"symbol": "mg"},
            "expression": {"op": "divide", "numerator": {"op": "fixed", "id": "AMT"},
                "denominator": {"op": "add", "args": [{"op": "constant", "value": 1.0},
                    {"op": "divide", "numerator": {"op": "state", "id": compartment},
                        "denominator": {"op": "fixed", "id": "D50"}}]}}}));
        sm["dose_values"] = json!({"amount": {"source": "individual", "id": "AMT_i"}});
        model
    };
    let native = plan(&with_amount_rule(&case.native, "central"));
    let twin = plan(&with_amount_rule(case.ode.as_ref().unwrap(), "Central"));
    let subject = timeline_dosed(
        [0.0, 1.5, 3.0],
        [0.7, 1.4, 2.0, 2.9, 3.6, 6.0],
        &[1.0; 6],
        None,
    );
    let a = second_order(&native, &subject, &LATENT);
    let o = second_order(&twin, &subject, &LATENT);
    assert_eq!(a.len(), o.len());
    // The rule acts: the later doses are smaller than the first because the chain is not empty.
    let fixed_amount = values(
        &plan(&case.native),
        &case_subject(&case, &[1.0; 6]),
        &LATENT,
    );
    assert!(
        a.iter()
            .zip(&fixed_amount)
            .any(|(x, y)| (x.prediction.prediction - y).abs() > 1e-3 * y.abs()),
        "the amount rule changed nothing"
    );
    for (r, (x, y)) in a.iter().zip(&o).enumerate() {
        assert_close(
            x.prediction.prediction,
            y.prediction.prediction,
            1e-6,
            1e-9,
            &format!("model-dosed value[{r}]"),
        );
        for i in 0..LATENT.len() {
            assert_close(
                x.eta_gradient[i],
                y.eta_gradient[i],
                1e-5,
                1e-8,
                &format!("model-dosed gradient[{r}][{i}]"),
            );
            for j in 0..LATENT.len() {
                assert_close(
                    x.eta_hessian[i][j],
                    y.eta_hessian[i][j],
                    1e-4,
                    1e-7,
                    &format!("model-dosed hessian[{r}][{i}][{j}]"),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Absorption-model dosing on `mammillary_linear`: each dose's kinetics are frozen at the occasion
// it was given in, and what is still in flight at a boundary continues into the next occasion's
// disposition. The oracle is a fine-step RK4 of the disposition driven by every dose's input
// written from its own frozen rate, lag and phase length, sharing nothing with the carry-over.
// ---------------------------------------------------------------------------------------------

const K_CL: f64 = 1.4;
const K_V: f64 = 12.0;
const K_FK0: f64 = 0.65;
const K_TK0: f64 = 2.5;
const K_KA: f64 = 0.45;
const K_TLAG: f64 = 0.6;
const K_F: f64 = 0.8;
const K_DOSES: [f64; 3] = [0.0, 2.0, 4.0];
const K_DOSE: f64 = 100.0;

fn k0ka_document() -> Value {
    let mut model = fixture("mammillary_k0ka");
    let sm = &mut model["scientific_model"];
    sm["random_effects"] = json!([
        {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
        {"id": "IOV", "effects": ["KAPPA_CL", "KAPPA_KA"], "covariance": [[0.04, 0.0], [0.0, 0.04]],
            "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                "before_first_boundary": "own_occasion"}}}
    ]);
    let times_exp = |base: &str, effects: &[&str]| {
        json!({"op": "multiply", "args": [{"op": "fixed", "id": base},
        {"op": "exp", "arg": if effects.len() == 1 {
            json!({"op": "random_effect", "id": effects[0]})
        } else {
            json!({"op": "add", "args": effects.iter()
                .map(|e| json!({"op": "random_effect", "id": e})).collect::<Vec<_>>()})
        }}]})
    };
    set_individual(&mut model, "CL_i", times_exp("CL", &["ETA_CL", "KAPPA_CL"]));
    set_individual(&mut model, "KA_i", times_exp("KA", &["KAPPA_KA"]));
    for (id, base) in [("TK0_i", "TK0"), ("TLAG_i", "TLAG")] {
        set_individual(&mut model, id, json!({"op": "fixed", "id": base}));
    }
    model
}

/// Central concentration at `t`: RK4 on `dA/dt = -CL_occ(t)/V A + input(t)`.
fn k0ka_reference(latent: &[f64], t_end: f64) -> f64 {
    let (eta, kcl, kka) = (
        latent[0],
        |g: usize| latent[1 + 2 * g],
        |g: usize| latent[2 + 2 * g],
    );
    let occasion = |t: f64| {
        K_DOSES
            .iter()
            .filter(|d| **d <= t)
            .count()
            .saturating_sub(1)
    };
    let input = |t: f64| -> f64 {
        let mut total = 0.0;
        for (d, td) in K_DOSES.iter().enumerate() {
            let ka = K_KA * math::exp(kka(d));
            let start = td + K_TLAG;
            let delivered = K_F * K_DOSE;
            if t > start && t < start + K_TK0 {
                total += delivered * K_FK0 / K_TK0;
            }
            if t > start + K_TK0 {
                total += delivered * (1.0 - K_FK0) * ka * math::exp(-ka * (t - start - K_TK0));
            }
        }
        total
    };
    let rhs = |t: f64, a: f64| -> f64 {
        let g = occasion(t);
        -K_CL * math::exp(eta + kcl(g)) / K_V * a + input(t)
    };
    let (mut a, mut t) = (0.0, 0.0);
    let h: f64 = 1e-4;
    while t < t_end - 1e-12 {
        let step = h.min(t_end - t);
        let k1 = rhs(t, a);
        let k2 = rhs(t + step / 2.0, a + step / 2.0 * k1);
        let k3 = rhs(t + step / 2.0, a + step / 2.0 * k2);
        let k4 = rhs(t + step, a + step * k3);
        a += step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        t += step;
    }
    a / K_V
}

#[test]
fn absorption_model_doses_keep_their_kinetics_and_carry_what_is_in_flight() {
    let model = plan(&k0ka_document());
    let doses: Vec<EventRecord> = K_DOSES
        .iter()
        .enumerate()
        .map(|(i, t)| {
            record(
                2 * i,
                *t,
                EventKind::Dose {
                    administration: DoseAdministration::Extravascular,
                    amount: Some(K_DOSE),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            )
        })
        .collect();
    let observation_times = [0.5, 1.2, 1.9, 2.5, 3.3, 3.9, 4.4, 5.5, 7.0, 10.0, 14.0];
    let mut records = Vec::new();
    for (i, d) in doses.into_iter().enumerate() {
        records.push(d);
        let _ = i;
    }
    for (i, t) in observation_times.iter().enumerate() {
        records.push(record(10 + i, *t, EventKind::Observation { value: 1.0 }));
    }
    let subject = compile_events(&records).unwrap().subjects.remove(0);
    // [eta; kappa_CL_0, kappa_KA_0; ...]
    let latent = [0.1, 0.3, -0.4, -0.2, 0.5, 0.15, -0.3];
    let got = values(&model, &subject, &latent);
    assert_eq!(got.len(), observation_times.len());
    for (r, t) in observation_times.iter().enumerate() {
        let want = k0ka_reference(&latent, *t);
        assert_close(got[r], want, 1e-4, 1e-7, &format!("k0ka value at t = {t}"));
    }
    // A boundary mid-flight matters: changing only the first occasion's KA must not move reads
    // before the first dose's absorption has begun to differ, but must move later ones through the
    // dose's frozen rate (and changing the *second* occasion's KA must leave the first dose's
    // contribution untouched, which the reference above already encodes).
    let other = values(&model, &subject, &[0.1, 0.3, 0.9, -0.2, 0.5, 0.15, -0.3]);
    assert!((other[8] - got[8]).abs() > 1e-4 * got[8].abs());
    // Derivatives against finite differences of the value pass.
    let sensitivities = second_order(&model, &subject, &latent);
    let value = |x: &[f64]| values(&model, &subject, x);
    for i in 0..latent.len() {
        let fd = central(&value, &latent, i, 1e-5);
        for (r, fd) in fd.iter().enumerate() {
            assert_close(
                sensitivities[r].eta_gradient[i],
                *fd,
                1e-6,
                1e-7,
                &format!("k0ka d value[{r}]/d latent[{i}]"),
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Issue #92: the matrix-exponential backend of `mammillary_linear` under occasions. The backend is
// forced onto the plans above, whose analytical results the oracles there check; it must give
// the same values, gradients and Hessians across every boundary, for central dosing and for an
// absorption history carried over a boundary mid-flight.
// ---------------------------------------------------------------------------------------------

fn assert_same_second_order(
    label: &str,
    analytical: &ExecutableModelPlan,
    subject: &SubjectEvents,
    latent: &[f64],
) {
    let exponential = analytical
        .with_mammillary_backend(mantra_model::CompiledMammillaryBackend::MatrixExponential)
        .unwrap();
    let a = second_order(analytical, subject, latent);
    let b = second_order(&exponential, subject, latent);
    assert_eq!(a.len(), b.len(), "{label}");
    for (r, (x, y)) in a.iter().zip(&b).enumerate() {
        let what = format!("{label} record {r}");
        assert_close(
            y.prediction.prediction,
            x.prediction.prediction,
            1e-10,
            1e-13,
            &format!("{what} value"),
        );
        for i in 0..latent.len() {
            assert_close(
                y.eta_gradient[i],
                x.eta_gradient[i],
                1e-9,
                1e-12,
                &format!("{what} d/d latent[{i}]"),
            );
            for j in 0..latent.len() {
                assert_close(
                    y.eta_hessian[i][j],
                    x.eta_hessian[i][j],
                    1e-8,
                    1e-11,
                    &format!("{what} d2/d latent[{i}]d[{j}]"),
                );
            }
        }
    }
}

#[test]
fn the_matrix_exponential_mammillary_backend_carries_state_across_occasions() {
    let case = cases()
        .into_iter()
        .find(|case| case.label == "mammillary")
        .unwrap();
    let subject = case_subject(&case, &[1.0; 6]);
    assert_same_second_order("mammillary", &plan(&case.native), &subject, &LATENT);

    // An absorption history across three occasions: the K0KA doses of
    // `absorption_model_doses_keep_their_kinetics_and_carry_what_is_in_flight`, whose analytical
    // values that test holds to an RK4 reference; the backend is held to that reference too.
    let model = plan(&k0ka_document());
    let mut records: Vec<EventRecord> = K_DOSES
        .iter()
        .enumerate()
        .map(|(i, t)| {
            record(
                2 * i,
                *t,
                EventKind::Dose {
                    administration: DoseAdministration::Extravascular,
                    amount: Some(K_DOSE),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            )
        })
        .collect();
    let observation_times = [0.5, 1.2, 1.9, 2.5, 3.3, 3.9, 4.4, 5.5, 7.0, 10.0, 14.0];
    for (i, t) in observation_times.iter().enumerate() {
        records.push(record(10 + i, *t, EventKind::Observation { value: 1.0 }));
    }
    let subject = compile_events(&records).unwrap().subjects.remove(0);
    let latent = [0.1, 0.3, -0.4, -0.2, 0.5, 0.15, -0.3];
    let exponential = model
        .with_mammillary_backend(mantra_model::CompiledMammillaryBackend::MatrixExponential)
        .unwrap();
    for (got, t) in values(&exponential, &subject, &latent)
        .iter()
        .zip(observation_times)
    {
        assert_close(
            *got,
            k0ka_reference(&latent, t),
            1e-4,
            1e-7,
            &format!("k0ka value at t = {t}"),
        );
    }
    assert_same_second_order("k0ka", &model, &subject, &latent);
}
