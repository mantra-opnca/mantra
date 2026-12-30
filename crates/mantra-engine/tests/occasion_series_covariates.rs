//! Issue #245: series-backed (time-varying) covariates under occasion-level execution.
//!
//! The occasion drive reseeds a pair's parameters at occasion boundaries; a covariate breakpoint is
//! a second kind of boundary that reseeds the *same* pair under the new value. Execution must
//! integrate to the breakpoint on the outgoing coefficients and continue from the same state.
//!
//! The independent oracle is a hand-written piecewise closed form for the IV-bolus
//! one-compartment model, no kernel code involved:
//!
//! ```text
//!   CL(t) = CL (WT(t)/70)^theta exp(eta + kappa_g),  A decays with CL/V through each segment,
//!   A(t_dose+) = A(t_dose-) + D,  g = occasion of the last dose.
//! ```
//!
//! Its derivatives are central finite differences of that closed form. Two wrong implementations
//! are built from the same function as negative controls and must disagree: one drops every
//! breakpoint after t = 0, one freezes the covariate at its value on entry to each occasion (the
//! "reseed at occasion boundaries only" behaviour this issue replaces).
//!
//! WT changes at t = 6 (inside occasion 0), t = 12 (exactly on the boundary the second dose opens)
//! and t = 30 (inside occasion 2), so a breakpoint ordering bug at a boundary is exercised too.

// Index loops over `(record, coordinate)` pairs read as the maths they check.
#![allow(clippy::needless_range_loop)]
use mantra_types::math;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::block_elimination::{
    evaluate_subject_occasion_aware_block_elimination, BlockSearchDirection,
};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_engine::iov_lumped::{
    simulate_subject_with_iov_lumped,
    simulate_subject_with_iov_lumped_joint_derivatives_through_order,
    simulate_subject_with_iov_lumped_second_order_sensitivities,
};
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace, simulate_subject_occasion_aware,
    simulate_subject_occasion_aware_with_joint_sensitivities,
    simulate_subject_occasion_aware_with_period,
    simulate_subject_occasion_aware_with_second_order_sensitivities,
    simulate_subject_occasion_aware_with_second_order_sensitivities_and_period,
};
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use serde_json::{json, Value};

const CL: f64 = 4.0;
const V: f64 = 20.0;
const THETA: f64 = 0.75;
const FORM_B_FACTOR: f64 = 1.8;
const DOSE: f64 = 100.0;
const DOSES: [f64; 3] = [0.0, 12.0, 24.0];
const OBS: [f64; 10] = [3.0, 6.0, 9.0, 11.9, 12.5, 18.0, 24.5, 27.0, 31.0, 36.0];
const LATENT: [f64; 4] = [0.15, 0.3, -0.35, 0.2];

/// A covariate series and how it scales clearance. Time 12 coincides with the second dose.
#[derive(Clone, Copy)]
struct Scenario {
    /// `(time, raw value)`; a categorical level is `0.0` (`A`) or `1.0` (`B`).
    changes: &'static [(f64, f64)],
    categorical: bool,
}

/// WT changes at t = 6 (inside occasion 0), t = 12 (the boundary the second dose opens) and
/// t = 30 (inside occasion 2).
const WEIGHT: Scenario = Scenario {
    changes: &[(0.0, 50.0), (6.0, 80.0), (12.0, 65.0), (30.0, 90.0)],
    categorical: false,
};
const FORMULATION: Scenario = Scenario {
    changes: &[(0.0, 0.0), (6.0, 1.0), (12.0, 0.0), (30.0, 1.0)],
    categorical: true,
};

impl Scenario {
    fn multiplier(self, raw: f64, theta: f64) -> f64 {
        if self.categorical {
            if raw > 0.5 {
                FORM_B_FACTOR
            } else {
                1.0
            }
        } else {
            math::powf(raw / 70.0, theta)
        }
    }

    fn series(self) -> &'static str {
        if self.categorical {
            "FORM"
        } else {
            "WT"
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Imputation {
    StepForward,
    StepBackward,
    /// Linear interpolation. A closed-form kernel has no continuously varying coefficient, so it
    /// reads the interpolant at the start of each segment between consecutive records; the ODE
    /// kernel reads it continuously (`oracle_continuous`).
    Smooth,
}

impl Imputation {
    fn declared(self) -> Value {
        match self {
            Self::StepForward => json!("step_forward"),
            Self::StepBackward => json!("step_backward"),
            Self::Smooth => json!({"smooth": {"curve": "linear"}}),
        }
    }

    /// The covariate in force at `t`.
    fn at(self, scenario: Scenario, t: f64) -> f64 {
        let c = scenario.changes;
        match self {
            Self::StepForward => c.iter().rfind(|(time, _)| *time <= t).unwrap().1,
            // `v_i` governs `[t_{i-1}, t_i)`; the last value governs from `t_{n-1}` on.
            Self::StepBackward => {
                c.iter()
                    .find(|(time, _)| *time > t)
                    .unwrap_or(&c[c.len() - 1])
                    .1
            }
            Self::Smooth => {
                if t >= c[c.len() - 1].0 {
                    return c[c.len() - 1].1;
                }
                let i = c.iter().rposition(|(time, _)| *time <= t).unwrap();
                let ((t0, v0), (t1, v1)) = (c[i], c[i + 1]);
                v0 + (v1 - v0) * (t - t0) / (t1 - t0)
            }
        }
    }
}

fn fixture(path: &str) -> Value {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/");
    serde_json::from_slice(&std::fs::read(format!("{root}{path}.model.json")).unwrap()).unwrap()
}

/// A kernel's oracle fixture with an occasion-level kappa on clearance:
/// `CL_i = CL x covariate multiplier x exp(eta + kappa)`, the covariate declared with
/// `imputation`.
fn model(name: &str, scenario: Scenario, imputation: Imputation) -> Value {
    let mut model = if scenario.categorical {
        // Only the one-compartment categorical fixture exists; the other kernels reuse its
        // individual-parameter structure through the weight fixtures below.
        let mut base = fixture(&format!("covariates_time_varying/fixtures/{name}"));
        base["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .push(
                json!({"id": "FORM_B_FACTOR", "value": FORM_B_FACTOR, "unit": {"symbol": "1"},
                "domain": "positive", "role": "structural"}),
            );
        base
    } else {
        fixture(&format!("covariates_time_varying/fixtures/{name}"))
    };
    let scientific = &mut model["scientific_model"];
    scientific["random_effects"].as_array_mut().unwrap().push(
        json!({"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
            "level": {"occasion": {"trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}),
    );
    let multiplier = if scenario.categorical {
        json!({"op": "categorical_condition", "covariate": "FORM", "equal_to": "A",
            "then": {"op": "constant", "value": 1.0},
            "otherwise": {"op": "fixed", "id": "FORM_B_FACTOR"}})
    } else {
        json!({"op": "pow",
            "base": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                "denominator": {"op": "constant", "value": 70.0}},
            "exponent": {"op": "fixed", "id": "THETA_ALLO"}})
    };
    for p in scientific["individual_parameters"].as_array_mut().unwrap() {
        if p["id"] == "CL_i" {
            p["expression"] = json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"}, multiplier,
                {"op": "exp", "arg": {"op": "add", "args": [
                    {"op": "random_effect", "id": "ETA_CL"},
                    {"op": "random_effect", "id": "KAPPA_CL"}]}}]});
        }
    }
    scientific["covariates"] =
        json!([{"id": scenario.series(), "imputation": imputation.declared()}]);
    model
}

fn events(scenario: Scenario) -> Value {
    events_scaled(scenario, 1.0)
}

/// [`events`] with the observed values multiplied by `scale` (the ODE fixture predicts amounts).
fn events_scaled(scenario: Scenario, scale: f64) -> Value {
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
    for &(time, raw) in scenario.changes {
        let value = if scenario.categorical {
            json!(if raw > 0.5 { "B" } else { "A" })
        } else {
            json!(raw)
        };
        push(
            time,
            0,
            json!({"kind": "series_event", "series": scenario.series(), "value": value}),
        );
    }
    for time in DOSES {
        push(
            time,
            1,
            json!({"kind": "dose", "administration": "iv", "amount": DOSE}),
        );
    }
    // Data near the model's own prediction (a fixed wiggle on the weight-driven closed form), so a
    // Laplace search starts from a well-posed problem.
    let truth = oracle(&LATENT, WEIGHT, Imputation::StepForward, Wrong::None);
    for (i, time) in OBS.iter().enumerate() {
        let value = scale * truth[i] * (1.0 + 0.05 * math::sin(i as f64 + 1.0));
        push(*time, 2, json!({"kind": "observation", "value": value}));
    }
    let value = if scenario.categorical {
        json!({"type": "categorical", "levels": ["A", "B"]})
    } else {
        json!({"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0})
    };
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": scenario.series(), "value": value, "missingness": {"policy": "forbidden"}}],
        "records": records
    })
}

fn bound(
    model: &Value,
    scenario: Scenario,
) -> (ExecutableModelPlan, SubjectEvents, SubjectOccasionSchedule) {
    bound_scaled(model, scenario, 1.0)
}

fn bound_scaled(
    model: &Value,
    scenario: Scenario,
    scale: f64,
) -> (ExecutableModelPlan, SubjectEvents, SubjectOccasionSchedule) {
    let plan = load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document =
        load_event_document(&serde_json::to_vec(&events_scaled(scenario, scale)).unwrap())
            .unwrap()
            .document;
    let population = compile_event_document(&document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    let subject = population.subjects[0].clone();
    let schedule = build_subject_schedule(
        plan.occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap(),
        &subject,
    )
    .unwrap();
    (plan, subject, schedule)
}

#[derive(Clone, Copy, PartialEq)]
enum Wrong {
    /// The correct closed form.
    None,
    /// Every breakpoint after t = 0 dropped.
    DropBreakpoints,
    /// The covariate read once at each occasion's opening dose and held for the occasion.
    FreezeAtOccasionEntry,
}

/// Concentrations at `OBS` by the piecewise closed form: the interval between consecutive records
/// (covariate changes, doses and observations alike) decays under the clearance in force at its
/// start.
fn oracle(latent: &[f64], scenario: Scenario, imputation: Imputation, wrong: Wrong) -> Vec<f64> {
    oracle_at(latent, scenario, imputation, wrong, CL, THETA)
}

/// [`oracle`] at fixed effects `cl` and `theta`, for the fixed-effect block of the joint pass.
fn oracle_at(
    latent: &[f64],
    scenario: Scenario,
    imputation: Imputation,
    wrong: Wrong,
    cl_typical: f64,
    theta: f64,
) -> Vec<f64> {
    let (eta, kappa) = (latent[0], &latent[1..]);
    oracle_with_shift(
        |dose| eta + kappa[dose],
        scenario,
        imputation,
        wrong,
        cl_typical,
        theta,
    )
}

/// The closed form with `log_shift(d)` the random-effect sum acting on clearance from the `d`-th
/// dose (0-based) until the next one.
fn oracle_with_shift(
    log_shift: impl Fn(usize) -> f64,
    scenario: Scenario,
    imputation: Imputation,
    wrong: Wrong,
    cl_typical: f64,
    theta: f64,
) -> Vec<f64> {
    #[derive(Clone, Copy)]
    enum Kind {
        Change,
        Dose,
        Obs,
    }
    let mut timeline: Vec<(f64, u8, Kind)> = Vec::new();
    timeline.extend(scenario.changes.iter().map(|&(t, _)| (t, 0, Kind::Change)));
    timeline.extend(DOSES.iter().map(|&t| (t, 1, Kind::Dose)));
    timeline.extend(OBS.iter().map(|&t| (t, 2, Kind::Obs)));
    timeline.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let initial = imputation.at(scenario, 0.0);
    let (mut amount, mut at, mut dose) = (0.0_f64, 0.0_f64, None::<usize>);
    let mut frozen = initial;
    let mut out = Vec::new();
    for (time, _, kind) in timeline {
        if let Some(d) = dose {
            let raw = match wrong {
                Wrong::None => imputation.at(scenario, at),
                Wrong::DropBreakpoints => initial,
                Wrong::FreezeAtOccasionEntry => frozen,
            };
            let cl = cl_typical * scenario.multiplier(raw, theta) * math::exp(log_shift(d));
            amount *= math::exp(-cl / V * (time - at));
        }
        at = time;
        match kind {
            Kind::Change => {}
            Kind::Dose => {
                dose = Some(dose.map_or(0, |d| d + 1));
                amount += DOSE;
                frozen = imputation.at(scenario, time);
            }
            Kind::Obs => out.push(amount / V),
        }
    }
    out
}

/// The continuous-time oracle for a smooth covariate on the ODE kernel: classical RK4 on
/// `dA/dt = -CL(t)/V A` with the interpolant read at every stage, restarted at each record.
fn oracle_continuous(latent: &[f64], scenario: Scenario) -> Vec<f64> {
    let (eta, kappa) = (latent[0], &latent[1..]);
    let mut timeline: Vec<(f64, u8, bool)> = Vec::new();
    timeline.extend(DOSES.iter().map(|&t| (t, 1, true)));
    timeline.extend(OBS.iter().map(|&t| (t, 2, false)));
    timeline.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let (mut amount, mut at, mut group) = (0.0_f64, 0.0_f64, None::<usize>);
    let mut out = Vec::new();
    for (time, _, is_dose) in timeline {
        if let Some(g) = group {
            let rate = |t: f64, a: f64| {
                let cl = CL
                    * scenario.multiplier(Imputation::Smooth.at(scenario, t), THETA)
                    * math::exp(eta + kappa[g]);
                -cl / V * a
            };
            let steps = ((time - at) / 0.002).ceil().max(1.0) as usize;
            let h = (time - at) / steps as f64;
            for step in 0..steps {
                let t = at + step as f64 * h;
                let k1 = rate(t, amount);
                let k2 = rate(t + h / 2.0, amount + h / 2.0 * k1);
                let k3 = rate(t + h / 2.0, amount + h / 2.0 * k2);
                let k4 = rate(t + h, amount + h * k3);
                amount += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            }
        }
        at = time;
        if is_dose {
            group = Some(group.map_or(0, |g| g + 1));
            amount += DOSE;
        } else {
            out.push(amount / V);
        }
    }
    out
}

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn values(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    sch: &SubjectOccasionSchedule,
) -> Vec<f64> {
    simulate_subject_occasion_aware(plan, subject, sch, &LATENT, solver())
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect()
}

fn scaled(values: &[f64], factor: f64) -> Vec<f64> {
    values.iter().map(|v| v * factor).collect()
}

fn max_rel(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs() / y.abs().max(1e-12))
        .fold(0.0, f64::max)
}

/// Central-difference gradient and Hessian of `f` at `LATENT`, one output per observation.
fn fd_derivatives(f: impl Fn(&[f64]) -> Vec<f64>) -> (Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>) {
    let n = LATENT.len();
    let (h1, h2) = (1e-5, 1e-3);
    let shifted = |i: usize, di: f64, j: usize, dj: f64| {
        let mut x = LATENT;
        x[i] += di;
        x[j] += dj;
        f(&x)
    };
    let m = OBS.len();
    let mut grad = vec![vec![0.0; n]; m];
    let mut hess = vec![vec![vec![0.0; n]; n]; m];
    for i in 0..n {
        let (p, q) = (shifted(i, h1, i, 0.0), shifted(i, -h1, i, 0.0));
        for r in 0..m {
            grad[r][i] = (p[r] - q[r]) / (2.0 * h1);
        }
        for j in 0..n {
            let (pp, pm) = (shifted(i, h2, j, h2), shifted(i, h2, j, -h2));
            let (mp, mm) = (shifted(i, -h2, j, h2), shifted(i, -h2, j, -h2));
            for r in 0..m {
                hess[r][i][j] = (pp[r] - pm[r] - mp[r] + mm[r]) / (4.0 * h2 * h2);
            }
        }
    }
    (grad, hess)
}

/// `(model fixture, value tolerance, gradient tolerance, hessian tolerance, prediction scale)`.
/// The mammillary fixture's peripheral leaks at 1e-9 L/h; the ODE kernel is a numerical solve and
/// its fixture predicts the central *amount* (`V` times the concentration the others predict).
const KERNELS: [(&str, f64, f64, f64, f64); 3] = [
    ("oracle_one_compartment_linear", 1e-10, 1e-6, 1e-4, 1.0),
    ("oracle_mammillary_linear", 1e-6, 1e-6, 1e-4, 1.0),
    ("oracle_generic_ode", 1e-5, 1e-4, 1e-3, V),
];

const STEP_IMPUTATIONS: [Imputation; 2] = [Imputation::StepForward, Imputation::StepBackward];

#[test]
fn value_matches_the_piecewise_closed_form_on_every_kernel_and_step_imputation() {
    for imputation in STEP_IMPUTATIONS {
        let truth = oracle(&LATENT, WEIGHT, imputation, Wrong::None);
        for (name, tolerance, _, _, scale) in KERNELS {
            let (plan, subject, sch) = bound(&model(name, WEIGHT, imputation), WEIGHT);
            let got = values(&plan, &subject, &sch);
            let error = max_rel(&got, &scaled(&truth, scale));
            assert!(error < tolerance, "{name}: relative error {error:e}");
        }
    }
}

#[test]
fn a_smooth_covariate_is_resampled_per_record_by_the_closed_form_kernels() {
    let truth = oracle(&LATENT, WEIGHT, Imputation::Smooth, Wrong::None);
    for (name, tolerance, _, _, scale) in &KERNELS[..2] {
        let (plan, subject, sch) = bound(&model(name, WEIGHT, Imputation::Smooth), WEIGHT);
        let got = values(&plan, &subject, &sch);
        let error = max_rel(&got, &scaled(&truth, *scale));
        assert!(error < *tolerance, "{name}: relative error {error:e}");
    }
}

#[test]
fn a_smooth_covariate_is_integrated_continuously_by_the_ode_kernel() {
    let truth = scaled(&oracle_continuous(&LATENT, WEIGHT), V);
    let name = "oracle_generic_ode";
    let (plan, subject, sch) = bound(&model(name, WEIGHT, Imputation::Smooth), WEIGHT);
    let got = values(&plan, &subject, &sch);
    let error = max_rel(&got, &truth);
    assert!(error < 1e-5, "relative error {error:e}");
    // The closed-form resampling is a different, coarser approximation of the same interpolant:
    // the continuous solve must not coincide with it, or the ODE path is not reading `Smooth`
    // continuously at all.
    let resampled = scaled(&oracle(&LATENT, WEIGHT, Imputation::Smooth, Wrong::None), V);
    assert!(max_rel(&got, &resampled) > 1e-4);
}

#[test]
fn a_series_backed_categorical_covariate_reseeds_at_its_level_changes() {
    // `categorical_condition` is reached on the one-compartment and mammillary kernels.
    let truth = oracle(&LATENT, FORMULATION, Imputation::StepForward, Wrong::None);
    for (name, tolerance, _, _, scale) in &KERNELS[..2] {
        let (plan, subject, sch) = bound(
            &model(name, FORMULATION, Imputation::StepForward),
            FORMULATION,
        );
        let got = values(&plan, &subject, &sch);
        let error = max_rel(&got, &scaled(&truth, *scale));
        assert!(error < *tolerance, "{name}: relative error {error:e}");
    }
}

#[test]
fn the_wrong_implementations_are_distinguishable_from_the_correct_one() {
    // The negative controls only mean something if the data separates them from the truth, and
    // the engine must sit on the correct side of every one of them.
    for imputation in STEP_IMPUTATIONS {
        let truth = oracle(&LATENT, WEIGHT, imputation, Wrong::None);
        for wrong in [Wrong::DropBreakpoints, Wrong::FreezeAtOccasionEntry] {
            let error = max_rel(&oracle(&LATENT, WEIGHT, imputation, wrong), &truth);
            assert!(error > 1e-2, "control is not discriminating: {error:e}");
        }
        for (name, tolerance, _, _, scale) in KERNELS {
            let (plan, subject, sch) = bound(&model(name, WEIGHT, imputation), WEIGHT);
            let got = values(&plan, &subject, &sch);
            for wrong in [Wrong::DropBreakpoints, Wrong::FreezeAtOccasionEntry] {
                let wrong_values = scaled(&oracle(&LATENT, WEIGHT, imputation, wrong), scale);
                assert!(
                    max_rel(&got, &wrong_values) > 1e3 * tolerance,
                    "{name} agrees with a wrong implementation"
                );
            }
        }
    }
}

#[test]
fn second_order_gradient_and_hessian_match_finite_differences_of_the_closed_form() {
    for imputation in STEP_IMPUTATIONS {
        let (grad, hess) = fd_derivatives(|x| oracle(x, WEIGHT, imputation, Wrong::None));
        for (name, _, grad_tolerance, hess_tolerance, scale) in KERNELS {
            let (plan, subject, sch) = bound(&model(name, WEIGHT, imputation), WEIGHT);
            let pass = simulate_subject_occasion_aware_with_second_order_sensitivities(
                &plan,
                &subject,
                &sch,
                &LATENT,
                solver(),
            )
            .unwrap();
            assert_eq!(pass.len(), OBS.len());
            for (r, record) in pass.iter().enumerate() {
                for i in 0..LATENT.len() {
                    let expected = scale * grad[r][i];
                    assert!(
                        (record.eta_gradient[i] - expected).abs()
                            / expected.abs().max(1e-3 * scale)
                            < grad_tolerance,
                        "{name} record {r} d/d{i}: {} vs {expected}",
                        record.eta_gradient[i],
                    );
                    for j in 0..LATENT.len() {
                        let expected = scale * hess[r][i][j];
                        assert!(
                            (record.eta_hessian[i][j] - expected).abs()
                                / expected.abs().max(1e-3 * scale)
                                < hess_tolerance,
                            "{name} record {r} d2/d{i}d{j}: {} vs {expected}",
                            record.eta_hessian[i][j],
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn smooth_and_categorical_derivatives_match_finite_differences_of_the_value_pass() {
    // No closed form for the ODE's continuous smooth covariate beyond the RK4 oracle, so the
    // derivative check there is the second-order pass against central differences of the
    // value-only pass of the *same* kernel (one algorithm differentiated against the value it
    // differentiates), with the value itself anchored to the oracle above.
    let cases: [(&str, Scenario, Imputation); 3] = [
        ("oracle_generic_ode", WEIGHT, Imputation::Smooth),
        (
            "oracle_one_compartment_linear",
            FORMULATION,
            Imputation::StepForward,
        ),
        (
            "oracle_mammillary_linear",
            FORMULATION,
            Imputation::StepForward,
        ),
    ];
    for (name, scenario, imputation) in cases {
        let (plan, subject, sch) = bound(&model(name, scenario, imputation), scenario);
        let (grad, _) = fd_derivatives(|x| {
            simulate_subject_occasion_aware(&plan, &subject, &sch, x, solver())
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect()
        });
        let pass = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &plan,
            &subject,
            &sch,
            &LATENT,
            solver(),
        )
        .unwrap();
        for (r, record) in pass.iter().enumerate() {
            for i in 0..LATENT.len() {
                let scale = grad[r][i].abs().max(1e-3);
                assert!(
                    (record.eta_gradient[i] - grad[r][i]).abs() / scale < 1e-4,
                    "{name} record {r} d/d{i}: {} vs {}",
                    record.eta_gradient[i],
                    grad[r][i]
                );
            }
        }
    }
}

// --------------------------------------------------------------------------------------------
// iov_lumped: the same occasions as a masked sum of group etas
// --------------------------------------------------------------------------------------------

/// `CL_i = CL x covariate multiplier x exp(eta_CL + eta_CL_1 + eta_CL_2 + eta_CL_3)`, where the
/// `iov_lumped` masking leaves only the active occasion's own group eta in the sum, so the lumped
/// eta `[ETA_CL, ETA_CL_1..3]` is exactly `LATENT` and the same closed form is the oracle.
fn lumped_model(name: &str, scenario: Scenario, imputation: Imputation) -> Value {
    let mut model = model(name, scenario, imputation);
    let scientific = &mut model["scientific_model"];
    let etas = ["ETA_CL", "ETA_CL_1", "ETA_CL_2", "ETA_CL_3"];
    scientific["random_effects"] = json!([{"id": "IIV", "effects": etas,
        "covariance": [[0.09, 0.0, 0.0, 0.0], [0.0, 0.03, 0.0, 0.0],
                       [0.0, 0.0, 0.03, 0.0], [0.0, 0.0, 0.0, 0.03]],
        "structure": {"kind": "block_diagonal", "blocks": [
            ["ETA_CL"], ["ETA_CL_1"], ["ETA_CL_2"], ["ETA_CL_3"]]}}]);
    scientific["iov_lumped"] = json!([{"id": "CL_IOV", "parameter": "CL_i",
        "rule": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                 "before_first_boundary": "own_occasion"},
        "max_groups": 3, "group_etas": ["ETA_CL_1", "ETA_CL_2", "ETA_CL_3"]}]);
    for p in scientific["individual_parameters"].as_array_mut().unwrap() {
        if p["id"] == "CL_i" {
            let multiplier = p["expression"]["args"][1].clone();
            p["expression"] = json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"}, multiplier,
                {"op": "exp", "arg": {"op": "add", "args":
                    etas.iter().map(|id| json!({"op": "random_effect", "id": id}))
                        .collect::<Vec<_>>()}}]});
        }
    }
    model
}

fn lumped_plan(model: &Value, scenario: Scenario) -> (ExecutableModelPlan, SubjectEvents) {
    let plan = load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(&serde_json::to_vec(&events(scenario)).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population.subjects[0].clone())
}

/// The lumped kernels this issue covers: one-compartment (its own lumped loop) and mammillary
/// (through the closed-form kernel loops).
const LUMPED: [(&str, f64, f64, f64, f64); 2] = [
    ("oracle_one_compartment_linear", 1e-10, 1e-6, 1e-4, 1.0),
    ("oracle_mammillary_linear", 1e-6, 1e-6, 1e-4, 1.0),
];

#[test]
fn iov_lumped_execution_threads_series_covariates_at_every_derivative_order() {
    for imputation in STEP_IMPUTATIONS {
        let truth = oracle(&LATENT, WEIGHT, imputation, Wrong::None);
        let (grad, hess) = fd_derivatives(|x| oracle(x, WEIGHT, imputation, Wrong::None));
        for (name, value_tolerance, grad_tolerance, hess_tolerance, _) in LUMPED {
            let (plan, subject) = lumped_plan(&lumped_model(name, WEIGHT, imputation), WEIGHT);
            let p = plan.fixed_parameter_ids.len();
            let got: Vec<f64> = simulate_subject_with_iov_lumped(&plan, &subject, &LATENT)
                .unwrap()
                .into_iter()
                .map(|r| r.prediction)
                .collect();
            let error = max_rel(&got, &truth);
            assert!(error < value_tolerance, "{name} lumped value: {error:e}");

            let second = simulate_subject_with_iov_lumped_second_order_sensitivities(
                &plan, &subject, &LATENT,
            )
            .unwrap();
            let higher = simulate_subject_with_iov_lumped_joint_derivatives_through_order(
                &plan,
                &subject,
                &LATENT,
                3,
                GradingPolicy::Dense,
                None,
            )
            .unwrap();
            for r in 0..OBS.len() {
                for i in 0..LATENT.len() {
                    let tolerance = grad_tolerance * grad[r][i].abs().max(1e-3);
                    assert!(
                        (second[r].eta_gradient[i] - grad[r][i]).abs() < tolerance,
                        "{name} second-order d/d{i} record {r}"
                    );
                    assert!(
                        (higher[r].dual.d1[p + i] - grad[r][i]).abs() < tolerance,
                        "{name} higher-order d/d{i} record {r}"
                    );
                    for j in 0..LATENT.len() {
                        let tolerance = hess_tolerance * hess[r][i][j].abs().max(1e-3);
                        assert!(
                            (second[r].eta_hessian[i][j] - hess[r][i][j]).abs() < tolerance,
                            "{name} second-order d2/d{i}d{j} record {r}"
                        );
                        assert!(
                            (higher[r].dual.d2[p + i][p + j] - hess[r][i][j]).abs() < tolerance,
                            "{name} higher-order d2/d{i}d{j} record {r}"
                        );
                    }
                }
            }
            // The third order is checked against central differences of the second-order
            // Hessian of the same lumped kernel, which the closed form above anchors.
            let h = 1e-4;
            for l in 0..LATENT.len() {
                let hessian_at = |delta: f64| {
                    let mut x = LATENT;
                    x[l] += delta;
                    simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &x)
                        .unwrap()
                };
                let (plus, minus) = (hessian_at(h), hessian_at(-h));
                for r in 0..OBS.len() {
                    for i in 0..LATENT.len() {
                        for j in 0..LATENT.len() {
                            let fd = (plus[r].eta_hessian[i][j] - minus[r].eta_hessian[i][j])
                                / (2.0 * h);
                            let got = higher[r].dual.d3[[p + i, p + j, p + l]];
                            assert!(
                                (got - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                                "{name} d3[{i},{j},{l}] record {r}: {got} vs {fd}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_joint_pass_differentiates_the_fixed_effects_a_covariate_enters_through() {
    // `theta` is the allometric exponent: the covariate's own series value multiplies its
    // derivative, so a breakpoint that reseeds with a stale value moves it at once. Fixed effects
    // are seeded through their charts: `CL` is positive (log coordinate), `theta` real (identity).
    let h: f64 = 1e-6;
    for imputation in STEP_IMPUTATIONS {
        for (name, _, _, _, scale) in KERNELS {
            let (plan, subject, sch) = bound(&model(name, WEIGHT, imputation), WEIGHT);
            let pass = simulate_subject_occasion_aware_with_joint_sensitivities(
                &plan,
                &subject,
                &sch,
                &LATENT,
                solver(),
            )
            .unwrap();
            let index = |id: &str| {
                plan.fixed_parameter_ids
                    .iter()
                    .position(|x| x.0 == id)
                    .unwrap()
            };
            let wt = |cl: f64, theta: f64| {
                oracle_at(&LATENT, WEIGHT, imputation, Wrong::None, cl, theta)
            };
            let d_log_cl: Vec<f64> = wt(CL * math::exp(h), THETA)
                .iter()
                .zip(wt(CL * math::exp(-h), THETA))
                .map(|(a, b)| (a - b) / (2.0 * h))
                .collect();
            let d_theta: Vec<f64> = wt(CL, THETA + h)
                .iter()
                .zip(wt(CL, THETA - h))
                .map(|(a, b)| (a - b) / (2.0 * h))
                .collect();
            for (r, record) in pass.iter().enumerate() {
                for (id, expected) in [("CL", d_log_cl[r]), ("THETA_ALLO", d_theta[r])] {
                    let got = record.fixed_log_gradient[index(id)];
                    let expected = expected * scale;
                    assert!(
                        (got - expected).abs() < 1e-4 * expected.abs().max(1e-3 * scale),
                        "{name} d/d{id} record {r}: {got} vs {expected}"
                    );
                }
            }
        }
    }
}

/// The conditional NLL of the data at `latent` by the closed form: the combined-normal observation
/// terms plus the full Gaussian prior on `[eta; kappa]` (`Omega = diag(0.09, 0.04, 0.04, 0.04)`,
/// normalizing constant included), which is what the engine's `conditional_nll` reports.
fn oracle_conditional_nll(
    latent: &[f64],
    imputation: Imputation,
    observed: &[f64],
    scale: f64,
) -> f64 {
    let (sigma_add, sigma_prop) = (0.05_f64, 0.1_f64);
    let prior: f64 = latent
        .iter()
        .zip([0.09_f64, 0.04, 0.04, 0.04])
        .map(|(x, omega)| 0.5 * math::ln(std::f64::consts::TAU * omega) + x * x / (2.0 * omega))
        .sum();
    prior
        + oracle(latent, WEIGHT, imputation, Wrong::None)
            .iter()
            .zip(observed)
            .map(|(f, y)| {
                let f = &(f * scale);
                let variance = sigma_add * sigma_add + (sigma_prop * f).powi(2);
                0.5 * math::ln(std::f64::consts::TAU * variance)
                    + (y - f).powi(2) / (2.0 * variance)
            })
            .sum::<f64>()
}

/// The Laplace search and, where the kernel supports a truncated scope, its block-eliminated twin
/// on `name`: the conditional NLL each reports at its own mode must be the closed form's.
fn check_laplace_paths(name: &str, scale: f64, tolerance: f64) {
    let scenario = WEIGHT;
    let observed: Vec<f64> = {
        let truth = oracle(&LATENT, scenario, Imputation::StepForward, Wrong::None);
        (0..OBS.len())
            .map(|i| scale * truth[i] * (1.0 + 0.05 * math::sin(i as f64 + 1.0)))
            .collect()
    };
    let (plan, subject, sch) = bound_scaled(
        &model(name, scenario, Imputation::StepForward),
        scenario,
        scale,
    );
    let closed_form =
        |mode: &[f64]| oracle_conditional_nll(mode, Imputation::StepForward, &observed, scale);
    let full = evaluate_subject_occasion_aware_laplace(&plan, &subject, &sch, 1e-9, 100, solver())
        .unwrap();
    let expected = closed_form(&full.mode);
    assert!(
        (full.conditional_nll - expected).abs() < tolerance * (1.0 + expected.abs()),
        "{name}: conditional NLL {} vs closed form {expected}",
        full.conditional_nll
    );
    // The mode moves off the prior mean: data a dropped breakpoint cannot explain need a
    // different kappa in the occasion it misreads.
    assert!(full.mode.iter().any(|m| m.abs() > 1e-3));
    let block = evaluate_subject_occasion_aware_block_elimination(
        &plan,
        &subject,
        &sch,
        None,
        BlockSearchDirection::TruncatedHessian,
        1e-6,
        200,
        solver(),
    );
    if name == "oracle_mammillary_linear" {
        // The truncated scopes are one-compartment and generic_ode only (issue #100); the
        // rejection is explicit and precedes any covariate handling.
        let error = block.unwrap_err();
        assert!(error
            .to_string()
            .contains("truncated occasion derivative scopes"));
        return;
    }
    // Carry-over truncation changes the search path and the curvature, not what the value pass
    // computes, so the block-eliminated mode's conditional NLL is the closed form's too.
    let block = block.unwrap();
    let block_expected = closed_form(&block.mode);
    assert!(
        (block.conditional_nll - block_expected).abs() < tolerance * (1.0 + block_expected.abs()),
        "{name}: block-eliminated conditional NLL {} vs closed form {block_expected}",
        block.conditional_nll
    );
}

#[test]
fn the_laplace_search_and_its_block_eliminated_twin_run_on_a_series_backed_covariate() {
    for name in ["oracle_one_compartment_linear", "oracle_mammillary_linear"] {
        check_laplace_paths(name, 1.0, 1e-8);
    }
}

#[test]
fn the_generic_ode_laplace_search_and_its_truncated_scope_run_on_a_series_backed_covariate() {
    // A numerical solve: the NLL agrees to the solver tolerance, not to round-off.
    check_laplace_paths("oracle_generic_ode", V, 1e-6);
}

// --------------------------------------------------------------------------------------------
// A period-level block inside the occasions
// --------------------------------------------------------------------------------------------

/// Occasions open on every second dose (doses 0 and 1 share occasion 0, dose 2 opens occasion 1)
/// and a period kappa opens on *every* dose, so a period switch happens with no occasion switch
/// (at t = 12) and WT changes land inside, and on the boundary of, both kinds of group. Latent:
/// `[eta, kappa_0, kappa_1, period_0, period_1, period_2]`.
fn period_model(name: &str) -> Value {
    let mut model = model(name, WEIGHT, Imputation::StepForward);
    let scientific = &mut model["scientific_model"];
    for block in scientific["random_effects"].as_array_mut().unwrap() {
        if block["id"] == "IOV" {
            block["level"]["occasion"]["trigger"] = json!({"kind": "dose", "every_nth": 2});
        }
    }
    scientific["random_effects"].as_array_mut().unwrap().push(
        json!({"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[0.05]],
            "level": {"period": {"trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}),
    );
    for p in scientific["individual_parameters"].as_array_mut().unwrap() {
        if p["id"] == "CL_i" {
            p["expression"]["args"][2]["arg"]["args"]
                .as_array_mut()
                .unwrap()
                .push(json!({"op": "random_effect", "id": "KAPPA_PERIOD"}));
        }
    }
    model
}

#[test]
fn a_period_block_reseeds_under_the_covariate_in_force() {
    let period_latent = [0.15, 0.3, -0.35, 0.12, -0.2, 0.25];
    let shift =
        |dose: usize| period_latent[0] + period_latent[1 + dose / 2] + period_latent[3 + dose];
    let truth =
        |wrong: Wrong| oracle_with_shift(shift, WEIGHT, Imputation::StepForward, wrong, CL, THETA);
    for (name, tolerance, _, _, scale) in KERNELS {
        let (plan, subject, occasions) = bound(&period_model(name), WEIGHT);
        let periods = mantra_engine::occasions::build_subject_period_schedule(
            &occasions,
            &plan.period_block.as_ref().unwrap().rule,
            &subject,
        )
        .unwrap();
        assert_eq!((occasions.group_count(), periods.group_count()), (2, 3));
        let got: Vec<f64> = simulate_subject_occasion_aware_with_period(
            &plan,
            &subject,
            &occasions,
            Some(&periods),
            &period_latent,
            solver(),
        )
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect();
        let error = max_rel(&got, &scaled(&truth(Wrong::None), scale));
        assert!(error < tolerance, "{name}: period value error {error:e}");
        for wrong in [Wrong::DropBreakpoints, Wrong::FreezeAtOccasionEntry] {
            assert!(max_rel(&got, &scaled(&truth(wrong), scale)) > 1e3 * tolerance);
        }

        // Gradient over all six coordinates, against central differences of the closed form.
        let pass = simulate_subject_occasion_aware_with_second_order_sensitivities_and_period(
            &plan,
            &subject,
            &occasions,
            Some(&periods),
            &period_latent,
            solver(),
        )
        .unwrap();
        let h = 1e-5;
        for i in 0..period_latent.len() {
            let at = |delta: f64| {
                let mut x = period_latent;
                x[i] += delta;
                oracle_with_shift(
                    |dose| x[0] + x[1 + dose / 2] + x[3 + dose],
                    WEIGHT,
                    Imputation::StepForward,
                    Wrong::None,
                    CL,
                    THETA,
                )
            };
            let (plus, minus) = (at(h), at(-h));
            for r in 0..OBS.len() {
                let expected = scale * (plus[r] - minus[r]) / (2.0 * h);
                let got = pass[r].eta_gradient[i];
                assert!(
                    (got - expected).abs() < 1e-4 * expected.abs().max(1e-3 * scale),
                    "{name} period gradient d/d{i} record {r}: {got} vs {expected}"
                );
            }
        }
    }
}

/// Issue #92: the matrix-exponential backend of `mammillary_linear` re-evaluates its disposition
/// at every covariate breakpoint and occasion boundary the analytical backend does. Forced onto
/// the mammillary oracle fixture, it meets the piecewise closed form and gives the analytical
/// backend's second-order pass, for each step imputation and for the categorical series.
#[test]
fn the_matrix_exponential_mammillary_backend_reseeds_at_every_breakpoint() {
    let forced = |plan: &ExecutableModelPlan| {
        plan.with_mammillary_backend(mantra_model::CompiledMammillaryBackend::MatrixExponential)
            .unwrap()
    };
    for (scenario, imputation) in [
        (WEIGHT, Imputation::StepForward),
        (WEIGHT, Imputation::StepBackward),
        (FORMULATION, Imputation::StepForward),
    ] {
        let (plan, subject, sch) = bound(
            &model("oracle_mammillary_linear", scenario, imputation),
            scenario,
        );
        let exponential = forced(&plan);
        let truth = oracle(&LATENT, scenario, imputation, Wrong::None);
        let error = max_rel(&values(&exponential, &subject, &sch), &truth);
        assert!(error < 1e-6, "value: relative error {error:e}");
        let pass = |plan: &ExecutableModelPlan| {
            simulate_subject_occasion_aware_with_second_order_sensitivities(
                plan,
                &subject,
                &sch,
                &LATENT,
                solver(),
            )
            .unwrap()
        };
        let (a, b) = (pass(&plan), pass(&exponential));
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            let scale = x.prediction.prediction.abs().max(1e-12);
            assert!((x.prediction.prediction - y.prediction.prediction).abs() < 1e-11 * scale);
            for i in 0..LATENT.len() {
                let g = x.eta_gradient[i].abs().max(1e-3 * scale);
                assert!((x.eta_gradient[i] - y.eta_gradient[i]).abs() < 1e-10 * g);
                for j in 0..LATENT.len() {
                    let h = x.eta_hessian[i][j].abs().max(1e-3 * scale);
                    assert!((x.eta_hessian[i][j] - y.eta_hessian[i][j]).abs() < 1e-9 * h);
                }
            }
        }
    }
}

/// Issue #139: `oracle_generic_ode` is affine in its state, and compilation keeps it on the
/// integrator because its plan has an occasion-level block. Forced onto the matrix exponential, it
/// runs the closed-form kernels' occasion loop, which carries each series-covariate value it has
/// entered across the reseed at every occasion switch. The piecewise closed form holds it to
/// rounding, and the frozen-at-entry alternative does not, so a loop that reseeded the covariate
/// away at a switch fails here. Its joint sensitivities agree with the integrator's.
#[test]
fn the_matrix_exponential_backend_matches_the_piecewise_closed_form_under_occasions() {
    use mantra_model::{CompilationNoticeCode, CompiledGenericOdeBackend, ExecutionBackend};
    for imputation in STEP_IMPUTATIONS {
        let truth = oracle(&LATENT, WEIGHT, imputation, Wrong::None);
        let (plan, subject, sch) = bound(&model("oracle_generic_ode", WEIGHT, imputation), WEIGHT);
        assert_eq!(
            plan.kernel.resolved_backend(),
            Some(ExecutionBackend::Integrator)
        );
        let notices = plan.compilation_notices();
        assert_eq!(notices.len(), 1, "{notices:?}");
        assert_eq!(
            notices[0].code,
            CompilationNoticeCode::ProvedAffineKeptOnIntegrator
        );
        let forced = plan
            .with_generic_ode_backend(CompiledGenericOdeBackend::MatrixExponential)
            .unwrap();
        let got = values(&forced, &subject, &sch);
        let error = max_rel(&got, &scaled(&truth, V));
        assert!(error < 1e-11, "relative error {error:e}");
        let frozen = oracle(&LATENT, WEIGHT, imputation, Wrong::FreezeAtOccasionEntry);
        assert!(max_rel(&got, &scaled(&frozen, V)) > 1e-3);

        let joint = |plan: &ExecutableModelPlan| {
            simulate_subject_occasion_aware_with_joint_sensitivities(
                plan,
                &subject,
                &sch,
                &LATENT,
                GenericOdeSolverPolicy {
                    tolerances: mantra_model::GenericOdeTolerances {
                        rtol: 1e-11,
                        atol: 1e-13,
                        ..Default::default()
                    },
                    ..solver()
                },
            )
            .unwrap()
        };
        for (a, b) in joint(&plan).iter().zip(joint(&forced)) {
            for (x, y) in a
                .fixed_log_gradient
                .iter()
                .chain(&a.latent_gradient)
                .zip(b.fixed_log_gradient.iter().chain(&b.latent_gradient))
            {
                assert!(
                    (x - y).abs() <= 1e-7 * (1.0 + x.abs()),
                    "integrator {x} vs matrix exponential {y}"
                );
            }
        }
    }
}
