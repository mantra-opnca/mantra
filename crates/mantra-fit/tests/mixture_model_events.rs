//! Issue #512: model-triggered events under a population mixture. A subject has a schedule in each
//! class it can be in, so its marginal is `-ln sum_k w_k exp(-nll_k)` with each class's term the one
//! an ordinary model with that class's values gives. Every check here makes that sum from ordinary
//! plans that declare no mixture: events generated once for the subject, or at one class's times in
//! another, fail it.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::evaluate_population;
use mantra_engine::model_events::{trace_population, trace_population_by_class, GeneratedStatus};
use mantra_engine::simulate::{simulate_population_stochastic, SimulationConfig};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math::{exp, ln, log_sum_exp};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const TIMES: [f64; 7] = [1.0, 3.0, 5.0, 8.0, 10.0, 14.0, 20.0];
const CLASSES: [&str; 2] = ["SLOW", "FAST"];
const WEIGHTS: [f64; 2] = [0.35, 0.65];
/// Each class's elimination rate and the time of its rescue dose.
const K: [f64; 2] = [0.15, 0.35];
const TRES: [f64; 2] = [12.4, 11.4];
const SIGMA: f64 = 0.05;
/// The random effects' standard deviations. A dose that crosses a record makes the density jump, so
/// both classes' doses fall in one gap between records, 10 h to 14 h, and vary little beside it.
const SD: [f64; 2] = [0.2, 0.03];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kernel {
    /// The fixture's `generic_ode`.
    Ode,
    /// The same disposition on the closed-form kernel, which carries the rule itself.
    Native,
    /// The `generic_ode` with its dose given, once, where the amount falls through the level it
    /// reaches at `TRES`.
    Threshold,
}

/// The model with `values` of `(K, TRES)` in a class: one pair gives an ordinary model, two the
/// mixture.
fn plan(kernel: Kernel, k: &[f64], tres: &[f64], sigma: f64) -> ExecutableModelPlan {
    let mut package: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/model_events/fixtures/rescue.model.json"
    ))
    .unwrap();
    let model = &mut package["scientific_model"];
    let mut parameters = vec![
        json!({"id": "SIGMA_PROP", "value": sigma, "unit": {"symbol": "1"},
        "domain": "nonnegative", "role": "residual"}),
    ];
    for (id, unit, values) in [("K", "1/h", k), ("TRES", "h", tres)] {
        for (value, class) in values.iter().zip(CLASSES) {
            parameters.push(json!({"id": format!("{id}_{class}"), "value": value,
                "unit": {"symbol": unit}, "domain": "positive", "role": "structural"}));
        }
    }
    model["parameters"] = json!(parameters);
    model["random_effects"][0]["covariance"] = json!([[SD[0] * SD[0], 0.0], [0.0, SD[1] * SD[1]]]);
    let fixed = |id: &str, class: &str| json!({"op": "fixed", "id": format!("{id}_{class}")});
    for (position, id) in ["K", "TRES"].into_iter().enumerate() {
        model["individual_parameters"][position]["expression"]["args"][0] = if k.len() == 2 {
            json!({"op": "mixture_condition", "mixture": "GROUP", "equal_to": CLASSES[0],
                "then": fixed(id, CLASSES[0]), "otherwise": fixed(id, CLASSES[1])})
        } else {
            fixed(id, CLASSES[0])
        };
    }
    if k.len() == 2 {
        model["population_mixture"] = json!({"id": "GROUP",
            "classes": CLASSES.map(|id| json!({"id": id})),
            "weights": {"kind": "fixed", "values": WEIGHTS}});
    }
    match kernel {
        Kernel::Ode => {}
        Kernel::Native => {
            model["individual_parameters"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id": "V_i", "unit": {"symbol": "L"},
                       "expression": {"op": "constant", "value": 1.0}}));
            model["individual_parameters"][0]["unit"] = json!({"symbol": "L/h"});
            for parameter in model["parameters"].as_array_mut().unwrap() {
                if parameter["id"].as_str().unwrap().starts_with("K_") {
                    parameter["unit"] = json!({"symbol": "L/h"});
                }
            }
            model["components"] = json!([{"kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "K_i", "volume": "V_i"}]);
            model["endpoints"][0]["prediction"] = json!("central_concentration");
        }
        Kernel::Threshold => {
            let of =
                |position: usize| model["individual_parameters"][position]["expression"].clone();
            let level = json!({"op": "multiply", "args": [{"op": "constant", "value": 10.0},
                {"op": "exp", "arg": {"op": "multiply", "args": [
                    {"op": "constant", "value": -1.0}, of(0), of(1)]}}]});
            model["individual_parameters"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id": "LEVEL_i", "unit": {"symbol": "mg"}, "expression": level}));
            model["model_events"][0]["trigger"] = json!({"kind": "threshold",
                "expression": {"op": "state", "id": "A"}, "hysteresis": 100.0,
                "threshold": {"source": "individual", "id": "LEVEL_i"}, "direction": "falling"});
            model["model_events"][0]["events"][0]["delay"] =
                json!({"source": "literal", "value": 0.0});
        }
    }
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn amount(k: f64, rescue: f64, t: f64) -> f64 {
    10.0 * exp(-k * t)
        + if t > rescue {
            5.0 * exp(-k * (t - rescue))
        } else {
            0.0
        }
}

/// `subjects` subjects, every third of the slow class.
fn population(subjects: usize) -> SegmentedPopulation {
    let mut state = 512_u64;
    let mut normal = || {
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
        };
        (-2.0 * ln(uniform())).sqrt()
            * mantra_types::math::cos(2.0 * std::f64::consts::PI * uniform())
    };
    let mut records: Vec<Value> = Vec::new();
    for i in 0..subjects {
        let id = format!("{i:02}");
        let class = usize::from(i % 3 != 0);
        let k = K[class] * exp(SD[0] * normal());
        let rescue = TRES[class] * exp(SD[1] * normal());
        let mut push = |mut record: Value| {
            record["subject"] = json!(id);
            record["source_row"] = json!(records.len());
            records.push(record);
        };
        push(
            json!({"time": 0.0, "order": 0, "kind": "dose", "administration": "iv",
            "amount": 10.0}),
        );
        for time in TIMES {
            let value = amount(k, rescue, time) * (1.0 + SIGMA * normal());
            push(json!({"time": time, "order": 1, "kind": "observation", "value": value}));
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    compile_event_document(
        &load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document,
    )
    .unwrap()
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        eta_tolerance: 1e-10,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

/// Each subject's marginal term, made from two ordinary models.
fn combined(
    kernel: Kernel,
    events: &SegmentedPopulation,
    k: [f64; 2],
    tres: [f64; 2],
    sigma: f64,
) -> Vec<f64> {
    let by_class: Vec<Vec<f64>> = (0..2)
        .map(|class| {
            let plan = plan(kernel, &[k[class]], &[tres[class]], sigma);
            assert!(plan.population_mixture.is_none());
            evaluate_population(&plan, events, &policy(1))
                .unwrap()
                .subjects
                .iter()
                .map(|subject| subject.laplace_nll)
                .collect()
        })
        .collect();
    (0..events.subjects.len())
        .map(|i| {
            -log_sum_exp(&[
                ln(WEIGHTS[0]) - by_class[0][i],
                ln(WEIGHTS[1]) - by_class[1][i],
            ])
        })
        .collect()
}

#[test]
fn the_marginal_is_the_sum_over_two_ordinary_models() {
    let events = population(5);
    for kernel in [Kernel::Ode, Kernel::Native, Kernel::Threshold] {
        let mixture = plan(kernel, &K, &TRES, SIGMA);
        // The closed-form kernel runs the rule itself; nothing is lowered for the mixture.
        if kernel == Kernel::Native {
            assert!(mixture.compilation_notices().is_empty());
        }
        let evaluation = evaluate_population(&mixture, &events, &policy(1)).unwrap();
        let exact = combined(kernel, &events, K, TRES, SIGMA);
        for (subject, exact) in evaluation.subjects.iter().zip(&exact) {
            assert!(
                (subject.laplace_nll - exact).abs() < 1e-8 * exact.abs().max(1.0),
                "{kernel:?} {}: {} against {exact}",
                subject.subject.0,
                subject.laplace_nll
            );
        }
        let one = serde_json::to_string(&evaluation).unwrap();
        for threads in [2, 8] {
            let again = evaluate_population(&mixture, &events, &policy(threads)).unwrap();
            assert!(one == serde_json::to_string(&again).unwrap());
        }
    }
}

#[test]
fn a_schedule_is_traced_and_simulated_in_its_class() {
    let events = population(4);
    let mixture = plan(Kernel::Native, &K, &TRES, SIGMA);
    let trace = trace_population(&mixture, &events, &BTreeMap::new()).unwrap();
    assert_eq!((trace.counts.subjects, trace.counts.applied), (8, 8));
    for (position, subject) in trace.subjects.iter().enumerate() {
        let class = position % 2;
        assert_eq!(subject.mixture_class.as_deref(), Some(CLASSES[class]));
        assert_eq!(subject.events[0].status, GeneratedStatus::Applied);
        assert!((subject.events[0].time - TRES[class]).abs() < 1e-12);
    }
    // A subject's effects are its own in each class.
    let shift = |class: Option<&str>| if class == Some("SLOW") { 0.2 } else { -0.3 };
    let trace =
        trace_population_by_class(&mixture, &events, &|_, class| Some(vec![0.0, shift(class)]))
            .unwrap();
    for (position, subject) in trace.subjects.iter().enumerate() {
        let exact = TRES[position % 2] * exp(shift(subject.mixture_class.as_deref()));
        assert!((subject.events[0].time - exact).abs() < 1e-12 * exact);
    }

    let config = SimulationConfig {
        replicates: 40,
        seed: 9,
        with_residual_noise: false,
        ..SimulationConfig::default()
    };
    let report =
        simulate_population_stochastic(&mixture, &events, &config, &policy(1), "hash").unwrap();
    let mut seen = [0; 2];
    for drawn in &report.model_events {
        let of: Vec<_> = report
            .records
            .iter()
            .filter(|r| r.replicate == drawn.replicate && r.subject.0 == drawn.subject)
            .collect();
        let class = CLASSES
            .iter()
            .position(|id| *id == of[0].mixture_class.as_ref().unwrap().0)
            .unwrap();
        seen[class] += 1;
        let k = K[class] * exp(of[0].eta[0]);
        let rescue = TRES[class] * exp(of[0].eta[1]);
        assert!((drawn.events[0].time - rescue).abs() < 1e-9 * rescue);
        for record in of {
            let exact = amount(k, rescue, record.time);
            assert!((record.prediction - exact).abs() < 1e-9 * exact);
        }
    }
    assert!(seen.iter().all(|count| *count > 20), "{seen:?}");
}

/// A fit ends where the sum over two ordinary models is stationary, its slope taken by central
/// differences of that sum.
#[test]
fn a_fit_reaches_the_stationary_point_of_the_two_ordinary_models() {
    let events = population(18);
    let start = plan(Kernel::Native, &[0.17, 0.32], &[12.2, 11.6], 0.06);
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &events,
        &policy(2),
        &FitConfig::default(),
    )
    .unwrap();
    assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
    let estimate = |id: &str| {
        fit.model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let covariance = fit.model.random_effects[0].covariance.clone();
    let at = |x: [f64; 5]| -> f64 {
        let mut total = 0.0;
        let classes: Vec<Vec<f64>> = (0..2)
            .map(|class| {
                let ordinary = plan(
                    Kernel::Native,
                    &[exp(x[class])],
                    &[exp(x[2 + class])],
                    exp(x[4]),
                )
                .with_omega(&covariance)
                .unwrap();
                evaluate_population(&ordinary, &events, &policy(1))
                    .unwrap()
                    .subjects
                    .iter()
                    .map(|s| s.laplace_nll)
                    .collect()
            })
            .collect();
        for (slow, fast) in classes[0].iter().zip(&classes[1]) {
            total -= log_sum_exp(&[ln(WEIGHTS[0]) - slow, ln(WEIGHTS[1]) - fast]);
        }
        total
    };
    let x = ["K_SLOW", "K_FAST", "TRES_SLOW", "TRES_FAST", "SIGMA_PROP"].map(|id| ln(estimate(id)));
    let objective = at(x);
    assert!(
        (fit.objective - objective).abs() < 1e-7 * objective.abs(),
        "{} against {objective}",
        fit.objective
    );
    let h = 1e-4;
    for i in 0..5 {
        let (mut up, mut down) = (x, x);
        up[i] += h;
        down[i] -= h;
        let slope = (at(up) - at(down)) / (2.0 * h);
        assert!(slope.abs() < 1e-3, "coordinate {i}: slope {slope}");
    }
}
