//! Issue #197: parameter recovery through the default optimizer for a likelihood that reads the
//! state at the record.
//!
//! The truth is a two-compartment `generic_ode` observed in its central amount, with a normal
//! error whose standard deviation grows with the peripheral amount, `sd = SIGMA (1 + P / 40)`, so
//! the likelihood reads `state(Peripheral)` beside the prediction. Four data sets are simulated
//! from it (random effects and residual draws, the residual drawn from the declared density at
//! each record's own state); the default `Rtr` fits each from a start moved off the truth, on the
//! Monte Carlo score metric the likelihood declares. The model observes amounts, so the peripheral
//! volume is a constant: were it estimated, scaling every clearance and volume together would leave
//! every amount, and so the likelihood, unchanged. The control fits the same data with an error
//! that ignores the state (`sd = SIGMA`): its `SIGMA` is not recovered and its objective is worse.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::simulate::{simulate_population_stochastic, SimulationConfig};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::construct_replicate_population;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const TRUTH: [(&str, f64); 4] = [("CL", 4.0), ("V", 20.0), ("Q", 6.0), ("SIGMA", 2.0)];

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}
fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

/// The normal NLL around the prediction with `sd = SIGMA * (1 + reads / 40)`, `reads` the
/// peripheral amount (`state_reading`) or nothing.
fn likelihood(state_reading: bool) -> Value {
    let sd = if state_reading {
        json!({"op": "multiply", "args": [fixed("SIGMA"),
            {"op": "add", "args": [{"op": "constant", "value": 1.0},
                {"op": "divide", "numerator": state("Peripheral"),
                 "denominator": {"op": "constant", "value": 40.0}}]}]})
    } else {
        fixed("SIGMA")
    };
    let z = json!({"op": "divide",
        "numerator": {"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}},
        "denominator": sd.clone()});
    json!({"kind": "custom", "parameters": ["SIGMA"], "support": "continuous", "observed_nll": {"op": "add", "args": [
        {"op": "multiply", "args": [{"op": "constant", "value": 0.5}, z.clone(), z]},
        {"op": "log", "arg": sd},
        {"op": "constant", "value": 0.918_938_533_204_672_7}]}})
}

fn plan(state_reading: bool) -> ExecutableModelPlan {
    let rate = |num: &str, den: &str| json!({"op": "divide", "numerator": individual(num), "denominator": individual(den)});
    let product = |a: Value, b: Value| json!({"op": "multiply", "args": [a, b]});
    let scaled = |base: &str, eta: &str| {
        json!({"op": "multiply", "args": [fixed(base),
            {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]})
    };
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "state-reading-recovery",
            "parameters": [
                {"id": "CL", "value": TRUTH[0].1, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": TRUTH[1].1, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Q", "value": TRUTH[2].1, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": TRUTH[3].1, "unit": {"symbol": "mg"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                                "covariance": [[0.09, 0.0], [0.0, 0.04]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": scaled("CL", "ETA_CL")},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": scaled("V", "ETA_V")},
                {"id": "Q_i", "unit": {"symbol": "L/h"}, "expression": fixed("Q")},
                {"id": "VP_i", "unit": {"symbol": "L"}, "expression": {"op": "constant", "value": 40.0}}
            ],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["Central", "Peripheral"],
                "derivatives": [
                    {"op": "add", "args": [
                        {"op": "negate", "arg": product(rate("CL_i", "V_i"), state("Central"))},
                        {"op": "negate", "arg": product(rate("Q_i", "V_i"), state("Central"))},
                        product(rate("Q_i", "VP_i"), state("Peripheral"))]},
                    {"op": "subtract",
                     "left": product(rate("Q_i", "V_i"), state("Central")),
                     "right": product(rate("Q_i", "VP_i"), state("Peripheral"))}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}}],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": likelihood(state_reading)}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Doses at 0 and 12 h and seven observations per subject; the observed values are placeholders
/// the simulation replaces.
fn template(subjects: usize) -> SegmentedPopulation {
    let mut records = Vec::new();
    for s in 0..subjects {
        let subject = SubjectId(format!("s{s:03}"));
        let mut timeline: Vec<(f64, EventKind)> = [0.0, 12.0]
            .into_iter()
            .map(|time| {
                (
                    time,
                    EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(300.0),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: Default::default(),
                    },
                )
            })
            .collect();
        for time in [0.5, 2.0, 6.0, 11.0, 14.0, 20.0, 30.0] {
            timeline.push((time, EventKind::Observation { value: 1.0 }));
        }
        timeline.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (time, event) in timeline {
            let row = records.len();
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time,
                order: None,
                source_row: row,
                event,
            });
        }
    }
    compile_events(&records).unwrap()
}

fn simulated(truth: &ExecutableModelPlan, subjects: usize, seed: u64) -> SegmentedPopulation {
    let template = template(subjects);
    let config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: Default::default(),
    };
    let report = simulate_population_stochastic(
        truth,
        &template,
        &config,
        &RuntimePolicy::default(),
        "state-reading",
    )
    .unwrap();
    construct_replicate_population(truth, &template, &report.records).unwrap()
}

/// `plan` with every fixed and residual coordinate moved off its value.
fn perturbed(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    let fixed: Vec<f64> = plan
        .fixed_log_coordinates()
        .iter()
        .enumerate()
        .map(|(i, c)| c + if i % 2 == 0 { 0.3 } else { -0.25 })
        .collect();
    let residual: Vec<f64> = plan
        .residual_log_coordinates()
        .iter()
        .map(|c| c + 0.4)
        .collect();
    plan.with_fixed_log_coordinates(&fixed)
        .unwrap()
        .with_residual_log_coordinates(&residual)
        .unwrap()
}

fn estimate(model: &mantra_model::ScientificModel, id: &str) -> f64 {
    model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

/// The data sets the study fits; the control fits the first.
const SEEDS: [u64; 4] = [197, 1, 2, 3];

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_default_optimizer_recovers_a_state_reading_likelihood_and_the_state_free_control_does_not() {
    let truth = plan(true);
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };
    let policy = RuntimePolicy::default();
    let mut fits = Vec::new();
    for seed in SEEDS {
        let population = simulated(&truth, 60, seed);
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &perturbed(&truth),
            &population,
            &policy,
            &config,
        )
        .unwrap();
        assert!(
            fit.metric.contains("Monte Carlo score outer product"),
            "{}",
            fit.metric
        );
        assert!(fit.converged, "seed {seed}: the fit did not converge");
        // The fit reaches at least the objective at the truth: it is the estimator, not a
        // stalled search, that sets the error.
        let at_truth = mantra_engine::evaluate_population(&truth, &population, &policy)
            .unwrap()
            .objective_value()
            .unwrap();
        assert!(
            fit.objective <= at_truth,
            "seed {seed}: {} above the truth's {at_truth}",
            fit.objective
        );
        for (id, value) in TRUTH {
            let got = estimate(&fit.model, id);
            assert!(
                (got / value - 1.0).abs() < 0.15,
                "seed {seed}, {id}: estimated {got}, truth {value}"
            );
        }
        fits.push((seed, population, fit, at_truth));
    }
    // The control: the first data set, an error that ignores the state.
    let (_, population, fit, _) = &fits[0];
    let control = fit_with_optimizer(
        OptimizerKind::Rtr,
        &perturbed(&plan(false)),
        population,
        &policy,
        &config,
    )
    .unwrap();
    let sigma = estimate(&control.model, "SIGMA");
    assert!(
        (sigma / TRUTH[3].1 - 1.0).abs() > 0.3,
        "the state-free control recovered SIGMA ({sigma}), so the state did not matter"
    );
    assert!(
        control.objective > fit.objective + 5.0,
        "control {} vs state-reading {}",
        control.objective,
        fit.objective
    );
    // Evidence for validation/state_dependent_dosing.
    if let Ok(directory) = std::env::var("MANTRA_STATE_DEPENDENT_TABLE_DIR") {
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        let runs: Vec<Value> = fits
            .iter()
            .map(|(seed, _, fit, at_truth)| {
                let estimates: serde_json::Map<String, Value> = TRUTH
                    .iter()
                    .map(|(id, _)| (id.to_string(), json!(estimate(&fit.model, id))))
                    .collect();
                json!({"seed": seed, "estimates": estimates, "objective": fit.objective,
                       "objective_at_truth": at_truth, "converged": fit.converged,
                       "iterations": fit.iterations.len()})
            })
            .collect();
        let control_estimates: serde_json::Map<String, Value> = TRUTH
            .iter()
            .map(|(id, _)| (id.to_string(), json!(estimate(&control.model, id))))
            .collect();
        let report = json!({
            "subjects": population.subjects.len(),
            "observations_per_subject": 7,
            "optimizer": "rtr", "metric": fit.metric,
            "truth": TRUTH.iter().map(|(id, v)| (id.to_string(), json!(v)))
                .collect::<serde_json::Map<String, Value>>(),
            "runs": runs,
            "control": {"seed": SEEDS[0], "estimates": control_estimates,
                        "objective": control.objective, "converged": control.converged,
                        "iterations": control.iterations.len()},
        });
        std::fs::write(
            directory.join("state_reading_recovery.json"),
            serde_json::to_string_pretty(&report).unwrap() + "\n",
        )
        .unwrap();
    }
}
