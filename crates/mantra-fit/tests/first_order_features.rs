//! Issue #494: `full-fisher-rao-trust-region` on the plans whose first-order law gained a term: a free
//! `omega` read, lumped occasion effects, continuous FREM covariates and process noise.
//!
//! Every fixture is linear in its random effects with Gaussian records, so the first-order law, the
//! Laplace value and the marginal likelihood are one number, and the fit must end where `rtr`'s
//! `LaplaceContinuous` fit does, which reaches it through another derivative path. The law itself is
//! held to dense closed forms in `mantra-information`'s `tests/first_order_extensions.rs`.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{
    fit_first_order_gaussian, fit_with_optimizer, FirstOrderFitResult, FitConfig, OptimizerKind,
    PopulationObjective,
};
use mantra_information::FirstOrderInformationVariant;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::math;
use serde_json::{json, Value};

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
#[path = "support/occasion_kernel_recovery.rs"]
mod occasions;
#[path = "support/omega_sigma.rs"]
mod omega_sigma;
use linear_gaussian::{root, Normals, LMM_MODEL, TIMES};

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(records: Vec<Value>, covariates: Value) -> SegmentedPopulation {
    let mut document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    if !covariates.is_null() {
        document["covariates"] = covariates;
    }
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn observation(subject: &str, row: usize, time: f64, value: f64) -> Value {
    json!({"subject": subject, "time": time, "order": null, "source_row": row,
        "kind": "observation", "value": value})
}

/// `y = A_i + B_i t + e`, away from its generating values.
fn line() -> Value {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(LMM_MODEL)).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"][1]["value"] = json!(0.8);
    model["parameters"][2]["value"] = json!(0.7);
    model["random_effects"][0]["covariance"] = json!([[1.6, 0.0], [0.0, 0.1]]);
    document
}

fn config(objective: PopulationObjective) -> FitConfig {
    FitConfig {
        max_iterations: 300,
        gradient_tolerance: 1e-7,
        population_objective: objective,
        ..FitConfig::default()
    }
}

/// Every free number of a model: the parameters, then each covariance in its order.
fn numbers(model: &ScientificModel) -> Vec<f64> {
    let parameters = model.parameters.iter().map(|p| p.value);
    let covariances = model.random_effects.iter().flat_map(|b| &b.covariance);
    parameters.chain(covariances.flatten().copied()).collect()
}

/// The first-order fit, after it was found at `rtr`'s optimum with the same bits at 1, 2 and 8
/// threads.
fn ends_at_the_laplace_optimum(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> FirstOrderFitResult {
    let policy = |threads: usize| RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    // Below about 1e-5 the natural-gradient norm is under what the objective resolves.
    let first_order = FitConfig {
        gradient_tolerance: 1e-5,
        ..config(PopulationObjective::FirstOrderGaussianContinuous {
            information: FirstOrderInformationVariant::Full,
        })
    };
    let fit = |threads| fit_first_order_gaussian(plan, population, &policy(threads), &first_order);
    let found = fit(4).unwrap();
    assert!(found.converged, "{:?}", found.stop);
    let marginal = config(PopulationObjective::default());
    let laplace =
        fit_with_optimizer(OptimizerKind::Rtr, plan, population, &policy(4), &marginal).unwrap();
    println!(
        "first order {} in {} iterations, Laplace {} ({})",
        found.objective,
        found.iterations.len(),
        laplace.objective,
        laplace.converged
    );
    assert!((found.objective - laplace.objective).abs() < 1e-6);
    for (a, b) in numbers(&found.model).iter().zip(numbers(&laplace.model)) {
        assert!((a - b).abs() < 1e-3 * b.abs().max(0.05), "{a} vs {b}");
    }
    let start = found.iterations.first().unwrap();
    assert!(start.objective - found.objective > 1.0, "the fit moved");
    let uncertainty = found.uncertainty.as_ref().unwrap();
    assert_eq!(uncertainty.objective_name, "FirstOrderGaussianContinuous");
    for threads in [1, 2, 8] {
        let again = fit(threads).unwrap();
        assert_eq!(again.model, found.model, "{threads} threads");
        assert_eq!(again.objective.to_bits(), found.objective.to_bits());
    }
    found
}

/// The typical intercept is ten standard deviations of its effect, so `Omega` is in the mean.
#[test]
fn a_free_omega_read() {
    let mut z = Normals(494);
    let mut records = Vec::new();
    for i in 0..30 {
        let (a, b) = (z.next(), 0.2 * z.next());
        for &t in &TIMES {
            let y = 10.0 + a + (0.5 + b) * t + z.next();
            records.push(observation(&format!("s{i:03}"), records.len(), t, y));
        }
    }
    let mut document = line();
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().remove(0);
    model["individual_parameters"][0]["expression"] = json!({"op": "add", "args": [
        {"op": "multiply", "args": [{"op": "constant", "value": 10.0},
            {"op": "omega", "block": "IIV", "row": "ETA_A", "col": "ETA_A", "form": "sd"}]},
        {"op": "random_effect", "id": "ETA_A"}]});
    ends_at_the_laplace_optimum(&compile(&document), &population(records, Value::Null));
}

/// `C = (D / V)(1 + eta + kappa_occasion) exp(-k t)` summed over the doses: each occasion's volume
/// is `V / (1 + eta + kappa)` and its clearance `k` times that, so the rate constant is fixed.
#[test]
fn lumped_occasion_effects() {
    let mut z = Normals(183);
    let (dose, volume, rate) = (100.0, 10.0, 0.2);
    let mut records: Vec<Value> = Vec::new();
    for i in 0..30 {
        let id = format!("s{i:03}");
        let own = 0.15 * z.next();
        for occasion in 0..3 {
            let start = 12.0 * occasion as f64;
            records.push(json!({"subject": id, "time": start, "order": null,
                "source_row": records.len(), "kind": "dose", "administration": "iv",
                "amount": dose}));
            let scale = 1.0 + own + 0.1 * z.next();
            for after in [1.0, 4.0, 9.0] {
                let time = start + after;
                let amount: f64 = (0..=occasion)
                    .map(|d| dose * math::exp(-rate * (time - 12.0 * d as f64)))
                    .sum();
                let y = amount / volume * scale + 0.3 * z.next();
                records.push(observation(&id, records.len(), time, y));
            }
        }
    }
    let effect = |id: &str| json!({"op": "random_effect", "id": id});
    let copies = ["KAPPA_1", "KAPPA_2", "KAPPA_3"];
    let scale = json!({"op": "add", "args": [{"op": "constant", "value": 1.0}, effect("ETA_V"),
        effect(copies[0]), effect(copies[1]), effect(copies[2])]});
    let mut covariance = vec![vec![0.0; 4]; 4];
    (0..4).for_each(|i| covariance[i][i] = if i == 0 { 0.05 } else { 0.03 });
    let parameter = |id: &str, value: f64, unit: &str, role: &str| {
        json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "positive",
            "role": role})
    };
    let volume = json!({"op": "divide", "numerator": {"op": "fixed", "id": "V"},
        "denominator": scale});
    let document = json!({"schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "lumped-linear",
            "parameters": [parameter("K", 0.3, "1/h", "structural"),
                parameter("V", 14.0, "L", "structural"),
                parameter("SIGMA_ADD", 0.5, "mg/L", "residual")],
            "random_effects": [{"id": "IIV", "effects": ["ETA_V", copies[0], copies[1], copies[2]],
                "covariance": covariance,
                "same": [{"source": [copies[0]], "replicas": [[copies[1]], [copies[2]]]}],
                "structure": {"kind": "block_diagonal",
                    "blocks": [["ETA_V"], [copies[0]], [copies[1]], [copies[2]]]}}],
            "iov_lumped": [{"id": "V_IOV", "parameter": "V_i",
                "rule": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                    "before_first_boundary": "own_occasion"},
                "max_groups": 3, "group_etas": copies}],
            "individual_parameters": [
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": volume},
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply",
                    "args": [{"op": "fixed", "id": "K"}, volume]}}],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]},
        "data_bindings": [], "capability_requirements": [], "extensions": {}});
    let found = ends_at_the_laplace_optimum(&compile(&document), &population(records, Value::Null));
    let covariance = &found.model.random_effects[0].covariance;
    assert_eq!(
        covariance[1][1], covariance[3][3],
        "the occasions share one variance"
    );
}

/// The intercept's effect moves with a weight every fifth subject lacks.
#[test]
fn continuous_covariates_of_a_frem_plan() {
    let mut z = Normals(212);
    let mut records: Vec<Value> = Vec::new();
    for i in 0..40 {
        let id = format!("s{i:03}");
        let weight = 0.2 * z.next();
        let mut covariate = json!({"subject": id, "time": 0.0, "order": null,
            "source_row": records.len(), "kind": "covariate_value", "covariate": "WT"});
        if i % 5 == 4 {
            covariate["missing"] = json!("not_recorded");
        } else {
            covariate["value"] = json!(70.0 * math::exp(0.1 + weight));
        }
        records.push(covariate);
        let (a, b) = (3.0 * weight + 0.8 * z.next(), 0.2 * z.next());
        for &t in &TIMES {
            let y = 10.0 + a + (0.5 + b) * t + 0.3 * z.next();
            records.push(observation(&id, records.len(), t, y));
        }
    }
    let mut document = line();
    let model = &mut document["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "MU_WT", "value": 0.0,
        "unit": {"symbol": "1"}, "domain": "real", "role": "covariate_mean"}));
    model["random_effects"][0]["effects"] = json!(["ETA_A", "ETA_B", "Z_WT"]);
    model["random_effects"][0]["covariance"] =
        json!([[1.6, 0.0, 0.01], [0.0, 0.1, 0.0], [0.01, 0.0, 0.1]]);
    model["frem"] = json!({"covariates": [{"effect": "Z_WT", "covariate": "WT",
        "transform": {"kind": "log", "reference": 70.0}, "unit": {"symbol": "kg"},
        "mean": "MU_WT"}]});
    let covariates = json!([{"id": "WT",
        "value": {"type": "numeric", "unit": "kg", "lower": 0.5, "upper": 400.0},
        "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}}]);
    let found = ends_at_the_laplace_optimum(&compile(&document), &population(records, covariates));
    let covariance = &found.model.random_effects[0].covariance;
    let correlation = covariance[0][2] / (covariance[0][0] * covariance[2][2]).sqrt();
    assert!((0.3..0.95).contains(&correlation), "{correlation}");
}

/// `dX = B_i dt + s dW` from `A_i`: the records' covariance given the effects is `s^2 min(t, u)`.
#[test]
fn process_noise() {
    let mut z = Normals(22);
    let mut records: Vec<Value> = Vec::new();
    let times = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0];
    for i in 0..40 {
        let id = format!("s{i:03}");
        let (a, b) = (10.0 + z.next(), 0.5 + 0.2 * z.next());
        let (mut walk, mut before) = (0.0, 0.0);
        for &t in &times {
            walk += 0.4 * f64::sqrt(t - before) * z.next();
            before = t;
            records.push(observation(
                &id,
                records.len(),
                t,
                a + b * t + walk + 0.3 * z.next(),
            ));
        }
    }
    let mut document = line();
    let model = &mut document["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "S", "value": 0.8,
        "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"}));
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "S_i",
        "unit": {"symbol": "1"}, "expression": {"op": "fixed", "id": "S"}}));
    model["components"][0]["process_noise"] = json!({"drivers": ["w"],
        "diffusion": {"X": {"w": {"op": "individual", "id": "S_i"}}}});
    let found = ends_at_the_laplace_optimum(&compile(&document), &population(records, Value::Null));
    let s = found.model.parameters.iter().find(|p| p.id.0 == "S");
    assert!((s.unwrap().value - 0.4).abs() < 0.15);
}

fn files(name: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let read = |path: String| std::fs::read(root().join(path)).unwrap();
    let package = load_model_package(&read(format!("{name}.model.json"))).unwrap();
    let events = load_event_document(&read(format!("{events}.events.json"))).unwrap();
    (
        package.package.compile().unwrap(),
        compile_event_document(&events.document).unwrap(),
    )
}

/// The capability matrix's plans, nonlinear in their effects: the fit runs and improves on its
/// start under its own law.
#[test]
fn the_capability_matrix_plans_run() {
    let kernel = occasions::Kernel::ALL[0];
    let start = occasions::start_of(kernel);
    let lumped = kernel.model(&start, 0.2, 2.0 * kernel.sigma(), occasions::Mode::Lumped);
    let frem = "fixtures/frem/one_compartment_oral_frem";
    let noise = "validation/differential_classes/slices/sde/oral_process_noise";
    let (noise, template) = files(noise, noise);
    let policy = RuntimePolicy {
        sde_grid: Some(mantra_engine::sde_simulation::SdeGrid::new(0.05, 0).unwrap()),
        num_threads: Some(4),
        ..RuntimePolicy::default()
    };
    let simulation = mantra_engine::SimulationConfig {
        seed: 22,
        ..Default::default()
    };
    let report = mantra_engine::sde_simulation::simulate_population(
        &noise,
        &template,
        &simulation,
        &policy,
        "matrix",
    )
    .unwrap();
    let records = &report.records;
    let simulated =
        mantra_information::construct_replicate_population(&noise, &template, records).unwrap();
    let cases = [
        (
            "lumped occasion effects",
            occasions::plan(&lumped),
            occasions::population(kernel, occasions::SEED, 8),
        ),
        (
            "omega read in an expression",
            omega_sigma::OmegaModel::VarianceForm.start_plan(),
            omega_sigma::omega_cohort(1, 10),
        ),
        ("FREM, continuous", files(frem, frem).0, files(frem, frem).1),
        ("process noise", noise, simulated),
    ];
    let config = FitConfig {
        max_iterations: 3,
        allow_fewer_subjects_than_omega_coordinates: true,
        ..config(PopulationObjective::FirstOrderGaussianContinuous {
            information: FirstOrderInformationVariant::Full,
        })
    };
    for (name, plan, population) in cases {
        let fit = fit_first_order_gaussian(&plan, &population, &policy, &config)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(fit.finite_accepted_point, "{name}");
        let first = fit.iterations.first().unwrap().objective;
        assert!(fit.objective < first, "{name}: {} {first}", fit.objective);
    }
}
