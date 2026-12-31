//! Issue #302: fitting a FREM plan with an ordinal covariate under the latent threshold model.
//!
//! A linear model with a log-weight coordinate and a three-level ordinal covariate whose latent
//! coordinate trails the joint block, simulated from the model with a fifth of each covariate
//! missing completely at random. The default `Rtr` fit converges and `Bfgs`, which takes no
//! metric, reaches the same optimum, so the threshold block's metric shapes the steps and not
//! the answer; held thresholds stay where they are declared, and holding some of an ordinal
//! covariate's thresholds is refused. The heavy test fits with every optimizer the FREM metric is
//! assembled for.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

const DOSE: f64 = 10.0;
const TIMES: [(f64, usize); 4] = [(1.0, 0), (3.0, 0), (2.0, 1), (6.0, 1)];
const LEVELS: [&str; 3] = ["mild", "moderate", "severe"];
const TAU: [f64; 2] = [-0.4, 0.9];
/// The true joint factor over (ETA1, ETA2, Z_WT, L_SEV).
const FACTOR: [[f64; 4]; 4] = [
    [0.55, 0.0, 0.0, 0.0],
    [0.2, 0.4, 0.0, 0.0],
    [0.1, 0.03, 0.18, 0.0],
    [0.5, -0.3, 0.4, 1.0],
];
const R: [f64; 2] = [0.8, -0.4];
const SIG: [f64; 2] = [0.9, 0.6];
const MU_WT: f64 = 0.05;

fn model() -> Value {
    // The start: no association, the response and weight variances a little off, thresholds at
    // zero and one.
    let factor = vec![
        vec![0.5, 0.0, 0.0, 0.0],
        vec![0.0, 0.5, 0.0, 0.0],
        vec![0.0, 0.0, 0.2, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
    ];
    let parameter = |id: &str, value: f64, domain: &str, role: &str| json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": domain, "role": role});
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "frem-ordinal-linear-fit",
            "parameters": [
                parameter("R1", 0.6, "real", "structural"),
                parameter("R2", -0.3, "real", "structural"),
                parameter("SIG1", 0.7, "positive", "residual"),
                parameter("SIG2", 0.5, "positive", "residual"),
                parameter("MU_WT", 0.0, "real", "covariate_mean"),
                parameter("TAU1", 0.0, "real", "covariate_threshold"),
                parameter("TAU2", 1.0, "real", "covariate_threshold")
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA1", "ETA2", "Z_WT", "L_SEV"],
                                "covariance_cholesky": factor}],
            "individual_parameters": [
                {"id": "r1_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R1"}, {"op": "random_effect", "id": "ETA1"}]}},
                {"id": "r2_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R2"}, {"op": "random_effect", "id": "ETA2"}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central", "Periph"],
                "derivatives": [{"op": "individual", "id": "r1_i"}, {"op": "individual", "id": "r2_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [
                {"id": "DV1", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG1"}},
                {"id": "DV2", "component": "PK", "prediction": {"compartment": {"id": "Periph"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG2"}}
            ],
            "frem": {
                "covariates": [{"effect": "Z_WT", "covariate": "WT",
                    "transform": {"kind": "log", "reference": 70.0},
                    "unit": {"symbol": "kg"}, "mean": "MU_WT"}],
                "categorical": [{"covariate": "SEV", "levels": LEVELS, "reference": "mild",
                    "model": {"kind": "threshold", "effect": "L_SEV", "thresholds": ["TAU1", "TAU2"]}}]
            }
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * mantra_types::math::ln(a)).sqrt()
            * mantra_types::math::cos(2.0 * std::f64::consts::PI * b)
    }
}

fn events(count: usize) -> Value {
    let mut rng = Rng(0x1f83_d9ab_fb41_bd6b);
    let mut records = Vec::new();
    let mut row = 0;
    for index in 0..count {
        let name = format!("s{index:04}");
        let u: Vec<f64> = (0..4).map(|_| rng.normal()).collect();
        let x: Vec<f64> = (0..4)
            .map(|i| (0..=i).map(|j| FACTOR[i][j] * u[j]).sum())
            .collect();
        let level = TAU.iter().filter(|tau| x[3] > **tau).count();
        let mut push = |mut record: Value| {
            record["subject"] = json!(name);
            record["order"] = Value::Null;
            record["source_row"] = json!(row);
            row += 1;
            records.push(record);
        };
        let mut weight = json!({"time": 0.0, "kind": "covariate_value", "covariate": "WT"});
        if rng.uniform() > 0.2 {
            weight["value"] = json!(70.0 * mantra_types::math::exp(MU_WT + x[2]));
        } else {
            weight["missing"] = json!("not_recorded");
        }
        push(weight);
        let mut severity = json!({"time": 0.0, "kind": "covariate_value", "covariate": "SEV"});
        if rng.uniform() > 0.2 {
            severity["value"] = json!(LEVELS[level]);
        } else {
            severity["missing"] = json!("not_recorded");
        }
        push(severity);
        push(json!({"time": 0.0, "kind": "dose", "administration": "iv", "amount": DOSE}));
        for &(t, e) in &TIMES {
            let mean = if e == 0 {
                DOSE + (R[0] + x[0]) * t
            } else {
                (R[1] + x[1]) * t
            };
            let endpoint = ["DV1", "DV2"][e];
            push(
                json!({"time": t, "kind": "observation", "value": mean + SIG[e] * rng.normal(),
                        "endpoint": endpoint}),
            );
        }
    }
    let missing = json!({"policy": "explicit_states", "states": ["not_recorded"]});
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "1", "concentration": "1"},
        "covariates": [
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.001}, "missingness": missing},
            {"id": "SEV", "value": {"type": "categorical", "levels": LEVELS}, "missingness": missing}
        ],
        "records": records
    })
}

fn setup() -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&serde_json::to_vec(&model()).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let loaded = load_event_document(&serde_json::to_vec(&events(150)).unwrap()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population)
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-10,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn config() -> FitConfig {
    FitConfig {
        max_iterations: 300,
        ..FitConfig::default()
    }
}

/// `parameters` as one group under the penalty `lambda` (issue #494).
fn penalized(parameters: &[&str], lambda: f64) -> FitConfig {
    FitConfig {
        group_lasso: Some(Box::new(
            serde_json::from_value(json!({
                "groups": [{"id": "coefficients", "parameters": parameters}], "lambda": lambda
            }))
            .unwrap(),
        )),
        ..config()
    }
}

#[test]
fn the_default_fit_converges_and_bfgs_reaches_the_same_optimum() {
    let (plan, population) = setup();
    let fit =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
    let declaration = fit.population_evaluation.frem.as_ref().unwrap();
    assert_eq!(declaration.categorical[0].model, "threshold");
    let bfgs = fit_with_optimizer(
        OptimizerKind::Bfgs,
        &plan,
        &population,
        &policy(),
        &config(),
    )
    .unwrap();
    assert!(bfgs.converged, "{:?}", bfgs.boundary_diagnostics);
    assert!(
        (bfgs.objective - fit.objective).abs() < 1e-5,
        "Bfgs {} vs Rtr {}",
        bfgs.objective,
        fit.objective
    );
    // The latent's factor diagonal stays at one, and the thresholds stay ordered.
    let value = |id: &str| {
        fit.model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    assert!(value("TAU2") > value("TAU1"));
    let factor = fit.model.random_effects[0]
        .covariance_cholesky
        .as_ref()
        .unwrap();
    assert_eq!(factor[3][3], 1.0);
}

#[test]
fn held_thresholds_stay_where_they_are_declared() {
    use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
    let (plan, population) = setup();
    let package = load_model_package(&serde_json::to_vec(&model()).unwrap())
        .unwrap()
        .package;
    let held = |ids: &[&str]| {
        HeldParameterRequest::new(
            ids.iter()
                .map(|id| HeldTarget::Parameter {
                    id: mantra_types::SemanticId((*id).into()),
                })
                .collect(),
        )
    };
    let partial = resolve_held_parameters(&package.scientific_model, &held(&["TAU1"]))
        .unwrap_err()
        .to_string();
    assert!(partial.contains("all together"), "{partial}");
    let resolved =
        resolve_held_parameters(&package.scientific_model, &held(&["TAU1", "TAU2"])).unwrap();
    let plan = plan.with_held_parameters(&resolved).unwrap();
    let fit =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
    for (id, value) in [("TAU1", 0.0), ("TAU2", 1.0)] {
        let fitted = fit
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value;
        assert_eq!(fitted, value, "{id} moved");
    }
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn every_metric_optimizer_reaches_the_same_optimum() {
    let (plan, population) = setup();
    let reference =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    for optimizer in [
        OptimizerKind::Rbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
    ] {
        let fit = fit_with_optimizer(optimizer, &plan, &population, &policy(), &config()).unwrap();
        assert!(fit.converged, "{optimizer}: {:?}", fit.boundary_diagnostics);
        assert!(
            (fit.objective - reference.objective).abs() < 1e-5,
            "{optimizer}: {} vs Rtr {}",
            fit.objective,
            reference.objective
        );
    }
}

/// Issue #494: a coefficient outside the FREM section is penalized as on any plan.
#[test]
fn a_coefficient_beside_the_frem_section_is_shrunk() {
    let (plan, population) = setup();
    let lasso = |id: &str, lambda: f64| {
        fit_with_optimizer(
            OptimizerKind::GroupLasso,
            &plan,
            &population,
            &policy(),
            &penalized(&[id], lambda),
        )
    };
    let reference =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    let free = lasso("R2", 0.0).unwrap();
    assert!(free.converged, "{:?}", free.boundary_diagnostics);
    assert!((free.objective - reference.objective).abs() < 1e-5);
    let shrunk = lasso("R2", 2.0).unwrap();
    assert!(shrunk.converged, "{:?}", shrunk.boundary_diagnostics);
    let norm = |fit: &mantra_fit::FitResult| fit.group_lasso.as_deref().unwrap().groups[0].norm;
    assert!(norm(&shrunk) > 0.0 && norm(&shrunk) < norm(&free));
    let error = lasso("TAU2", 1.0).unwrap_err().to_string();
    assert!(
        error.contains("distribution of a FREM covariate"),
        "{error}"
    );
}

/// The joint step on a plan with a threshold covariate (issue #494). An interval's probability is
/// not quadratic in the effects, so the step's own stationary point is near the marginal optimum
/// and not on it.
#[test]
fn the_joint_step_ends_near_the_optimum() {
    let (plan, population) = setup();
    let rtr =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(), &config()).unwrap();
    let joint = fit_with_optimizer(
        OptimizerKind::JointSimultaneous,
        &plan,
        &population,
        &policy(),
        &config(),
    )
    .unwrap();
    let gap = joint.objective - rtr.objective;
    eprintln!("joint-simultaneous: objective gap {gap:+.3e}");
    assert!(joint.converged, "{:?}", joint.iterations.last());
    assert!((-1e-5..1e-2).contains(&gap), "{gap:e}");
}
