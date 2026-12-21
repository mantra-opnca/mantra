//! The exact continuous-discrete Kalman innovation law of a plan with process noise (issue #22),
//! held to the independent joint-Gaussian oracle `mantra_reference::sde` (its mean by an augmented
//! matrix exponential of the jets, its covariance by the vectorized Lyapunov flow, never a filter):
//! value, gradient, Hessian, both expected-information routes, the decomposition into innovation
//! terms, zero diffusion as independent `additive_normal` records, and Stratonovich at a constant
//! diffusion.

use mantra_data::SubjectEvents;
use mantra_engine::sde_kalman::{self, KalmanInformationRoute};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy};
use mantra_reference::jet::Jet3;
use mantra_reference::sde::{evaluate, joint_gaussian, LinearSdeJets};
use mantra_types::math::ln;
use serde_json::{json, Value};

const TIMES: [f64; 7] = [0.25, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0];
const OU_Y: [f64; 7] = [1.31, 1.02, 0.74, 0.69, 0.41, 0.62, 0.38];
const PK_TIMES: [f64; 8] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 24.0];
const PK_Y: [f64; 8] = [42.0, 61.0, 73.0, 70.0, 58.0, 41.0, 30.0, 9.5];

fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn times(a: Value, b: Value) -> Value {
    json!({"op": "multiply", "args": [a, b]})
}

fn parameter(id: &str, value: f64, domain: &str, role: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": domain, "role": role})
}

fn derived(id: &str, expression: Value) -> Value {
    json!({"id": id, "unit": {"symbol": "1"}, "expression": expression})
}

/// `dX = theta (mu - X) dt + sigma_w dW`, `y = X + e`, `theta = THETA exp(ETA)`.
fn ou_package(diffusion: Value, interpretation: Option<&str>) -> Value {
    let mut noise = json!({"drivers": ["w"], "diffusion": {"X": {"w": diffusion}}});
    if let Some(interpretation) = interpretation {
        noise["interpretation"] = json!(interpretation);
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "ornstein-uhlenbeck",
            "parameters": [
                parameter("THETA", 2.0, "positive", "structural"),
                parameter("MU", 0.5, "real", "structural"),
                parameter("SW", 0.6, "positive", "structural"),
                parameter("SE", 0.3, "positive", "residual"),
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.1]]}],
            "individual_parameters": [
                derived("TH_i", times(
                    json!({"op": "fixed", "id": "THETA"}),
                    json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}}))),
                derived("MU_i", json!({"op": "fixed", "id": "MU"})),
                derived("SW_i", json!({"op": "fixed", "id": "SW"})),
            ],
            "components": [{
                "kind": "generic_ode",
                "id": "SDE",
                "compartments": ["X"],
                "derivatives": [{
                    "op": "subtract",
                    "left": times(individual("TH_i"), individual("MU_i")),
                    "right": times(individual("TH_i"), state("X")),
                }],
                "dosing": {"mode": "routes", "iv": {"compartment": "X"}},
                "initial_state": {"X": {"source": "literal", "value": 1.5}},
                "process_noise": noise,
            }],
            "endpoints": [{
                "id": "DV",
                "component": "SDE",
                "prediction": {"compartment": {"id": "X"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SE"},
            }],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    })
}

/// Oral one-compartment with process noise on the central amount, observed as the amount.
fn pk_package() -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "oral-process-noise",
            "parameters": [
                parameter("KA", 1.2, "positive", "structural"),
                parameter("K", 0.15, "positive", "structural"),
                parameter("SW", 3.0, "positive", "structural"),
                parameter("SE", 2.0, "positive", "residual"),
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}],
            "individual_parameters": [
                derived("KA_i", json!({"op": "fixed", "id": "KA"})),
                derived("K_i", times(
                    json!({"op": "fixed", "id": "K"}),
                    json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}))),
                derived("SW_i", json!({"op": "fixed", "id": "SW"})),
            ],
            "components": [{
                "kind": "generic_ode",
                "id": "PK",
                "compartments": ["Depot", "Central"],
                "derivatives": [
                    {"op": "negate", "arg": times(individual("KA_i"), state("Depot"))},
                    {"op": "subtract",
                     "left": times(individual("KA_i"), state("Depot")),
                     "right": times(individual("K_i"), state("Central"))},
                ],
                "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}},
                "process_noise": {"drivers": ["w"], "diffusion": {"Central": {"w": individual("SW_i")}}},
            }],
            "endpoints": [{
                "id": "DV",
                "component": "PK",
                "prediction": {"compartment": {"id": "Central"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SE"},
            }],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    })
}

fn compile(package: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    mantra_model::load_model_package(&serde_json::to_vec(package).unwrap())?
        .package
        .compile()
}

fn subject(dose: Option<f64>, times: &[f64], values: &[f64]) -> SubjectEvents {
    let mut records = Vec::new();
    let mut row = 0;
    if let Some(amount) = dose {
        records.push(
            json!({"subject": "s1", "time": 0.0, "source_row": row, "kind": "dose",
            "administration": "extravascular", "amount": amount}),
        );
        row += 1;
    }
    for (time, value) in times.iter().zip(values) {
        records.push(json!({"subject": "s1", "time": time, "source_row": row,
            "kind": "observation", "value": value}));
        row += 1;
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn ou_jets(point: &[f64], x0: f64) -> LinearSdeJets {
    let m = point.len();
    let theta = Jet3::variable(m, 0, point[0]).exp();
    let mu = Jet3::variable(m, 1, point[1]);
    let sw = Jet3::variable(m, 2, point[2]).exp();
    let se = Jet3::variable(m, 3, point[3]).exp();
    LinearSdeJets {
        a: vec![vec![theta.neg()]],
        b: vec![theta.mul(&mu)],
        q: vec![vec![sw.mul(&sw)]],
        h: vec![1.0],
        measurement_variance: se.mul(&se),
        m0: vec![Jet3::constant(m, x0)],
        p0: vec![vec![Jet3::constant(m, 0.0)]],
    }
}

fn pk_jets(point: &[f64], dose: f64) -> LinearSdeJets {
    let m = point.len();
    let ka = Jet3::variable(m, 0, point[0]).exp();
    let k = Jet3::variable(m, 1, point[1]).exp();
    let sw = Jet3::variable(m, 2, point[2]).exp();
    let se = Jet3::variable(m, 3, point[3]).exp();
    let zero = || Jet3::constant(m, 0.0);
    LinearSdeJets {
        a: vec![vec![ka.neg(), zero()], vec![ka.clone(), k.neg()]],
        b: vec![zero(), zero()],
        q: vec![vec![zero(), zero()], vec![zero(), sw.mul(&sw)]],
        h: vec![0.0, 1.0],
        measurement_variance: se.mul(&se),
        m0: vec![Jet3::constant(m, dose), zero()],
        p0: vec![vec![zero(), zero()], vec![zero(), zero()]],
    }
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

fn policy() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

/// The law's value, joint gradient and joint Hessian in `[fixed; residual; eta]`, held to the
/// oracle's in the coordinates `(ln a, b, ln c, ln se)` the package's charts give; the eta column
/// is the log rate's, since `rate = RATE exp(eta)`.
#[allow(clippy::needless_range_loop)]
fn check_against_oracle(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    jets: LinearSdeJets,
    times: &[f64],
    y: &[f64],
    eta_column: usize,
) -> f64 {
    let law = joint_gaussian(&jets, times).unwrap();
    let oracle = evaluate(&law, y).unwrap();
    let (nll, gradient, hessian) =
        mantra_engine::observation_nll_joint_gradient_hessian(plan, subject, &[0.0], policy())
            .unwrap();
    assert_eq!(gradient.len(), 5, "[3 fixed; 1 residual; 1 eta]");
    let mut worst = relative(nll, -oracle.log_likelihood);
    for i in 0..4 {
        worst = worst.max((gradient[i] + oracle.score[i]).abs() / (1.0 + oracle.score[i].abs()));
        for j in 0..4 {
            let o = oracle.observed_information[i][j];
            worst = worst.max((hessian[i][j] - o).abs() / (1.0 + o.abs()));
        }
    }
    // The random effect moves the law exactly as its fixed effect's log does.
    worst = worst.max((gradient[4] - gradient[eta_column]).abs() / (1.0 + gradient[4].abs()));
    worst = worst
        .max((hessian[4][4] - hessian[eta_column][eta_column]).abs() / (1.0 + hessian[4][4].abs()));
    // Both expected-information routes are the oracle's Fisher information, and each other.
    let filter = sde_kalman::expected_information(
        plan,
        subject,
        &[0.0],
        KalmanInformationRoute::SensitivityFilter,
    )
    .unwrap();
    let covariance = sde_kalman::expected_information(
        plan,
        subject,
        &[0.0],
        KalmanInformationRoute::JointCovariance,
    )
    .unwrap();
    for i in 0..5 {
        for j in 0..5 {
            worst =
                worst.max((filter[i][j] - covariance[i][j]).abs() / (1.0 + covariance[i][j].abs()));
            if i < 4 && j < 4 {
                let o = oracle.fisher_information[i][j];
                worst = worst.max((filter[i][j] - o).abs() / (1.0 + o.abs()));
            }
        }
    }
    worst
}

#[test]
fn ou_law_is_the_joint_gaussian_oracle_to_rounding() {
    let plan = compile(&ou_package(individual("SW_i"), None)).unwrap();
    let subject = subject(None, &TIMES, &OU_Y);
    let point = [ln(2.0), 0.5, ln(0.6), ln(0.3)];
    let worst = check_against_oracle(&plan, &subject, ou_jets(&point, 1.5), &TIMES, &OU_Y, 0);
    eprintln!("ornstein-uhlenbeck: worst relative distance to the oracle {worst:e}");
    assert!(
        worst < 1e-9,
        "worst relative distance to the oracle {worst:e}"
    );
}

#[test]
fn oral_law_with_a_dose_is_the_joint_gaussian_oracle_to_rounding() {
    let plan = compile(&pk_package()).unwrap();
    let subject = subject(Some(100.0), &PK_TIMES, &PK_Y);
    let point = [ln(1.2), ln(0.15), ln(3.0), ln(2.0)];
    let worst = check_against_oracle(&plan, &subject, pk_jets(&point, 100.0), &PK_TIMES, &PK_Y, 1);
    eprintln!("oral with a dose: worst relative distance to the oracle {worst:e}");
    assert!(
        worst < 1e-9,
        "worst relative distance to the oracle {worst:e}"
    );
}

/// A wrong law (the deterministic records with the measurement variance alone, i.e. the process
/// noise dropped) is far from the oracle: the comparison above can fail.
#[test]
fn dropping_the_process_noise_is_far_from_the_oracle() {
    let plan = compile(&ou_package(individual("SW_i"), None)).unwrap();
    let subject = subject(None, &TIMES, &OU_Y);
    let point = [ln(2.0), 0.5, ln(0.6), ln(0.3)];
    let oracle = evaluate(
        &joint_gaussian(&ou_jets(&point, 1.5), &TIMES).unwrap(),
        &OU_Y,
    )
    .unwrap();
    let mut package = ou_package(individual("SW_i"), None);
    package["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("process_noise");
    let ode = compile(&package).unwrap();
    let independent =
        mantra_engine::observation_nll_at_eta(&ode, &subject, &[0.0], policy()).unwrap();
    let kalman = sde_kalman::observation_nll(&plan, &subject, &[0.0]).unwrap();
    assert!(relative(kalman, -oracle.log_likelihood) < 1e-12);
    assert!(relative(independent, -oracle.log_likelihood) > 0.05);
}

#[test]
fn zero_diffusion_is_independent_additive_normal_records() {
    let plan = compile(&ou_package(json!({"op": "constant", "value": 0.0}), None)).unwrap();
    let subject = subject(None, &TIMES, &OU_Y);
    let mut package = ou_package(individual("SW_i"), None);
    package["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("process_noise");
    let ode = compile(&package).unwrap();
    for eta in [[0.0], [0.4], [-0.7]] {
        let kalman = sde_kalman::observation_nll(&plan, &subject, &eta).unwrap();
        let independent =
            mantra_engine::observation_nll_at_eta(&ode, &subject, &eta, policy()).unwrap();
        assert!(
            relative(kalman, independent) < 1e-13,
            "eta {eta:?}: {kalman} vs {independent}"
        );
    }
}

#[test]
fn innovation_terms_sum_to_the_subject_law_and_standardize() {
    let plan = compile(&pk_package()).unwrap();
    let subject = subject(Some(100.0), &PK_TIMES, &PK_Y);
    for eta in [[0.0], [0.3]] {
        let records = sde_kalman::innovations(&plan, &subject, &eta).unwrap();
        assert_eq!(records.len(), PK_TIMES.len());
        let total: f64 = records.iter().map(|record| record.nll).sum();
        let law = sde_kalman::observation_nll(&plan, &subject, &eta).unwrap();
        assert_eq!(
            total.to_bits(),
            law.to_bits(),
            "the record terms are the law's own sum"
        );
        for record in &records {
            let expected = 0.5
                * (ln(2.0 * std::f64::consts::PI)
                    + ln(record.variance)
                    + record.innovation * record.innovation / record.variance);
            assert!(relative(record.nll, expected) < 1e-13);
            assert!(
                relative(
                    record.standardized,
                    record.innovation / record.variance.sqrt()
                ) < 1e-15
            );
        }
        // Not the independent-record residual: the innovation variance grows with the noise.
        assert!(records
            .iter()
            .skip(1)
            .all(|record| record.variance > 4.0 + 1e-6));
    }
}

#[test]
fn higher_orders_agree_with_differences_of_the_hessian() {
    let plan = compile(&ou_package(individual("SW_i"), None)).unwrap();
    let subject = subject(None, &TIMES, &OU_Y);
    let eta = 0.2;
    let third = mantra_engine::conditional_nll_joint_derivatives(
        &plan,
        &subject,
        &[eta],
        4,
        GradingPolicy::Dense,
        policy(),
    )
    .unwrap();
    let (_, _, hessian) =
        mantra_engine::observation_nll_joint_gradient_hessian(&plan, &subject, &[eta], policy())
            .unwrap();
    assert!(relative(third.d2.get(4, 4), hessian[4][4]) < 1e-12);
    let step = 1e-4;
    let at = |eta: f64| {
        mantra_engine::observation_nll_joint_gradient_hessian(&plan, &subject, &[eta], policy())
            .unwrap()
            .2
    };
    let (up, down) = (at(eta + step), at(eta - step));
    for i in 0..5 {
        let difference = (up[i][4] - down[i][4]) / (2.0 * step);
        let exact = third.d3[[i, 4, 4]];
        assert!(
            (difference - exact).abs() < 1e-6 * (1.0 + exact.abs()),
            "d3[{i},eta,eta] {exact} vs difference {difference}"
        );
    }
    let fourth = third.d4[[4, 4, 4, 4]];
    let third_at = |eta: f64| {
        mantra_engine::conditional_nll_joint_derivatives(
            &plan,
            &subject,
            &[eta],
            3,
            GradingPolicy::Dense,
            policy(),
        )
        .unwrap()
        .d3[[4, 4, 4]]
    };
    let difference = (third_at(eta + step) - third_at(eta - step)) / (2.0 * step);
    assert!((difference - fourth).abs() < 1e-5 * (1.0 + fourth.abs()));
}

#[test]
fn stratonovich_at_a_constant_diffusion_is_the_ito_law() {
    let ito = compile(&ou_package(individual("SW_i"), None)).unwrap();
    let stratonovich = compile(&ou_package(individual("SW_i"), Some("stratonovich"))).unwrap();
    let subject = subject(None, &TIMES, &OU_Y);
    let a = sde_kalman::observation_nll(&ito, &subject, &[0.1]).unwrap();
    let b = sde_kalman::observation_nll(&stratonovich, &subject, &[0.1]).unwrap();
    assert_eq!(a.to_bits(), b.to_bits());
}

#[test]
fn stratonovich_at_a_state_dependent_diffusion_is_refused_by_name() {
    let error = compile(&ou_package(
        times(individual("SW_i"), state("X")),
        Some("stratonovich"),
    ))
    .unwrap_err()
    .to_string();
    assert!(error.contains("stratonovich"), "{error}");
}

#[test]
fn a_state_dependent_diffusion_compiles_and_its_scoring_is_refused_by_name() {
    let plan = compile(&ou_package(times(individual("SW_i"), state("X")), None)).unwrap();
    let subject = subject(None, &TIMES, &OU_Y);
    let error = sde_kalman::observation_nll(&plan, &subject, &[0.0])
        .unwrap_err()
        .to_string();
    assert!(error.contains("state_dependent_diffusion"), "{error}");
}

#[test]
fn record_by_record_paths_refuse_the_law_by_name() {
    let plan = compile(&ou_package(individual("SW_i"), None)).unwrap();
    let subject = subject(None, &TIMES, &OU_Y);
    let error = mantra_engine::conditional_nll_joint_derivatives_realized(
        &plan,
        &subject,
        &[0.0],
        2,
        GradingPolicy::Dense,
        policy(),
        mantra_types::JointPassRealization::Factored,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("Kalman innovation law"), "{error}");
}

// ------------------------------------------------------------------------------------------------
// Euler-Maruyama simulation on keyed Brownian trees (`sde_simulation`).
// ------------------------------------------------------------------------------------------------

use mantra_engine::sde_simulation::{self, SdeGrid};
use mantra_engine::simulate::{SimulatedRecord, SimulationConfig, SimulationReport};
use mantra_model::RuntimePolicy;

/// A population: per subject its id, an optional oral dose at 0 and its observation times.
fn population(subjects: &[(&str, Option<f64>, &[f64])]) -> mantra_data::SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0;
    for (id, dose, times) in subjects {
        if let Some(amount) = dose {
            records.push(
                json!({"subject": id, "time": 0.0, "source_row": row, "kind": "dose",
                "administration": "extravascular", "amount": amount}),
            );
            row += 1;
        }
        for time in *times {
            records.push(json!({"subject": id, "time": time, "source_row": row,
                "kind": "observation", "value": 0.0}));
            row += 1;
        }
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document).unwrap()
}

fn config(replicates: usize, noise: bool) -> SimulationConfig {
    SimulationConfig {
        seed: 20_261_221,
        replicates,
        with_random_effects: false,
        with_residual_noise: noise,
        ..SimulationConfig::default()
    }
}

fn run(
    plan: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    config: &SimulationConfig,
    grid: SdeGrid,
    threads: usize,
) -> SimulationReport {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        sde_grid: Some(grid),
        ..RuntimePolicy::default()
    };
    sde_simulation::simulate_population(plan, population, config, &policy, "test").unwrap()
}

/// A policy that declares no grid is refused by name; no step is chosen for it.
#[test]
fn a_policy_without_a_grid_is_refused_by_name() {
    let plan = compile(&ou_package(individual("SW_i"), None)).unwrap();
    let population = population(&[("s1", None, &[1.0])]);
    let error = sde_simulation::simulate_population(
        &plan,
        &population,
        &config(1, true),
        &RuntimePolicy::default(),
        "test",
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("sde_grid"), "{error}");
    assert!(SdeGrid::new(0.0, 1).is_err());
    assert!(SdeGrid::new(1.0, sde_simulation::PREFIX_DEPTH + 1).is_err());
}

/// The path at each record, by replicate and time.
fn paths(records: &[SimulatedRecord]) -> Vec<(usize, u64, f64)> {
    records
        .iter()
        .map(|record| (record.replicate, record.time.to_bits(), record.prediction))
        .collect()
}

/// Strong order on the Ornstein-Uhlenbeck process: the same Brownian tree refined `L = 0..5`
/// against `L = 10`; additive noise gives order one.
#[test]
fn euler_maruyama_has_strong_order_one_on_additive_noise() {
    let plan = compile(&ou_package(individual("SW_i"), None)).unwrap();
    let times = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
    let population = population(&[("s1", None, &times)]);
    let config = config(64, false);
    let reference = paths(
        &run(
            &plan,
            &population,
            &config,
            SdeGrid::new(0.5, 10).unwrap(),
            4,
        )
        .records,
    );
    let mut h = Vec::new();
    let mut error = Vec::new();
    for level in 1..=6 {
        let grid = SdeGrid::new(0.5, level).unwrap();
        let coarse = paths(&run(&plan, &population, &config, grid, 4).records);
        let squared: f64 = coarse
            .iter()
            .zip(&reference)
            .map(|(a, b)| {
                assert_eq!((a.0, a.1), (b.0, b.1));
                (a.2 - b.2).powi(2)
            })
            .sum::<f64>()
            / coarse.len() as f64;
        h.push(ln(grid.solver_step()));
        error.push(ln(squared.sqrt()));
    }
    let n = h.len() as f64;
    let (mh, me) = (h.iter().sum::<f64>() / n, error.iter().sum::<f64>() / n);
    let slope = h
        .iter()
        .zip(&error)
        .map(|(x, y)| (x - mh) * (y - me))
        .sum::<f64>()
        / h.iter().map(|x| (x - mh).powi(2)).sum::<f64>();
    eprintln!("Euler-Maruyama strong order on OU: {slope:.3}");
    assert!((0.85..1.15).contains(&slope), "strong order {slope}");
}

/// The path's law at a record is the Kalman law's (here at `P_0 = 0` and a dose): the replicates'
/// mean is the deterministic mean and their variance the exact state variance, to the grid's
/// bias and the replicates' sampling error.
#[test]
fn euler_maruyama_paths_have_the_exact_linear_law_with_a_dose() {
    let plan = compile(&pk_package()).unwrap();
    let times = [1.0, 4.0, 12.0];
    let population = population(&[("s1", Some(100.0), &times)]);
    let replicates = 800;
    let report = run(
        &plan,
        &population,
        &config(replicates, false),
        SdeGrid::new(0.25, 4).unwrap(),
        8,
    );
    let point = [ln(1.2), ln(0.15), ln(3.0), ln(2.0)];
    let law = joint_gaussian(&pk_jets(&point, 100.0), &times).unwrap();
    for (index, time) in times.iter().enumerate() {
        let values: Vec<f64> = report
            .records
            .iter()
            .filter(|record| record.time == *time)
            .map(|record| record.prediction)
            .collect();
        assert_eq!(values.len(), replicates);
        let mean = values.iter().sum::<f64>() / replicates as f64;
        let variance =
            values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (replicates - 1) as f64;
        // The oracle's record variance carries the measurement variance (4); the path's is the
        // state's alone.
        let state_variance = law.covariance[index][index].v - 4.0;
        let exact_mean = law.mean[index].v;
        let standard_error = (state_variance / replicates as f64).sqrt();
        eprintln!(
            "t = {time}: mean {mean:.4} vs {exact_mean:.4} (se {standard_error:.4}); variance \
{variance:.4} vs {state_variance:.4}"
        );
        assert!((mean - exact_mean).abs() < 4.0 * standard_error + 0.05);
        let variance_se = state_variance * (2.0 / (replicates - 1) as f64).sqrt();
        assert!((variance - state_variance).abs() < 4.0 * variance_se + 0.02 * state_variance);
    }
}

/// Inserting an observation-only record changes no other record's value, path or draw.
#[test]
fn inserting_an_observation_leaves_the_other_records_unchanged() {
    let plan = compile(&pk_package()).unwrap();
    let design = [0.5, 1.3, 2.0, 3.7, 9.0];
    let inserted = [0.5, 1.3, 2.0, 2.45, 3.7, 6.123, 9.0];
    let config = config(3, true);
    let grid = SdeGrid::new(0.5, 3).unwrap();
    let a = run(
        &plan,
        &population(&[("s1", Some(100.0), &design)]),
        &config,
        grid,
        1,
    );
    let b = run(
        &plan,
        &population(&[("s1", Some(100.0), &inserted)]),
        &config,
        grid,
        1,
    );
    let mut compared = 0;
    for record in &a.records {
        let twin = b
            .records
            .iter()
            .find(|other| other.replicate == record.replicate && other.time == record.time)
            .unwrap();
        assert_eq!(
            record.prediction.to_bits(),
            twin.prediction.to_bits(),
            "path at {}",
            record.time
        );
        assert_eq!(
            record.simulated_observation.map(f64::to_bits),
            twin.simulated_observation.map(f64::to_bits),
            "draw at {}",
            record.time
        );
        compared += 1;
    }
    assert_eq!(compared, 15);
    // The paths are not the deterministic prediction.
    let deterministic = mantra_engine::simulate_subject_predictions(
        &plan,
        &population(&[("s1", Some(100.0), &design)]).subjects[0],
        &[0.0],
        policy(),
    )
    .unwrap();
    assert!(a.records[..5]
        .iter()
        .zip(&deterministic)
        .any(|(path, mean)| (path.prediction - mean.prediction).abs() > 1e-3));
}

#[test]
fn simulation_is_bitwise_thread_invariant() {
    let plan = compile(&pk_package()).unwrap();
    let times: &[f64] = &[0.5, 1.0, 2.0, 4.0, 8.0];
    let subjects: Vec<(String, Option<f64>, &[f64])> = (0..6)
        .map(|index| (format!("s{index}"), Some(100.0), times))
        .collect();
    let borrowed: Vec<(&str, Option<f64>, &[f64])> = subjects
        .iter()
        .map(|(id, dose, times)| (id.as_str(), *dose, *times))
        .collect();
    let population = population(&borrowed);
    let mut config = config(2, true);
    config.with_random_effects = true;
    let grid = SdeGrid::new(0.25, 2).unwrap();
    let serialized = |threads| {
        serde_json::to_string(&run(&plan, &population, &config, grid, threads).records).unwrap()
    };
    let one = serialized(1);
    for threads in [2, 8] {
        assert_eq!(one, serialized(threads), "threads {threads}");
    }
}

#[test]
fn zero_diffusion_simulates_the_deterministic_prediction_and_names_the_subject() {
    let plan = compile(&ou_package(json!({"op": "constant", "value": 0.0}), None)).unwrap();
    let times = [0.5, 1.0, 3.0];
    let population = population(&[("s1", None, &times)]);
    let report = run(
        &plan,
        &population,
        &config(2, false),
        SdeGrid::new(0.5, 0).unwrap(),
        1,
    );
    let provenance = report.provenance.process_noise.as_ref().unwrap();
    assert_eq!(
        provenance.zero_diffusion,
        vec![(0, "s1".to_string()), (1, "s1".to_string())]
    );
    let deterministic = mantra_engine::simulate_subject_predictions(
        &plan,
        &population.subjects[0],
        &[0.0],
        policy(),
    )
    .unwrap();
    for (record, mean) in report.records.iter().zip(deterministic.iter().cycle()) {
        assert_eq!(record.prediction.to_bits(), mean.prediction.to_bits());
    }
    // Not Euler's: a step of 0.5 at theta = 2 is far from the exact flow.
    let euler = 1.5 + 0.5 * 2.0 * (0.5 - 1.5);
    assert!((report.records[0].prediction - euler).abs() > 0.05);
}

#[test]
fn stratonovich_at_a_constant_diffusion_simulates_the_ito_paths() {
    let ito = compile(&ou_package(individual("SW_i"), None)).unwrap();
    let stratonovich = compile(&ou_package(individual("SW_i"), Some("stratonovich"))).unwrap();
    let population = population(&[("s1", None, &[0.5, 1.7, 3.0])]);
    let grid = SdeGrid::new(0.5, 2).unwrap();
    let a = run(&ito, &population, &config(2, true), grid, 1);
    let b = run(&stratonovich, &population, &config(2, true), grid, 1);
    assert_eq!(
        serde_json::to_string(&a.records).unwrap(),
        serde_json::to_string(&b.records).unwrap()
    );
    assert_eq!(
        b.provenance.process_noise.unwrap().interpretation,
        "stratonovich"
    );
}

#[test]
fn the_deterministic_simulator_refuses_a_plan_with_process_noise_by_name() {
    let plan = compile(&pk_package()).unwrap();
    let population = population(&[("s1", Some(100.0), &[1.0, 2.0])]);
    let error = mantra_engine::simulate::simulate_population_stochastic(
        &plan,
        &population,
        &config(1, true),
        &RuntimePolicy::default(),
        "test",
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("Euler-Maruyama"), "{error}");
}
