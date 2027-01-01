//! Issue #21: does a genuinely simultaneous step over `(theta, eta_1..N)` — one damped joint Newton
//! step through the arrow structure, scored **without** re-converging `eta` — beat nested
//! profiling (`fit_rtr`, whose Hessian is the Schur complement of the same arrow matrix but whose
//! every candidate is scored at re-converged modes)? The merit function is the experimental
//! variable (`SimultaneousMerit`), and the fixtures are chosen so that the conditional modes move
//! nonlinearly with `theta`.
//!
//! Per fixture, thirteen arms from the same start and tolerances:
//! - `rtr`: `fit_rtr` (exact cross-block Hessian, nested profiling);
//! - `rtr_cross_blocks_masked`: `fit_rtr` with every cross block of its Hessian zeroed — issue #21
//!   Q2 in isolation, nothing else changed;
//! - `simultaneous/laplace_at_eta/modes`: the joint step on the Laplace-at-current-eta merit, `eta`
//!   initialized at the conditional modes of the initial `theta` (the only mode search it runs),
//!   the log-determinant's curvature excluded from the model (round 1's baseline);
//! - `simultaneous/laplace_at_eta/modes/exact_curvature`: the same with the log-determinant's
//!   exact fourth-order curvature in the model (round 2, step 1);
//! - `simultaneous/laplace_at_eta/modes/secant_curvature`: the same with a per-subject SR1
//!   secant model of that curvature from third-order gradients only (round 2, step 2);
//! - `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` and
//!   `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region`: the secant model under
//!   the Steihaug–Toint trust region on the joint space instead of Levenberg–Marquardt damping
//!   (round 2, step 3), from the modes and from zero;
//! - `simultaneous/laplace_at_eta/zero`: the same with `eta` initialized at zero (no mode search
//!   anywhere);
//! - `simultaneous/joint_penalized/modes`: the joint step on the joint penalized objective (joint
//!   MAP), for the estimator bias issue #21 Q1 asks about;
//! - `.../non_centered`, four arms (issue #282): the Laplace-merit step from the conditional modes
//!   with each curvature model under Levenberg–Marquardt, and the secant under the trust region,
//!   carrying each subject's random effects as `w` with `eta = B(c) w`
//!   (`LatentCoordinates::NonCentered`) instead of as `eta` itself.
//!
//! `tier4_moderate` carries seven more and a stationarity audit of every arm:
//! `rtr_restarted_from_laplace_at_eta_point` (issue #178), RTR from the first simultaneous arm's
//! final point; and `.../gradient_test_only` (issue #282), the three curvature-model arms from the
//! conditional modes in each state with the objective tolerance at `1e-14` and the plateau's
//! gradient multiple at one, so that a fit can end only on its gradient tolerance.
//!
//! Every simultaneous arm reports the marginal `LaplaceContinuous` objective at its final `theta`
//! with the modes re-converged (post hoc), the gap to RTR's objective, the fixed-effect and Omega
//! distance to RTR's estimate, and how far its carried `eta` ended from the conditional modes.
//! The 6-subject IV fixture from `optimizer_runtime.rs` (issue #21's own) additionally carries the
//! cross-block coupling diagnostic of the exact IFT Hessian.
//!
//! On-demand only (`just joint-simultaneous-step-spike`), not part of `just validation`, so the
//! report is stamped with the revision it was computed at (issue #279; `head` and
//! `working_tree_dirty`, `crates/support/evidence_provenance.rs`). `just validation` renders the
//! README's tables from the committed report and checks them
//! (`validation/scripts/render_joint_simultaneous_step.py --check`). Fixture builders are
//! duplicated from `optimizer_runtime.rs` and `intrinsic_hessian_rtr_ablation.rs` (Cargo examples
//! cannot share symbols; this repo duplicates rather than factoring).

#![allow(clippy::needless_range_loop, clippy::type_complexity)]
use mantra_types::math;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{
    compile_events, load_event_document, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{simulate_population_stochastic, solve_cholesky, SimulationConfig};
use mantra_fit::joint_simultaneous::{
    fit_joint_simultaneous_experimental, EtaInitialization, JointSimultaneousConfig,
    JointSimultaneousResult, JointStepControl, LogDetCurvature, PerSubjectSafeguard,
    SimultaneousMerit, TrustRegionMetric,
};
use mantra_fit::{
    fit_rtr, fit_rtr_block_diagonal_masked_experimental, FitConfig, FitResult, LatentCoordinates,
};
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_model::{
    cholesky_with_damping_floor, load_model_package, AdministrationRoute, ExecutableModelPlan,
    ObservationLikelihood, RuntimePolicy, StructuralComponent,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::json;

#[path = "support/calibration_ladder.rs"]
mod calibration_ladder_support;
#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;
use calibration_ladder_support::population_from_simulated_replicate;

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

fn iv_model(cl: f64, v: f64, omega: [[f64; 2]; 2], sigma_add: f64) -> ExecutableModelPlan {
    let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
    let mut package = load_model_package(bytes).unwrap().package;
    package
        .scientific_model
        .parameters
        .retain(|parameter| parameter.id.0 != "Ka");
    package
        .scientific_model
        .individual_parameters
        .retain(|parameter| parameter.id.0 != "Ka_i");
    package.scientific_model.random_effects[0].effects.pop();
    package.scientific_model.random_effects[0].covariance =
        omega.iter().map(|row| row.to_vec()).collect();
    let StructuralComponent::OneCompartmentLinear {
        administration,
        absorption_rate,
        ..
    } = &mut package.scientific_model.components[0]
    else {
        unreachable!()
    };
    *administration = Some(AdministrationRoute::IvBolus);
    *absorption_rate = None;
    for (id, value) in [("CL", cl), ("V", v)] {
        package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == id)
            .unwrap()
            .value = value;
    }
    package
        .scientific_model
        .parameters
        .retain(|parameter| parameter.id.0 != "SIGMA_PROP");
    package
        .scientific_model
        .parameters
        .iter_mut()
        .find(|parameter| parameter.id.0 == "SIGMA_ADD")
        .unwrap()
        .value = sigma_add;
    package.scientific_model.endpoints[0].likelihood = ObservationLikelihood::AdditiveNormal {
        sigma_add: SemanticId("SIGMA_ADD".into()),
    };
    package.compile().unwrap()
}

fn synthetic_population(
    cl: f64,
    v: f64,
    etas: &[(f64, f64)],
    sigma_add: f64,
    noise_units: &[f64],
) -> SegmentedPopulation {
    let dose = 100.0;
    let times = [0.5, 1.0, 2.0, 4.0, 8.0];
    let mut records = Vec::new();
    let mut source_row = 0;
    for (subject_index, (eta_cl, eta_v)) in etas.iter().enumerate() {
        let subject = SubjectId(format!("subject-{subject_index:02}"));
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time: 0.0,
            order: Some(0),
            source_row,
            event: EventKind::BolusDose { amount: dose },
        });
        source_row += 1;
        let cl_i = cl * math::exp(*eta_cl);
        let v_i = v * math::exp(*eta_v);
        let k = cl_i / v_i;
        for (time_index, time) in times.iter().enumerate() {
            let prediction = dose / v_i * math::exp(-k * time);
            let noise = noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: *time,
                order: None,
                source_row,
                event: EventKind::Observation {
                    value: prediction + sigma_add * noise,
                },
            });
            source_row += 1;
        }
    }
    compile_events(&records).unwrap()
}

const ETAS: [(f64, f64); 6] = [
    (-0.20, 0.10),
    (-0.10, -0.10),
    (0.00, 0.15),
    (0.05, -0.05),
    (0.15, 0.05),
    (0.20, -0.15),
];
const NOISE_UNITS: [f64; 5] = [-0.6, 0.3, 0.5, -0.3, 0.2];

struct Fixture {
    name: &'static str,
    description: &'static str,
    initial: ExecutableModelPlan,
    population: SegmentedPopulation,
}

fn load_fixture(
    name: &'static str,
    description: &'static str,
    initial_bytes: &[u8],
    events_bytes: &[u8],
) -> Fixture {
    Fixture {
        name,
        description,
        initial: load_model_package(initial_bytes)
            .unwrap()
            .package
            .compile()
            .unwrap(),
        population: compile_events(&load_event_document(events_bytes).unwrap().document.records)
            .unwrap(),
    }
}

fn near_singular_omega_bytes(root: &Path) -> Vec<u8> {
    let path = root.join("validation/basic/fixtures/simple_initial.model.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let covariance = &mut value["scientific_model"]["random_effects"][0]["covariance"];
    let var_cl = covariance[0][0].as_f64().unwrap();
    let var_v = covariance[1][1].as_f64().unwrap();
    let near_singular_cov = 0.999 * (var_cl * var_v).sqrt();
    covariance[0][1] = json!(near_singular_cov);
    covariance[1][0] = json!(near_singular_cov);
    serde_json::to_vec(&value).unwrap()
}

fn build_tier6_fixture(root: &Path) -> Fixture {
    let initial_bytes = fs::read(
        root.join("validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_initial.model.json"),
    )
    .unwrap();
    let truth_bytes = fs::read(
        root.join("validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_truth.model.json"),
    )
    .unwrap();
    let events_bytes = fs::read(
        root.join("validation/calibration_ladder/fixtures/tier6_mm_oral_sparse.events.json"),
    )
    .unwrap();
    let initial = load_model_package(&initial_bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let truth = load_model_package(&truth_bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let template =
        compile_events(&load_event_document(&events_bytes).unwrap().document.records).unwrap();
    let policy = RuntimePolicy::default();
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: 21,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: Some("joint-simultaneous-step-tier6".into()),
        capture_failures: true,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let report = simulate_population_stochastic(
        &truth,
        &template,
        &sim_config,
        &policy,
        "joint-simultaneous-step-tier6",
    )
    .expect("tier6 truth simulation must succeed");
    let (population, simulated) = population_from_simulated_replicate(&template, &report, 0);
    assert_eq!(simulated, template.subjects.len());
    Fixture {
        name: "tier6_generic_ode_nonlinear",
        description: "Michaelis-Menten oral sparse tier (nonlinear generic_ode), freshly simulated at seed 21",
        initial,
        population,
    }
}

fn build_fixtures(root: &Path) -> Vec<Fixture> {
    let read = |rel: &str| fs::read(root.join(rel)).unwrap();
    let mut fixtures = vec![Fixture {
        name: "issue21_six_subject_iv",
        description:
            "issue #21's own 6-subject IV-bolus synthetic population (optimizer_runtime.rs), D = 6",
        initial: iv_model(3.2, 24.0, [[0.02, 0.0], [0.0, 0.02]], 0.4),
        population: synthetic_population(4.0, 20.0, &ETAS, 0.1, &NOISE_UNITS),
    }];
    fixtures.push(load_fixture(
        "tier1_well_conditioned",
        "1-compartment additive-error tier (D=5), well-conditioned",
        &read("validation/optimizer_scaling/fixtures/tier1_1cmt_add_initial.model.json"),
        &read("validation/optimizer_scaling/fixtures/tier1_1cmt_add.events.json"),
    ));
    fixtures.push(load_fixture(
        "tier4_moderate",
        "2-compartment mammillary tier (D=13)",
        &read("validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary_initial.model.json"),
        &read("validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary.events.json"),
    ));
    fixtures.push(load_fixture(
        "mixed_domain_chart",
        "real/positive/bounded mixed parameter chart",
        &read("validation/geometric_uncertainty/fixtures/mixed_domain_initial.model.json"),
        &read("validation/geometric_uncertainty/fixtures/population.events.json"),
    ));
    let near_singular = near_singular_omega_bytes(root);
    fixtures.push(load_fixture(
        "near_singular_omega",
        "simple_population with ETA_CL/ETA_V correlation ~0.999 (near-singular Omega)",
        &near_singular,
        &read("validation/basic/fixtures/simple_population.events.json"),
    ));
    // `fixtures/two_compartment_iv_bolus_correlated_etas.model.json` (issue #21's multi-eta
    // generic_ode coverage fixture, added to `population_conditional_nll_closure.rs`'s
    // `logdet_fixtures()`) is deliberately not added here: its companion events file has only 1
    // subject, and a 2x2 correlated Omega needs 3 free log-Cholesky coordinates' worth of
    // subjects to be population-identifiable (`rtr` fails with exactly that validation error).
    // Wiring it into this population-level study needs a freshly simulated multi-subject
    // dataset (`build_tier6_fixture`'s pattern), not a reuse of the single-subject events file —
    // left as a follow-up since the unit-test coverage above is the issue-tracked gap.
    fixtures.push(build_tier6_fixture(root));
    fixtures
}

// ---------------------------------------------------------------------------------------------
// Diagnostics and report rows
// ---------------------------------------------------------------------------------------------

fn frobenius(values: impl Iterator<Item = f64>) -> f64 {
    values.map(|v| v * v).sum::<f64>().sqrt()
}

fn coupling_diagnostic(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> serde_json::Value {
    let (gradient, hessian) =
        population_laplace_nll_implicit_function_theorem_closure(model, population, policy)
            .unwrap();
    let h = &hessian.information.values;
    let g = &gradient.gradient.values;
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let block_of = |i: usize| {
        if i < p {
            0
        } else if i < p + r {
            1
        } else {
            2
        }
    };
    let d = h.len();
    let mut block_diagonal = vec![vec![0.0; d]; d];
    let (mut off, mut on) = (Vec::new(), Vec::new());
    for i in 0..d {
        for j in 0..d {
            if block_of(i) == block_of(j) {
                block_diagonal[i][j] = h[i][j];
                on.push(h[i][j]);
            } else {
                off.push(h[i][j]);
            }
        }
    }
    let direction = |matrix: &[Vec<f64>]| -> Vec<f64> {
        let mut damping = 0.0;
        let lower = cholesky_with_damping_floor(matrix, &mut damping).unwrap();
        solve_cholesky(&lower, g)
            .unwrap()
            .iter()
            .map(|v| -v)
            .collect()
    };
    let full = direction(h);
    let masked = direction(&block_diagonal);
    let dot: f64 = full.iter().zip(&masked).map(|(a, b)| a * b).sum();
    json!({
        "off_diagonal_to_block_diagonal_frobenius_ratio": frobenius(off.into_iter()) / frobenius(on.into_iter()),
        "newton_direction_cosine_full_vs_block_diagonal": dot / (frobenius(full.iter().copied()) * frobenius(masked.iter().copied())).max(1e-300),
        "gradient_norm": frobenius(g.iter().copied()),
    })
}

fn compile_scientific_model(model: &mantra_model::ScientificModel) -> ExecutableModelPlan {
    load_model_package(
        &serde_json::to_vec(&json!({"schema_version": "mantra.model-package/v1alpha5", "scientific_model": model, "data_bindings": [], "capability_requirements": [], "extensions": {}})).unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap()
}

/// Issue #178's third acceptance bullet: is an arm's final point a genuine local optimum of the
/// marginal `LaplaceContinuous` objective? Re-converges the modes there and reports the exact
/// implicit-function-theorem gradient norm and the smallest eigenvalue of the dense Laplace
/// Hessian (`[fixed_log; residual_log; omega_log_cholesky]` chart): gradient at zero and a
/// positive spectrum is a strict local minimum; a large gradient is not a stationary point at
/// all. Run for every arm on `tier4_moderate`, the fixture with more than one stationary point.
fn stationarity_audit(
    model: &mantra_model::ScientificModel,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> serde_json::Value {
    let plan = compile_scientific_model(model);
    match population_laplace_nll_implicit_function_theorem_closure(&plan, population, policy) {
        Ok((gradient, hessian)) => {
            let marginal_gradient_norm = frobenius(gradient.gradient.values.iter().copied());
            let failed_subjects = hessian.failed_subjects.len();
            // A Hessian the eigensolver refuses (not finite, or not diagonalized) is this arm's
            // result, not the run's: the gradient norm stands and the spectrum is an error.
            match mantra_manifolds::symmetric_eigenvalues(&hessian.information.values) {
                Ok(eigenvalues) => json!({
                    "marginal_gradient_norm": marginal_gradient_norm,
                    "hessian_min_eigenvalue": eigenvalues.iter().copied().fold(f64::INFINITY, f64::min),
                    "hessian_max_eigenvalue": eigenvalues.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    "failed_subjects": failed_subjects,
                }),
                Err(error) => json!({
                    "marginal_gradient_norm": marginal_gradient_norm,
                    "failed_subjects": failed_subjects,
                    "error": error.to_string(),
                }),
            }
        }
        Err(error) => json!({"error": error.to_string()}),
    }
}

/// Smallest eigenvalue of Omega's correlation matrix: unit-free, one for a diagonal Omega and zero
/// where Omega is singular. A fit that ends near zero has ended on the boundary of the
/// positive-definite cone, where a gradient tolerance and a Hessian spectrum mean something else.
fn omega_correlation_min_eigenvalue(omega: &[Vec<f64>]) -> Option<f64> {
    let n = omega.len();
    let correlation: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| 0.5 * (omega[i][j] + omega[j][i]) / (omega[i][i] * omega[j][j]).sqrt())
                .collect()
        })
        .collect();
    mantra_manifolds::symmetric_eigenvalues(&correlation)
        .ok()
        .map(|values| values.into_iter().fold(f64::INFINITY, f64::min))
}

fn parameters_json(model: &mantra_model::ScientificModel) -> BTreeMap<String, f64> {
    model
        .parameters
        .iter()
        .map(|p| (p.id.0.clone(), p.value))
        .collect()
}

fn trace_json(iterations: &[mantra_fit::FitIteration]) -> Vec<serde_json::Value> {
    iterations
        .iter()
        .map(|i| json!({"iteration": i.iteration, "objective": i.objective, "gradient_norm": i.gradient_norm, "step": i.step, "rejected": i.rejection_reason.is_some(), "rejection_reason": i.rejection_reason, "trust_region_radius": i.trust_region_radius}))
        .collect()
}

fn max_relative_distance(a: &BTreeMap<String, f64>, b: &BTreeMap<String, f64>) -> f64 {
    a.iter()
        .filter_map(|(id, value)| {
            b.get(id)
                .map(|reference| ((value - reference) / reference.abs().max(1e-12)).abs())
        })
        .fold(0.0, f64::max)
}

fn rtr_json(
    label: &str,
    result: &FitResult,
    wall_ms: f64,
    reference: Option<&FitResult>,
    stationarity: Option<serde_json::Value>,
) -> serde_json::Value {
    let parameters = parameters_json(&result.model);
    json!({
        "arm": label,
        "stationarity": stationarity,
        "optimizer": result.optimizer,
        "converged": result.converged,
        "outer_iterations": result.iterations.len(),
        "wall_ms": wall_ms,
        "marginal_objective": result.objective,
        "marginal_objective_gap_to_rtr": reference.map(|r| result.objective - r.objective),
        "parameters": parameters,
        "omega": result.model.random_effects[0].covariance,
        "omega_correlation_min_eigenvalue": omega_correlation_min_eigenvalue(&result.model.random_effects[0].covariance),
        "fixed_effect_max_relative_distance_to_rtr": reference.map(|r| max_relative_distance(&parameters_json(&result.model), &parameters_json(&r.model))),
        "boundary_diagnostics": result.boundary_diagnostics,
        "trace": trace_json(&result.iterations),
    })
}

/// The suffix of an arm that can end only on its gradient tolerance.
const GRADIENT_TEST_ONLY: &str = "gradient_test_only";

fn simultaneous_json(
    label: &str,
    result: &JointSimultaneousResult,
    wall_ms: f64,
    reference: &FitResult,
    stationarity: Option<serde_json::Value>,
    (logdet_curvature, step_control, latent_coordinates): (
        LogDetCurvature,
        JointStepControl,
        LatentCoordinates,
    ),
) -> serde_json::Value {
    let parameters = parameters_json(&result.model);
    let omega = &result.model.random_effects[0].covariance;
    let rtr_omega = &reference.model.random_effects[0].covariance;
    let omega_diag_ratio: Vec<f64> = (0..omega.len())
        .map(|i| omega[i][i] / rtr_omega[i][i])
        .collect();
    json!({
        "arm": label,
        "stationarity": stationarity,
        "optimizer": result.optimizer,
        "metric": result.metric,
        "logdet_curvature": logdet_curvature,
        "step_control": step_control,
        "latent_coordinates": latent_coordinates,
        "converged": result.converged,
        "outer_iterations": result.iterations.len(),
        "wall_ms": wall_ms,
        "trial_evaluations": result.counters.trial_evaluations,
        "mode_searches": result.counters.mode_searches,
        "merit_value": result.merit_value,
        "marginal_objective": result.marginal_objective_at_reconverged_modes,
        "marginal_objective_gap_to_rtr": result.marginal_objective_at_reconverged_modes - reference.objective,
        "parameters": parameters,
        "omega": omega,
        "omega_correlation_min_eigenvalue": omega_correlation_min_eigenvalue(omega),
        "omega_diagonal_ratio_to_rtr": omega_diag_ratio,
        "fixed_effect_max_relative_distance_to_rtr": max_relative_distance(&parameters_json(&result.model), &parameters_json(&reference.model)),
        "final_eta_distance_to_modes": result.final_eta_distance_to_modes,
        "final_eta_gradient_norm": result.eta_gradient_norms.last().copied(),
        "final_damping": result.dampings.last().copied(),
        "boundary_diagnostics": result.boundary_diagnostics,
        "trace": trace_json(&result.iterations),
        "eta_gradient_norms": result.eta_gradient_norms,
    })
}

fn parse_args() -> (PathBuf, usize) {
    let mut output = None;
    let mut max_iterations = 200usize;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--output" => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--max-iterations" => {
                max_iterations = args[i + 1]
                    .parse()
                    .expect("--max-iterations takes an integer");
                i += 2;
            }
            other => panic!("unknown argument '{other}'"),
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = output.unwrap_or_else(|| {
        root.join("validation/joint_simultaneous_step/reports/joint_simultaneous_step_spike.json")
    });
    (output, max_iterations)
}

fn main() {
    let (output, max_iterations) = parse_args();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut payload = json!({
        "spike": "joint_simultaneous_step_spike",
        "issue": 21,
        "max_iterations": max_iterations,
        "logical_cores": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
    });
    // Before any work: the stamp describes the tree this binary was built from.
    evidence_provenance::stamp(&mut payload, &root);
    let run_start = Instant::now();
    let policy = RuntimePolicy::default();
    let rtr_config = FitConfig {
        max_iterations,
        ..FitConfig::default()
    };
    // `gradient_test_only` asks for the gradient tolerance itself. The objective tolerance at
    // 1e-14 is not enough: an accepted step of length 3e-10 changes the objective by exactly
    // zero in floating point, which is within any objective tolerance, and the plateau rule then
    // ended the centered trust region on Tier 4 at a gradient of 6.7e-4 (issue #50's rerun). The
    // plateau's gradient multiple at one makes that branch hold only where the gradient test
    // already does.
    let simultaneous_config = |merit,
                               eta_initialization,
                               logdet_curvature,
                               step_control,
                               latent_coordinates,
                               gradient_test_only: bool| {
        JointSimultaneousConfig {
            fit: FitConfig {
                max_iterations,
                gradient_tolerance: 1e-4,
                objective_tolerance: if gradient_test_only {
                    1e-14
                } else {
                    FitConfig::default().objective_tolerance
                },
                plateau_gradient_multiplier: if gradient_test_only {
                    1.0
                } else {
                    FitConfig::default().plateau_gradient_multiplier
                },
                latent_coordinates,
                ..FitConfig::default()
            },
            merit,
            eta_initialization,
            logdet_curvature,
            step_control,
            trust_region_metric: TrustRegionMetric::BlockJacobi,
            per_subject_safeguard: PerSubjectSafeguard::Disabled,
        }
    };
    let mut fixtures_json = Vec::new();
    for fixture in build_fixtures(&root) {
        println!(
            "{}: {} ({} subjects)",
            fixture.name,
            fixture.description,
            fixture.population.subjects.len()
        );
        let mut arms = Vec::new();
        let start = Instant::now();
        let rtr = fit_rtr(&fixture.initial, &fixture.population, &policy, &rtr_config);
        let rtr_wall = start.elapsed().as_secs_f64() * 1000.0;
        let rtr = match rtr {
            Ok(result) => result,
            Err(error) => {
                println!("  rtr FAILED: {error}");
                fixtures_json.push(json!({"fixture": fixture.name, "description": fixture.description, "rtr_error": error.to_string(), "arms": []}));
                continue;
            }
        };
        println!(
            "  {:<64} converged={} outer={:>3} marginal={:.6} wall={:.0} ms",
            "rtr",
            rtr.converged,
            rtr.iterations.len(),
            rtr.objective,
            rtr_wall
        );
        let audit = |model: &mantra_model::ScientificModel| {
            (fixture.name == "tier4_moderate")
                .then(|| stationarity_audit(model, &fixture.population, &policy))
        };
        arms.push(rtr_json("rtr", &rtr, rtr_wall, None, audit(&rtr.model)));

        let start = Instant::now();
        match fit_rtr_block_diagonal_masked_experimental(
            &fixture.initial,
            &fixture.population,
            &policy,
            &rtr_config,
        ) {
            Ok(result) => {
                let wall = start.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "  {:<64} converged={} outer={:>3} marginal={:.6} wall={:.0} ms",
                    "rtr_cross_blocks_masked",
                    result.converged,
                    result.iterations.len(),
                    result.objective,
                    wall
                );
                arms.push(rtr_json(
                    "rtr_cross_blocks_masked",
                    &result,
                    wall,
                    Some(&rtr),
                    audit(&result.model),
                ));
            }
            Err(error) => {
                println!("  rtr_cross_blocks_masked FAILED: {error}");
                arms.push(json!({"arm": "rtr_cross_blocks_masked", "converged": false, "error": error.to_string()}));
            }
        }
        let mut restart_points: Vec<ExecutableModelPlan> = Vec::new();
        use EtaInitialization::{ConditionalModes, Zero};
        use JointStepControl::{LevenbergMarquardt, TrustRegion};
        use LatentCoordinates::{Centered, NonCentered};
        use LogDetCurvature::{Exact, Excluded, Secant};
        use SimultaneousMerit::{JointPenalized, LaplaceAtCurrentEta};
        let mut settings = vec![
            (
                "simultaneous/laplace_at_eta/modes",
                LaplaceAtCurrentEta,
                ConditionalModes,
                Excluded,
                LevenbergMarquardt,
                Centered,
            ),
            (
                "simultaneous/laplace_at_eta/modes/exact_curvature",
                LaplaceAtCurrentEta,
                ConditionalModes,
                Exact,
                LevenbergMarquardt,
                Centered,
            ),
            (
                "simultaneous/laplace_at_eta/modes/secant_curvature",
                LaplaceAtCurrentEta,
                ConditionalModes,
                Secant,
                LevenbergMarquardt,
                Centered,
            ),
            (
                "simultaneous/laplace_at_eta/modes/secant_curvature/trust_region",
                LaplaceAtCurrentEta,
                ConditionalModes,
                Secant,
                TrustRegion,
                Centered,
            ),
            (
                "simultaneous/laplace_at_eta/zero",
                LaplaceAtCurrentEta,
                Zero,
                Excluded,
                LevenbergMarquardt,
                Centered,
            ),
            (
                "simultaneous/laplace_at_eta/zero/secant_curvature/trust_region",
                LaplaceAtCurrentEta,
                Zero,
                Secant,
                TrustRegion,
                Centered,
            ),
            (
                "simultaneous/joint_penalized/modes",
                JointPenalized,
                ConditionalModes,
                Excluded,
                LevenbergMarquardt,
                Centered,
            ),
            (
                "simultaneous/laplace_at_eta/modes/non_centered",
                LaplaceAtCurrentEta,
                ConditionalModes,
                Excluded,
                LevenbergMarquardt,
                NonCentered,
            ),
            (
                "simultaneous/laplace_at_eta/modes/exact_curvature/non_centered",
                LaplaceAtCurrentEta,
                ConditionalModes,
                Exact,
                LevenbergMarquardt,
                NonCentered,
            ),
            (
                "simultaneous/laplace_at_eta/modes/secant_curvature/non_centered",
                LaplaceAtCurrentEta,
                ConditionalModes,
                Secant,
                LevenbergMarquardt,
                NonCentered,
            ),
            (
                "simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered",
                LaplaceAtCurrentEta,
                ConditionalModes,
                Secant,
                TrustRegion,
                NonCentered,
            ),
        ];
        if fixture.name == "tier4_moderate" {
            // Issue #282: the optimum is on the boundary of the positive-definite cone. The three
            // curvature-model arms in each state again, to the gradient tolerance itself.
            settings.extend([
                (
                    "simultaneous/laplace_at_eta/modes/exact_curvature/gradient_test_only",
                    LaplaceAtCurrentEta,
                    ConditionalModes,
                    Exact,
                    LevenbergMarquardt,
                    Centered,
                ),
                (
                    "simultaneous/laplace_at_eta/modes/secant_curvature/gradient_test_only",
                    LaplaceAtCurrentEta,
                    ConditionalModes,
                    Secant,
                    LevenbergMarquardt,
                    Centered,
                ),
                (
                    "simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/gradient_test_only",
                    LaplaceAtCurrentEta,
                    ConditionalModes,
                    Secant,
                    TrustRegion,
                    Centered,
                ),
                (
                    "simultaneous/laplace_at_eta/modes/exact_curvature/non_centered/gradient_test_only",
                    LaplaceAtCurrentEta,
                    ConditionalModes,
                    Exact,
                    LevenbergMarquardt,
                    NonCentered,
                ),
                (
                    "simultaneous/laplace_at_eta/modes/secant_curvature/non_centered/gradient_test_only",
                    LaplaceAtCurrentEta,
                    ConditionalModes,
                    Secant,
                    LevenbergMarquardt,
                    NonCentered,
                ),
                (
                    "simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered/gradient_test_only",
                    LaplaceAtCurrentEta,
                    ConditionalModes,
                    Secant,
                    TrustRegion,
                    NonCentered,
                ),
            ]);
        }
        for (label, merit, init, curvature, control, latent) in settings {
            let start = Instant::now();
            match fit_joint_simultaneous_experimental(
                &fixture.initial,
                &fixture.population,
                &policy,
                &simultaneous_config(
                    merit,
                    init,
                    curvature,
                    control,
                    latent,
                    label.ends_with(GRADIENT_TEST_ONLY),
                ),
            ) {
                Ok(result) => {
                    let wall = start.elapsed().as_secs_f64() * 1000.0;
                    println!(
                        "  {:<64} converged={} outer={:>3} marginal={:.6} gap={:+.2e} eta_dist={:.1e} trials={} wall={:.0} ms",
                        label,
                        result.converged,
                        result.iterations.len(),
                        result.marginal_objective_at_reconverged_modes,
                        result.marginal_objective_at_reconverged_modes - rtr.objective,
                        result.final_eta_distance_to_modes,
                        result.counters.trial_evaluations,
                        wall
                    );
                    if label == "simultaneous/laplace_at_eta/modes" {
                        restart_points.push(compile_scientific_model(&result.model));
                    }
                    arms.push(simultaneous_json(
                        label,
                        &result,
                        wall,
                        &rtr,
                        audit(&result.model),
                        (curvature, control, latent),
                    ));
                }
                Err(error) => {
                    println!("  {label} FAILED: {error}");
                    arms.push(
                        json!({"arm": label, "converged": false, "error": error.to_string()}),
                    );
                }
            }
        }
        if fixture.name == "tier4_moderate" {
            // Issue #178: is the lower stationary point the simultaneous arms reach a genuine
            // local optimum of the marginal objective? Restart RTR there and audit where it stops.
            if let Some(model) = restart_points.first() {
                let start = Instant::now();
                match fit_rtr(model, &fixture.population, &policy, &rtr_config) {
                    Ok(result) => {
                        let wall = start.elapsed().as_secs_f64() * 1000.0;
                        println!(
                            "  {:<64} converged={} outer={:>3} marginal={:.6} wall={:.0} ms",
                            "rtr_restarted_from_laplace_at_eta_point",
                            result.converged,
                            result.iterations.len(),
                            result.objective,
                            wall
                        );
                        arms.push(rtr_json(
                            "rtr_restarted_from_laplace_at_eta_point",
                            &result,
                            wall,
                            Some(&rtr),
                            audit(&result.model),
                        ));
                    }
                    Err(error) => {
                        println!("  rtr_restarted_from_laplace_at_eta_point FAILED: {error}");
                        arms.push(json!({"arm": "rtr_restarted_from_laplace_at_eta_point", "converged": false, "error": error.to_string()}));
                    }
                }
            }
        }
        let coupling = if fixture.name == "issue21_six_subject_iv" {
            let fitted = compile_scientific_model(&rtr.model);
            Some(json!({
                "at_start": coupling_diagnostic(&fixture.initial, &fixture.population, &policy),
                "at_rtr_optimum": coupling_diagnostic(&fitted, &fixture.population, &policy),
            }))
        } else {
            None
        };
        fixtures_json.push(json!({
            "fixture": fixture.name,
            "description": fixture.description,
            "subjects": fixture.population.subjects.len(),
            "coupling": coupling,
            "arms": arms,
        }));
    }
    payload["total_wall_ms"] = json!(run_start.elapsed().as_secs_f64() * 1000.0);
    payload["fixtures"] = json!(fixtures_json);
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&output, serde_json::to_vec_pretty(&payload).unwrap()).unwrap();
    println!("wrote {}", output.display());
}
