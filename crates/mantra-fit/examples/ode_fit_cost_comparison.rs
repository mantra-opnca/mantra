//! Phase 0.3's twin fit-cost fixture (never actually built despite being scoped in the original
//! generic_ode fitting-cost plan): the *same* one-compartment IV-bolus elimination model,
//! expressed once as the closed-form analytical kernel and once as its algebraically identical
//! `generic_ode` transcription, fit at population scale from the same initial guess against the
//! same data.
//!
//! **Volume is fixed at a compile-time constant (1.0), not a free parameter.** The grammar
//! requires `OneCompartmentLinear`'s endpoint to report `CentralConcentration` (= raw state /
//! volume) and `GenericOde`'s endpoint to report the raw `Compartment` state directly — there is
//! no way to make a `GenericOde` endpoint report a volume-divided quantity, since a bolus event
//! always adds its fixed data-level `amount` to the state with no per-model scaling. With `V`
//! fixed at `1.0` in both representations, `CentralConcentration = Compartment / 1 = Compartment`,
//! so the two are the identical scalar quantity and a real population-fit-level comparison is
//! possible; this is a data-analysis validation fixture, not a PK submission, so a volume-free
//! elimination model is a legitimate simplification. `docs/model-ir.md`'s existing analytical/
//! generic_ode equivalence tests in `crates/mantra-engine/src/ode.rs` keep a free `V` but,
//! correspondingly, only ever compare *derivatives* along directions that avoid it, or compare
//! each kernel to its own closed form rather than to each other's raw prediction directly — this
//! fixture needs a genuine population-objective-level comparison, so it sidesteps the asymmetry
//! at the source instead.
//!
//! Two things this checks, kept explicitly separate per the correctness-gate wording issue #117
//! established (bitwise only within one algorithm; solver-tolerance across genuinely different
//! code paths):
//! - **Correctness gate**: at the shared truth coordinates, `evaluate_population`'s objective and
//!   `population_laplace_nll_implicit_function_theorem_closure`'s gradient must agree between the
//!   two representations to solver tolerance. This is not a bitwise gate — the analytical kernel
//!   and diffsol's adaptive BDF stepper are genuinely different numerical paths.
//! - **Cost evidence** (explicitly not a gate): iteration counts, wall time, and — for the
//!   `generic_ode` side only, via `mantra_engine::telemetry` — ODE solve/BDF-step counts, so a
//!   session working on issue #119 (theta-graded jets) or #120 (dose-boundary restarts) has a
//!   standing before/after regression harness instead of re-deriving one each time.
//!
//! Generates `validation/ode_fit_cost/reports/ode_fit_cost_comparison.json`. Wired into
//! `just validation`.
use mantra_types::math;

use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation};
use mantra_engine::{evaluate_population, telemetry};
use mantra_fit::{fit_natural_gradient, FitConfig};
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_model::{
    AdministrationRoute, Endpoint, ExecutableModelPlan, Expression, GenericOdeDosing,
    IndividualParameter, ObservationLikelihood, ParameterDomain, ParameterRole,
    PopulationParameter, PredictionSource, RandomEffectBlock, RuntimePolicy, ScientificModel,
    StructuralComponent,
};
use mantra_types::{SemanticId, SubjectId, Unit};
use serde::Serialize;

const TRUTH_CL: f64 = 0.2;
const TRUTH_OMEGA: f64 = 0.09;
const TRUTH_SIGMA_ADD: f64 = 5.0;
const ETAS: [f64; 8] = [-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2];
const NOISE_UNITS: [f64; 8] = [0.3, -0.2, 0.1, -0.1, 0.25, -0.15, 0.05, -0.3];

/// Shared scaffolding for both representations: one fixed effect `CL` (log-domain, with
/// `ETA_CL`) acting as the sole elimination rate constant (`V` fixed at `1.0`, see module doc),
/// additive-normal residual error, IV bolus dosing into a single `Central` compartment.
fn base_model(cl: f64, omega: f64, sigma_add: f64) -> ScientificModel {
    ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        covariates: Vec::new(),
        id: SemanticId("OdeFitCostTwin".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: cl,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_ADD".into()),
                value: sigma_add,
                unit: Unit::new("ng/mL").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            level: Default::default(),
            id: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            covariance: vec![vec![omega]],
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
        individual_parameters: vec![IndividualParameter {
            id: SemanticId("CL_i".into()),
            unit: Unit::new("L/h").unwrap(),
            expression: Expression::Multiply {
                args: vec![
                    Expression::Fixed {
                        id: SemanticId("CL".into()),
                    },
                    Expression::Exp {
                        arg: Box::new(Expression::RandomEffect {
                            id: SemanticId("ETA_CL".into()),
                        }),
                    },
                ],
            },
        }],
        components: Vec::new(),
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::Compartment {
                id: SemanticId("Central".into()),
            },
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
            },
        }],
        interface: None,
    }
}

/// `mantra_model::PopulationParameter` for `V`, plus the `IndividualParameter` and component
/// wiring an `OneCompartmentLinear` kernel requires, pinned to exactly `1.0` and never fitted —
/// see the module doc for why.
fn analytical_model(cl: f64, omega: f64, sigma_add: f64) -> ExecutableModelPlan {
    let mut model = base_model(cl, omega, sigma_add);
    model.individual_parameters.push(IndividualParameter {
        id: SemanticId("V_i".into()),
        unit: Unit::new("L").unwrap(),
        expression: Expression::Constant { value: 1.0 },
    });
    model.endpoints[0].prediction = PredictionSource::CentralConcentration;
    model.components = vec![StructuralComponent::OneCompartmentLinear {
        initial_state: Default::default(),
        id: SemanticId("PK".into()),
        administration: Some(AdministrationRoute::IvBolus),
        routes: None,
        clearance: SemanticId("CL_i".into()),
        volume: SemanticId("V_i".into()),
        absorption_rate: None,
    }];
    model.compile().expect("analytical twin compiles")
}

fn generic_ode_model(cl: f64, omega: f64, sigma_add: f64) -> ExecutableModelPlan {
    let mut model = base_model(cl, omega, sigma_add);
    model.components = vec![StructuralComponent::GenericOde {
        reactions: Default::default(),
        history: Default::default(),
        state_units: Default::default(),
        initial_state: Default::default(),
        id: SemanticId("PK".into()),
        compartments: vec![SemanticId("Central".into())],
        derivatives: vec![Expression::Negate {
            arg: Box::new(Expression::Multiply {
                args: vec![
                    Expression::Individual {
                        id: SemanticId("CL_i".into()),
                    },
                    Expression::State {
                        id: SemanticId("Central".into()),
                    },
                ],
            }),
        }],
        dosing: GenericOdeDosing::Direct {
            dose_compartment: SemanticId("Central".into()),
        },
        assignments: Vec::new(),
        algebraic: Vec::new(),
        process_noise: None,
    }];
    model.compile().expect("generic_ode twin compiles")
}

/// Deterministic multi-subject IV-bolus data generated directly from the closed-form
/// one-compartment solution — valid ground truth for *both* representations, since with `V` fixed
/// at `1.0` they are the identical scalar quantity at every parameter value, not just at truth.
fn synthetic_population() -> SegmentedPopulation {
    let dose = 100.0;
    let times = [0.5, 1.0, 2.0, 4.0];
    let mut records = Vec::new();
    let mut source_row = 0;
    for (subject_index, eta_cl) in ETAS.iter().enumerate() {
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
        let cl_i = TRUTH_CL * math::exp(*eta_cl);
        for (time_index, time) in times.iter().enumerate() {
            let prediction = dose * math::exp(-cl_i * time);
            let noise = NOISE_UNITS[(subject_index * times.len() + time_index) % NOISE_UNITS.len()];
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: *time,
                order: None,
                source_row,
                event: EventKind::Observation {
                    value: prediction + TRUTH_SIGMA_ADD * noise,
                },
            });
            source_row += 1;
        }
    }
    compile_events(&records).expect("synthetic population compiles")
}

#[derive(Serialize)]
struct CorrectnessGate {
    objective_analytical: f64,
    objective_generic_ode: f64,
    objective_relative_difference: f64,
    gradient_max_absolute_difference: f64,
    gradient_dimension: usize,
    passes_solver_tolerance: bool,
    solver_tolerance: f64,
}

#[derive(Serialize)]
struct FitCostSummary {
    representation: String,
    converged: bool,
    outer_iterations: usize,
    wall_time_ms: f64,
    final_objective: f64,
    telemetry: Option<telemetry::TelemetrySnapshot>,
}

#[derive(Serialize)]
struct Report {
    schema_version: String,
    description: String,
    correctness_gate: CorrectnessGate,
    fit_cost: Vec<FitCostSummary>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let analytical_truth = analytical_model(TRUTH_CL, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let generic_ode_truth = generic_ode_model(TRUTH_CL, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    let population = synthetic_population();
    // The study measures the integrator, also on a model proved affine in its state (issue #139).
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;

    // --- Correctness gate: agreement to solver tolerance at the shared truth coordinates ---
    let solver_tolerance = 1e-6;
    let eval_analytical = evaluate_population(&analytical_truth, &population, &policy)?;
    let eval_generic_ode = evaluate_population(&generic_ode_truth, &population, &policy)?;
    let objective_analytical = eval_analytical.objective_value()?;
    let objective_generic_ode = eval_generic_ode.objective_value()?;
    let objective_relative_difference =
        (objective_analytical - objective_generic_ode).abs() / objective_analytical.abs().max(1.0);

    let (grad_analytical, _) = population_laplace_nll_implicit_function_theorem_closure(
        &analytical_truth,
        &population,
        &policy,
    )?;
    let (grad_generic_ode, _) = population_laplace_nll_implicit_function_theorem_closure(
        &generic_ode_truth,
        &population,
        &policy,
    )?;
    assert_eq!(
        grad_analytical.gradient.values.len(),
        grad_generic_ode.gradient.values.len(),
        "twin models must share the same theta dimension"
    );
    let gradient_max_absolute_difference = grad_analytical
        .gradient
        .values
        .iter()
        .zip(&grad_generic_ode.gradient.values)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let passes_solver_tolerance = objective_relative_difference <= solver_tolerance
        && gradient_max_absolute_difference <= solver_tolerance;

    let correctness_gate = CorrectnessGate {
        objective_analytical,
        objective_generic_ode,
        objective_relative_difference,
        gradient_max_absolute_difference,
        gradient_dimension: grad_analytical.gradient.values.len(),
        passes_solver_tolerance,
        solver_tolerance,
    };

    println!(
        "correctness gate: objective rel. diff {:.3e}, gradient max abs. diff {:.3e} (tolerance {:.0e}) -> {}",
        correctness_gate.objective_relative_difference,
        correctness_gate.gradient_max_absolute_difference,
        solver_tolerance,
        if passes_solver_tolerance { "PASS" } else { "FAIL" }
    );
    if !passes_solver_tolerance {
        return Err(
            "analytical and generic_ode twin models disagree beyond solver tolerance at truth coordinates"
                .into(),
        );
    }

    // --- Cost evidence: fit both representations from the same perturbed initial guess ---
    let initial_analytical = analytical_model(TRUTH_CL * 0.6, 0.04, TRUTH_SIGMA_ADD * 0.6);
    let initial_generic_ode = generic_ode_model(TRUTH_CL * 0.6, 0.04, TRUTH_SIGMA_ADD * 0.6);

    let config = FitConfig {
        max_iterations: 20,
        ..FitConfig::default()
    };

    let mut fit_cost = Vec::new();
    for (label, initial) in [
        ("analytical", &initial_analytical),
        ("generic_ode", &initial_generic_ode),
    ] {
        let recorder = telemetry::Recorder::new();
        let (result, wall_time_ms) = recorder.run(|| {
            let start = Instant::now();
            let result = fit_natural_gradient(initial, &population, &policy, &config);
            (result, start.elapsed().as_secs_f64() * 1000.0)
        });
        let result = result?;
        let snapshot = recorder.snapshot();

        println!(
            "{label:<11} fit: {:>3} iterations, {:>8.2} ms wall, converged={}, final NLL={:.4}",
            result.iterations.len(),
            wall_time_ms,
            result.converged,
            result.objective
        );

        fit_cost.push(FitCostSummary {
            representation: label.to_string(),
            converged: result.converged,
            outer_iterations: result.iterations.len(),
            wall_time_ms,
            final_objective: result.objective,
            telemetry: if label == "generic_ode" {
                Some(snapshot)
            } else {
                None
            },
        });
    }

    let report = Report {
        schema_version: "mantra.validation.ode-fit-cost/v1alpha1".into(),
        description: "Phase 0.3 twin fit-cost fixture: analytical vs. generic_ode one-compartment \
            IV-bolus elimination model (volume fixed at 1.0, see module doc), correctness gate at \
            truth coordinates plus fit-cost evidence from a shared perturbed initial guess."
            .into(),
        correctness_gate,
        fit_cost,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output_dir = root.join("validation/ode_fit_cost/reports");
    fs::create_dir_all(&output_dir)?;
    let output_path = output_dir.join("ode_fit_cost_comparison.json");
    fs::write(&output_path, serde_json::to_string_pretty(&report)?)?;
    println!("wrote {}", output_path.display());

    Ok(())
}
