//! Issue #145 phase 2E: the population-fit-level demonstration decision-gate Q7 gates a
//! production follow-up issue on ("a reproducible *end-to-end* advantage"). Every earlier
//! measurement in this spike (phase 1, phase 2C) is a single-subject raw-solve comparison —
//! exactly the same call `evaluate_population`/`fit_natural_gradient` make once per subject per
//! outer/inner iteration, but not multiplied out by a real fit's iteration count and per-subject
//! FIM/curvature evaluations. This example closes that gap, modeled directly on
//! `ode_fit_cost_comparison.rs`'s pattern (population construction, `fit_natural_gradient` call,
//! single-`Instant` timing convention — not the raw-solve spikes' `TIMING_REPEATS` median).
//!
//! Reuses `rodas4_jet_comparison.rs`'s `wide_carrier` model (linear elimination, joint dimension
//! 7, 5 inert extra fixed effects) — the fixture with the clearest single-subject win from phase
//! 1/2C — with an 8-subject synthetic population (`synthetic_population`, same closed-form
//! generation pattern as `ode_fit_cost_comparison.rs`'s own).
//!
//! `RuntimePolicy.generic_ode_solver` is already threaded end-to-end through `fit_natural_gradient`
//! (confirmed by reading `run_descent`/`evaluate_population_with_cache`/`full_gradient*`/
//! `expected_fim_eta_zero` in `crates/mantra-fit/src/lib.rs`) — no new wiring needed here, just
//! setting the policy before the fit call. Both `second_order` and `higher_order` policy fields
//! are set to the same method per run (rather than assuming which internal derivative order a
//! natural-gradient fit actually exercises), so whichever order(s) `fit_natural_gradient` uses
//! internally, they all use the method under test.
//!
//! Generates `validation/rodas4_jet_comparison/reports/rodas4_jet_fit_cost_comparison.json`.
//! On-demand only, folded into `just rodas4-jet-comparison-spike` as a second `cargo run` line —
//! deliberately not part of `just validation`.
use mantra_types::math;

use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation};
use mantra_engine::telemetry;
use mantra_fit::{fit_natural_gradient, FitConfig};
use mantra_model::{
    Endpoint, Expression, GenericOdeDosing, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    IndividualParameter, ObservationLikelihood, ParameterDomain, ParameterRole,
    PopulationParameter, PredictionSource, RandomEffectBlock, RuntimePolicy, ScientificModel,
    StructuralComponent,
};
use mantra_types::{SemanticId, SubjectId, Unit};
use serde::Serialize;

const TRUTH_CL0: f64 = 0.3;
const TRUTH_SIGMA_ADD: f64 = 1.0;
const ETAS: [f64; 8] = [-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2];
const NOISE_UNITS: [f64; 8] = [0.3, -0.2, 0.1, -0.1, 0.25, -0.15, 0.05, -0.3];
const TIMES: [f64; 4] = [0.5, 1.0, 2.0, 4.0];
const DOSE: f64 = 100.0;

/// `wide_carrier`'s model (`rodas4_jet_comparison.rs`'s own doc comment has the full rationale),
/// copied verbatim per this spike's established convention — linear elimination, joint dimension
/// 7 (5 inert extra fixed effects, each nominally 0 so `CL_i` at any evaluated point equals the
/// plain one-compartment kernel's).
fn wide_carrier_model() -> ScientificModel {
    let extra_ids = ["B1", "B2", "B3", "B4", "B5"];
    let mut parameters = vec![
        PopulationParameter {
            id: SemanticId("CL0".into()),
            value: TRUTH_CL0,
            unit: Unit::new("1/h").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
        PopulationParameter {
            id: SemanticId("SIGMA_ADD".into()),
            value: TRUTH_SIGMA_ADD,
            unit: Unit::new("ng/mL").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Residual,
        },
    ];
    for id in extra_ids {
        parameters.push(PopulationParameter {
            id: SemanticId(id.into()),
            value: 0.0,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
    }
    let mut exponent_args = vec![Expression::RandomEffect {
        id: SemanticId("ETA_CL".into()),
    }];
    for id in extra_ids {
        exponent_args.push(Expression::Fixed {
            id: SemanticId(id.into()),
        });
    }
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
        id: SemanticId("wide_carrier".into()),
        parameters,
        random_effects: vec![RandomEffectBlock {
            level: Default::default(),
            id: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            covariance: vec![vec![0.09]],
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
        individual_parameters: vec![IndividualParameter {
            id: SemanticId("CL_i".into()),
            unit: Unit::new("1/h").unwrap(),
            expression: Expression::Multiply {
                args: vec![
                    Expression::Fixed {
                        id: SemanticId("CL0".into()),
                    },
                    Expression::Exp {
                        arg: Box::new(Expression::Add {
                            args: exponent_args,
                        }),
                    },
                ],
            },
        }],
        components: vec![StructuralComponent::GenericOde {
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
        }],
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

/// Same closed-form generation pattern as `ode_fit_cost_comparison.rs::synthetic_population`:
/// `wide_carrier`'s physical dynamics are the plain one-compartment kernel (the 5 extra fixed
/// effects are nominally 0), so `dose * exp(-cl_i * t)` is exact ground truth for data generation
/// regardless of which solver method later fits it.
fn synthetic_population() -> SegmentedPopulation {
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
            event: EventKind::BolusDose { amount: DOSE },
        });
        source_row += 1;
        let cl_i = TRUTH_CL0 * math::exp(*eta_cl);
        for (time_index, &time) in TIMES.iter().enumerate() {
            let prediction = DOSE * math::exp(-cl_i * time);
            let noise = NOISE_UNITS[(subject_index * TIMES.len() + time_index) % NOISE_UNITS.len()];
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time,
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

fn policy_for(method: GenericOdeSolverMethod) -> RuntimePolicy {
    RuntimePolicy {
        generic_ode_solver: GenericOdeSolverPolicy {
            second_order: method,
            higher_order: method,
            ..GenericOdeSolverPolicy::default()
        },
        ..RuntimePolicy::default()
    }
}

fn method_label(method: GenericOdeSolverMethod) -> &'static str {
    match method {
        GenericOdeSolverMethod::Bdf => "bdf",
        GenericOdeSolverMethod::Tsit45 => "tsit45",
        GenericOdeSolverMethod::Esdirk34 => "esdirk34",
        GenericOdeSolverMethod::Rodas4 => "rodas4",
        GenericOdeSolverMethod::Auto => "auto",
        GenericOdeSolverMethod::Rodas4Jet => "rodas4_jet",
        GenericOdeSolverMethod::Tsit45Jet => "tsit45_jet",
        GenericOdeSolverMethod::Vern7Jet => "vern7_jet",
        GenericOdeSolverMethod::Rodas4StaticBdf => "rodas4_static_bdf",
    }
}

#[derive(Serialize)]
struct FitCostSummary {
    method: String,
    converged: bool,
    outer_iterations: usize,
    wall_time_ms: f64,
    final_objective: f64,
    max_abs_fitted_parameter_diff_vs_bdf: Option<f64>,
}

#[derive(Serialize)]
struct Report {
    schema_version: String,
    description: String,
    fit_cost: Vec<FitCostSummary>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let population = synthetic_population();
    let initial = wide_carrier_model()
        .compile()
        .expect("initial model compiles");
    let config = FitConfig {
        max_iterations: 20,
        ..FitConfig::default()
    };

    let methods = [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Rodas4Jet,
    ];
    let mut baseline_coordinates: Option<Vec<f64>> = None;
    let mut fit_cost = Vec::new();

    for &method in &methods {
        let policy = policy_for(method);
        let recorder = telemetry::Recorder::new();
        let (result, wall_time_ms) = recorder.run(|| {
            let start = Instant::now();
            let result = fit_natural_gradient(&initial, &population, &policy, &config);
            (result, start.elapsed().as_secs_f64() * 1000.0)
        });
        let result = result?;

        let fitted_parameters: Vec<f64> = result.model.parameters.iter().map(|p| p.value).collect();
        let diff = baseline_coordinates.as_ref().map(|baseline| {
            fitted_parameters
                .iter()
                .zip(baseline)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        });
        if method == GenericOdeSolverMethod::Bdf {
            baseline_coordinates = Some(fitted_parameters);
        }

        println!(
            "{:<10} {:>3} iterations, {:>9.2} ms wall, converged={}, final NLL={:.4}{}",
            method_label(method),
            result.iterations.len(),
            wall_time_ms,
            result.converged,
            result.objective,
            diff.map(|d| format!(", max_coord_diff_vs_bdf={d:.3e}"))
                .unwrap_or_default(),
        );

        fit_cost.push(FitCostSummary {
            method: method_label(method).to_string(),
            converged: result.converged,
            outer_iterations: result.iterations.len(),
            wall_time_ms,
            final_objective: result.objective,
            max_abs_fitted_parameter_diff_vs_bdf: diff,
        });
    }

    let report = Report {
        schema_version: "mantra.validation.rodas4-jet-fit-cost/v1alpha1".into(),
        description: "Issue #145 phase 2E: bdf/rodas4/rodas4_jet population-fit-level cost \
            comparison on the wide_carrier model (joint dimension 7, 8 subjects), \
            fit_natural_gradient, max_iterations=20. bdf is the baseline, not an independent \
            oracle, matching every other comparison in this spike."
            .into(),
        fit_cost,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output_dir = root.join("validation/rodas4_jet_comparison/reports");
    fs::create_dir_all(&output_dir)?;
    let output_path = output_dir.join("rodas4_jet_fit_cost_comparison.json");
    fs::write(&output_path, serde_json::to_string_pretty(&report)?)?;
    println!("wrote {}", output_path.display());

    Ok(())
}
