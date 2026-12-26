//! Issue #137 phase 5: the benchmark matrix behind the phase 4 solver spike's decision gate.
//!
//! Sweeps `{bdf, tsit45, esdirk34, rodas4} x {value_only, first_order, second_order, higher_order}`
//! across three `generic_ode` fixtures chosen to separate the questions the issue asks:
//!
//! - `linear_twin`: linear one-compartment elimination, narrow joint dimension (2). Every method
//!   should agree closely here; this is the "nothing is stiff, nothing is wide" control.
//! - `mm_stiff`: nonlinear Michaelis-Menten elimination with `VMAX/KM = 100`, engineered for a
//!   genuine timescale separation (near-zero-order while `C >> KM`, then a fast first-order-like
//!   decay once `C` crosses `KM`) — the "physical model may or may not be stiff" question.
//! - `wide_carrier`: linear one-compartment elimination again (so cross-solver disagreement can
//!   only come from the augmented derivative system, not physical-model nonlinearity), but with
//!   5 extra structural fixed effects multiplying the elimination rate, widening the joint
//!   `[fixed_log; eta]` dimension to 7 — stresses the higher-order path's sparse block width
//!   without also being stiff, isolating "does the augmented system get expensive/stiff on its
//!   own" from "is the physical model stiff."
//!
//! Every fixture is compared to `bdf` at the *same* derivative order — `bdf` is this repository's
//! existing validated default, not an independent oracle. A method genuinely failing (step-budget
//! exceeded, minimum step reached) on a fixture it isn't suited for is a *result*, recorded as
//! such, not a harness bug to work around.
//!
//! **Scope limits** (see `validation/generic_ode_solver_comparison/README.md`'s own copy of this):
//! this is single-subject raw-solve cost/accuracy, not a full population fit — extending
//! `ode_fit_cost_comparison.rs`'s pattern to every method/order/fixture combination here would
//! have multiplied this harness's size several-fold for marginal additional evidence, since every
//! `generic_ode` solve this harness measures is exactly the same call `evaluate_population` itself
//! makes per subject per outer/inner iteration — the per-solve cost this harness reports *is* the
//! per-fit-iteration cost, just not multiplied out by an iteration count that depends on unrelated
//! optimizer behavior. No new independent oracle is built for `mm_stiff`/`wide_carrier` (matching
//! the phase 1 planning decision already applied to `validation/ode_fit_cost`-style fixtures in
//! this spike): cross-solver and bdf-baseline agreement only.
//!
//! Generates `validation/generic_ode_solver_comparison/reports/generic_ode_solver_comparison.json`.
//! On-demand only (`just generic-ode-solver-comparison-spike`) — deliberately not part of
//! `just validation`, matching `validation/solver-spike`'s precedent for exploratory investigations.

use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
    telemetry,
};
use mantra_model::{
    Endpoint, ExecutableModelPlan, Expression, GenericOdeDosing, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GradingPolicy, IndividualParameter, ObservationLikelihood,
    ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
    ScientificModel, StructuralComponent,
};
use mantra_types::{SemanticId, SubjectId, Unit};
use serde::Serialize;

const METHODS: [GenericOdeSolverMethod; 4] = [
    GenericOdeSolverMethod::Bdf,
    GenericOdeSolverMethod::Tsit45,
    GenericOdeSolverMethod::Esdirk34,
    GenericOdeSolverMethod::Rodas4,
];

/// Repeats per (fixture, order, method) for the wall-time estimate — median of a small number of
/// repeats, following this codebase's existing `Instant`-based timing convention
/// (`optimizer_scaling_benchmark.rs`) rather than a full statistical benchmark harness.
const TIMING_REPEATS: usize = 5;

fn method_label(method: GenericOdeSolverMethod) -> &'static str {
    match method {
        GenericOdeSolverMethod::Bdf => "bdf",
        GenericOdeSolverMethod::Tsit45 => "tsit45",
        GenericOdeSolverMethod::Esdirk34 => "esdirk34",
        GenericOdeSolverMethod::Rodas4 => "rodas4",
        // Issue #145 phase 1: not in this benchmark's `METHODS` sweep yet; see
        // `rodas4_jet_comparison.rs` for the dedicated jet-valued-vs-widened comparison.
        GenericOdeSolverMethod::Auto => "auto",
        GenericOdeSolverMethod::Rodas4Jet => "rodas4_jet",
        GenericOdeSolverMethod::Tsit45Jet => "tsit45_jet",
        GenericOdeSolverMethod::Vern7Jet => "vern7_jet",
        GenericOdeSolverMethod::Rodas4StaticBdf => "rodas4_static_bdf",
    }
}

fn policy_for(order: &str, method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy::default();
    match order {
        "value_only" => policy.value_only = method,
        "first_order" => policy.first_order = method,
        "second_order" => policy.second_order = method,
        "higher_order" => policy.higher_order = method,
        other => unreachable!("unknown order label {other}"),
    }
    policy
}

fn max_diff(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() != b.len() {
        return None;
    }
    Some(
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max),
    )
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

/// One fixture: a compiled `generic_ode` plan, a single representative subject, and the eta point
/// to evaluate every method/order at.
struct Fixture {
    name: &'static str,
    description: &'static str,
    plan: ExecutableModelPlan,
    subject: mantra_data::SubjectEvents,
    eta: Vec<f64>,
}

fn observation_records(subject: &str, times: &[f64], next_row: &mut usize) -> Vec<EventRecord> {
    times
        .iter()
        .map(|&time| {
            let record = EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(subject.into()),
                time,
                order: None,
                source_row: *next_row,
                // Unused: this harness never evaluates a likelihood, only raw `simulate_subject*`
                // calls, which read only the record's `time`.
                event: EventKind::Observation { value: 0.0 },
            };
            *next_row += 1;
            record
        })
        .collect()
}

fn one_subject(model: ScientificModel, dose: f64, times: &[f64], eta: Vec<f64>) -> Fixture {
    let name = model.id.0.clone();
    let plan = model.compile().unwrap_or_else(|e| {
        panic!("fixture {name} failed to compile: {e}");
    });
    let mut row = 0usize;
    let mut records = vec![EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time: 0.0,
        order: Some(0),
        source_row: row,
        event: EventKind::BolusDose { amount: dose },
    }];
    row += 1;
    records.extend(observation_records("s1", times, &mut row));
    let population: SegmentedPopulation =
        compile_events(&records).expect("fixture population compiles");
    let subject = population.subjects.into_iter().next().expect("one subject");
    Fixture {
        name: Box::leak(name.into_boxed_str()),
        description: "",
        plan,
        subject,
        eta,
    }
}

/// Linear one-compartment IV-bolus elimination, one fixed effect (`CL`), joint dimension 2 — the
/// "nothing is stiff, nothing is wide" control.
fn linear_twin_fixture() -> Fixture {
    let model = ScientificModel {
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
        id: SemanticId("linear_twin".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: 0.3,
                unit: Unit::new("1/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_ADD".into()),
                value: 1.0,
                unit: Unit::new("ng/mL").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Residual,
            },
        ],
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
        components: vec![StructuralComponent::GenericOde {
            reactions: Default::default(),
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
            history: Default::default(),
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
    };
    let mut fixture = one_subject(model, 100.0, &[0.5, 1.0, 2.0, 4.0, 8.0], vec![0.1]);
    fixture.description = "linear elimination, joint dimension 2 (control)";
    fixture
}

/// Nonlinear Michaelis-Menten elimination (`dC/dt = -VMAX*C/(KM+C)`) with `VMAX = 50`,
/// `KM = 0.5`, dose `100`: near-zero-order (rate saturated at `~VMAX`) while `C >> KM`, then a
/// fast (`VMAX/KM = 100`/h effective first-order rate) transition once `C` drops toward `KM` —
/// a genuine local timescale separation, not just "the model happens to be nonlinear". Joint
/// dimension 3 (`VMAX`, `KM`, `ETA_VMAX`).
fn mm_stiff_fixture() -> Fixture {
    let model = ScientificModel {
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
        id: SemanticId("mm_stiff".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("VMAX".into()),
                value: 50.0,
                unit: Unit::new("ng/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("KM".into()),
                value: 0.5,
                unit: Unit::new("ng/mL").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_ADD".into()),
                value: 1.0,
                unit: Unit::new("ng/mL").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            level: Default::default(),
            id: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_VMAX".into())],
            covariance: vec![vec![0.04]],
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
        individual_parameters: vec![
            IndividualParameter {
                id: SemanticId("VMAX_i".into()),
                unit: Unit::new("ng/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        Expression::Fixed {
                            id: SemanticId("VMAX".into()),
                        },
                        Expression::Exp {
                            arg: Box::new(Expression::RandomEffect {
                                id: SemanticId("ETA_VMAX".into()),
                            }),
                        },
                    ],
                },
            },
            IndividualParameter {
                id: SemanticId("KM_i".into()),
                unit: Unit::new("ng/mL").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("KM".into()),
                },
            },
        ],
        components: vec![StructuralComponent::GenericOde {
            reactions: Default::default(),
            state_units: Default::default(),
            initial_state: Default::default(),
            id: SemanticId("PK".into()),
            compartments: vec![SemanticId("Central".into())],
            derivatives: vec![Expression::Negate {
                arg: Box::new(Expression::Divide {
                    numerator: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Individual {
                                id: SemanticId("VMAX_i".into()),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                    denominator: Box::new(Expression::Add {
                        args: vec![
                            Expression::Individual {
                                id: SemanticId("KM_i".into()),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }),
            }],
            dosing: GenericOdeDosing::Direct {
                dose_compartment: SemanticId("Central".into()),
            },
            assignments: Vec::new(),
            history: Default::default(),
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
    };
    let times = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0];
    let mut fixture = one_subject(model, 100.0, &times, vec![0.1]);
    fixture.description =
        "nonlinear Michaelis-Menten elimination, VMAX/KM = 100/h effective rate once C < KM";
    fixture
}

/// Linear elimination again (so any cross-solver disagreement is attributable to the *augmented*
/// system alone, never physical-model nonlinearity), but `CL_i = CL0 * exp(B1+..+B5+ETA_CL)`:
/// 5 extra structural fixed effects (nominally zero, so `CL_i` at the evaluated point equals
/// `linear_twin`'s `CL_i` exactly) widen the joint dimension to 7, stressing the higher-order
/// path's sparse chunk width without changing the physical dynamics at all.
fn wide_carrier_fixture() -> Fixture {
    let extra_ids = ["B1", "B2", "B3", "B4", "B5"];
    let mut parameters = vec![
        PopulationParameter {
            id: SemanticId("CL0".into()),
            value: 0.3,
            unit: Unit::new("1/h").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
        PopulationParameter {
            id: SemanticId("SIGMA_ADD".into()),
            value: 1.0,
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
    let model = ScientificModel {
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
            history: Default::default(),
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
    };
    let mut fixture = one_subject(model, 100.0, &[0.5, 1.0, 2.0, 4.0, 8.0], vec![0.1]);
    fixture.description = "linear elimination, joint dimension 7 (5 inert extra fixed effects)";
    fixture
}

#[derive(Serialize)]
struct RunResult {
    fixture: String,
    fixture_description: String,
    order: String,
    method: String,
    ok: bool,
    error: Option<String>,
    wall_time_ms_median: Option<f64>,
    telemetry: Option<telemetry::OrderTelemetry>,
    prediction_max_abs_diff_vs_bdf: Option<f64>,
    gradient_max_abs_diff_vs_bdf: Option<f64>,
    hessian_max_abs_diff_vs_bdf: Option<f64>,
}

#[derive(Serialize)]
struct Report {
    schema_version: String,
    description: String,
    runs: Vec<RunResult>,
}

/// `telemetry::SolveOrder::label()` uses `"value"/"first"/"second"/"higher"`; this harness's own
/// order names (`GenericOdeSolverPolicy`'s field names) are `"value_only"/"first_order"/
/// "second_order"/"higher_order"` — translate rather than rename either, since each name is
/// already the established convention in its own module.
fn order_telemetry(recorder: &telemetry::Recorder, order_label: &str) -> telemetry::OrderTelemetry {
    let telemetry_label = match order_label {
        "value_only" => "value",
        "first_order" => "first",
        "second_order" => "second",
        "higher_order" => "higher",
        other => unreachable!("unknown order label {other}"),
    };
    recorder
        .snapshot()
        .by_order
        .into_iter()
        .find(|entry| entry.order == telemetry_label)
        .expect("every SolveOrder is always present in a snapshot")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixtures = [
        linear_twin_fixture(),
        mm_stiff_fixture(),
        wide_carrier_fixture(),
    ];

    let mut runs = Vec::new();

    for fixture in &fixtures {
        println!(
            "=== fixture: {} ({}) ===",
            fixture.name, fixture.description
        );

        macro_rules! sweep_order {
            ($order:expr, $extract:expr, $run_once:expr) => {{
                let order = $order;
                let mut baseline_pred: Option<Vec<f64>> = None;
                let mut baseline_grad: Option<Vec<f64>> = None;
                let mut baseline_hess: Option<Vec<f64>> = None;
                for &method in &METHODS {
                    let policy = policy_for(order, method);
                    let recorder = telemetry::Recorder::new();
                    let single = recorder.run(|| $run_once(policy));

                    let (ok, error, pred, grad, hess, telem) = match &single {
                        Ok(value) => {
                            let (pred, grad, hess) = $extract(value);
                            (true, None, Some(pred), grad, hess, Some(order_telemetry(&recorder, order)))
                        }
                        Err(e) => (false, Some(e.to_string()), None, None, None, None),
                    };

                    let mut wall_time_ms_median = None;
                    if ok {
                        let mut times = Vec::with_capacity(TIMING_REPEATS);
                        for _ in 0..TIMING_REPEATS {
                            let started = Instant::now();
                            let _ = $run_once(policy);
                            times.push(started.elapsed().as_secs_f64() * 1000.0);
                        }
                        wall_time_ms_median = Some(median(times));
                    }

                    let (pred_diff, grad_diff, hess_diff) = if method == GenericOdeSolverMethod::Bdf {
                        baseline_pred = pred.clone();
                        baseline_grad = grad.clone();
                        baseline_hess = hess.clone();
                        (None, None, None)
                    } else {
                        (
                            match (&pred, &baseline_pred) {
                                (Some(a), Some(b)) => max_diff(a, b),
                                _ => None,
                            },
                            match (&grad, &baseline_grad) {
                                (Some(a), Some(b)) => max_diff(a, b),
                                _ => None,
                            },
                            match (&hess, &baseline_hess) {
                                (Some(a), Some(b)) => max_diff(a, b),
                                _ => None,
                            },
                        )
                    };

                    println!(
                        "  {order:<12} {:<9} ok={ok:<5} time_ms={:>8} pred_diff={:>10} grad_diff={:>10} hess_diff={:>10}{}",
                        method_label(method),
                        wall_time_ms_median.map(|t| format!("{t:.3}")).unwrap_or_else(|| "-".into()),
                        pred_diff.map(|d| format!("{d:.3e}")).unwrap_or_else(|| "-".into()),
                        grad_diff.map(|d| format!("{d:.3e}")).unwrap_or_else(|| "-".into()),
                        hess_diff.map(|d| format!("{d:.3e}")).unwrap_or_else(|| "-".into()),
                        error.as_ref().map(|e| format!(" error={e}")).unwrap_or_default(),
                    );

                    runs.push(RunResult {
                        fixture: fixture.name.to_string(),
                        fixture_description: fixture.description.to_string(),
                        order: order.to_string(),
                        method: method_label(method).to_string(),
                        ok,
                        error,
                        wall_time_ms_median,
                        telemetry: telem,
                        prediction_max_abs_diff_vs_bdf: pred_diff,
                        gradient_max_abs_diff_vs_bdf: grad_diff,
                        hessian_max_abs_diff_vs_bdf: hess_diff,
                    });
                }
            }};
        }

        sweep_order!(
            "value_only",
            |value: &Vec<mantra_engine::Prediction>| {
                let pred = value.iter().map(|p| p.prediction).collect::<Vec<_>>();
                (pred, None, None)
            },
            |policy| simulate_subject(&fixture.plan, &fixture.subject, &fixture.eta, policy)
        );

        sweep_order!(
            "first_order",
            |value: &Vec<mantra_engine::PredictionSensitivity>| {
                let pred = value
                    .iter()
                    .map(|p| p.prediction.prediction)
                    .collect::<Vec<_>>();
                let grad = value
                    .iter()
                    .flat_map(|p| p.fixed_log_derivatives.iter().chain(&p.eta_derivatives))
                    .copied()
                    .collect::<Vec<_>>();
                (pred, Some(grad), None)
            },
            |policy| simulate_subject_with_sensitivities(
                &fixture.plan,
                &fixture.subject,
                &fixture.eta,
                policy
            )
        );

        sweep_order!(
            "second_order",
            |value: &Vec<mantra_engine::PredictionJointSecondOrderSensitivity>| {
                let pred = value
                    .iter()
                    .map(|p| p.prediction.prediction)
                    .collect::<Vec<_>>();
                let grad = value
                    .iter()
                    .flat_map(|p| p.gradient.iter())
                    .copied()
                    .collect::<Vec<_>>();
                let hess = value
                    .iter()
                    .flat_map(|p| p.hessian.iter().flat_map(|row| row.iter()))
                    .copied()
                    .collect::<Vec<_>>();
                (pred, Some(grad), Some(hess))
            },
            |policy| simulate_subject_with_joint_second_order_sensitivities(
                &fixture.plan,
                &fixture.subject,
                &fixture.eta,
                policy
            )
        );

        sweep_order!(
            "higher_order",
            |value: &Vec<mantra_engine::PredictionJointHigherOrderSensitivity>| {
                let pred = value
                    .iter()
                    .map(|p| p.prediction.prediction)
                    .collect::<Vec<_>>();
                let grad = value
                    .iter()
                    .flat_map(|p| p.dual.d1.iter())
                    .copied()
                    .collect::<Vec<_>>();
                (pred, Some(grad), None)
            },
            |policy| simulate_subject_with_joint_higher_order_sensitivities(
                &fixture.plan,
                &fixture.subject,
                &fixture.eta,
                GradingPolicy::Dense,
                policy
            )
        );
    }

    let report = Report {
        schema_version: "mantra.validation.generic-ode-solver-comparison/v1alpha1".into(),
        description: "Issue #137 phase 5: bdf/tsit45/esdirk34/rodas4 x value/first/second/higher \
            order, across a linear control, a nonlinear stiff, and a wide-augmented-carrier \
            generic_ode fixture. Every non-bdf run is compared to bdf at the same derivative \
            order and fixture; a failed run (step budget/minimum step) is recorded, not treated \
            as a harness error."
            .into(),
        runs,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output_dir = root.join("validation/generic_ode_solver_comparison/reports");
    fs::create_dir_all(&output_dir)?;
    let output_path = output_dir.join("generic_ode_solver_comparison.json");
    fs::write(&output_path, serde_json::to_string_pretty(&report)?)?;
    println!("wrote {}", output_path.display());

    Ok(())
}
