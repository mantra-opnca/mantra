//! Issue #145 phase 1: the benchmark matrix behind the jet-valued-Rodas4 spike's decision gate.
//!
//! Sweeps `{bdf, rodas4, rodas4_jet} x {second_order, higher_order}` across the same three
//! `generic_ode` fixtures `generic_ode_solver_comparison.rs` (issue #137) already measured —
//! `linear_twin`/`mm_stiff`/`wide_carrier`, copied verbatim here per this codebase's established
//! spike convention (see `newton_block_triangular_spike.rs`'s identical precedent) — so this
//! phase's numbers are directly comparable to #137's own denominators, in particular the
//! documented ~97x `rodas4`-vs-`bdf` Jacobian-cost blowup on `wide_carrier` at higher order,
//! which is exactly what a jet-valued Jacobian (only `n_phys x n_phys`, never
//! `augmented_len x augmented_len`) is supposed to avoid.
//!
//! Only `second_order`/`higher_order` are swept: `GenericOdeSolverMethod::Rodas4Jet` is not wired
//! in at `value_only`/`first_order` this phase (see `crates/mantra-engine/src/ode.rs`'s
//! `rodas4_jet_unimplemented_order` and `crates/mantra-engine/src/rodas4_jet.rs`'s own module
//! doc for why: no augmentation blowup to avoid at those orders, so no new decision-gate
//! evidence in wiring them in).
//!
//! Every non-`bdf` run is compared to `bdf` at the same derivative order/fixture — `bdf` is this
//! repository's existing validated default, not an independent oracle (matching #137's own
//! convention; independent-oracle cross-checks for `rodas4_jet` itself live in
//! `crates/mantra-engine/src/ode.rs`'s `generic_ode_rodas4_jet_*` unit tests and
//! `crates/mantra-engine/src/rodas4_jet.rs`'s `JetLu` unit tests, run under `just check`, not
//! here). A method genuinely failing (step-budget exceeded, minimum step reached) on a fixture
//! it isn't suited for is a *result*, recorded as such, not a harness bug to work around.
//!
//! Phase 2C adds `wide_carrier_15` (dimension 17, extending phase 1's dimension-vs-cost curve
//! past 7), `dense_observations` (50 observation times, stresses run-batched dense-output
//! interpolation), `infusion_boundary` (an actual `EventKind::InfusionStart`/`InfusionStop`
//! segment, not just `BolusDose`), and `stiff_linear` (this spike's first `n_phys > 1` fixture,
//! independently validated against a closed-form `matrix_exponential` oracle in
//! `crates/mantra-engine/src/ode.rs`'s own test suite, not in this wall-time benchmark).
//!
//! **Scope limits** (see `validation/rodas4_jet_comparison/README.md`'s own copy of this): single-
//! subject raw-solve cost/accuracy, not a full population fit (matching #137's own scope
//! decision); no `#131` quiet-tail axis; linear-algebra formulation 2 (primal-factorization
//! reuse) is benchmarked separately, not here.
//!
//! Generates `validation/rodas4_jet_comparison/reports/rodas4_jet_comparison.json`. On-demand
//! only (`just rodas4-jet-comparison-spike`) — deliberately not part of `just validation`,
//! matching `generic_ode_solver_comparison.rs`'s own precedent for exploratory investigations.

use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{
    simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, telemetry,
};
use mantra_model::{
    Endpoint, ExecutableModelPlan, Expression, GenericOdeDosing, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GradingPolicy, IndividualParameter, ObservationLikelihood,
    ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
    ScientificModel, StructuralComponent,
};
use mantra_types::{SemanticId, SubjectId, Unit};
use serde::Serialize;

const METHODS: [GenericOdeSolverMethod; 3] = [
    GenericOdeSolverMethod::Bdf,
    GenericOdeSolverMethod::Rodas4,
    GenericOdeSolverMethod::Rodas4Jet,
];
const ORDERS: [&str; 2] = ["second_order", "higher_order"];

/// `(fixture, order, method)` cells deliberately not run — recorded in the report with
/// `ok: false` and an explanatory `error`, not silently missing (AGENTS.md's "failures stay in
/// denominators" spirit, applied to a *deliberate* skip rather than a genuine failure).
/// `wide_carrier_15`'s `rodas4` at `higher_order` did not complete within 5 minutes: the
/// existing widened system's forward-differenced Jacobian is `augmented_len x augmented_len`,
/// and `augmented_len` scales with the *packed 4th-order symmetric tensor size* at this joint
/// dimension (`chunk_len ~ C(dim+4,4)`, an ~18x jump from `wide_carrier`'s dimension 7 to this
/// fixture's dimension 17) — this is itself real evidence (the blowup issue #137 measured at
/// dimension 7 gets categorically worse, not better, at dimension 17), just not evidence worth
/// spending 5+ minutes of wall time to capture a single number for. `rodas4_jet` has no
/// analogous blowup (its Jacobian is always `n_phys x n_phys`, independent of joint dimension),
/// so it and `bdf` still run at this fixture/order.
const SKIPPED_CELLS: &[(&str, &str, GenericOdeSolverMethod)] = &[(
    "wide_carrier_15",
    "higher_order",
    GenericOdeSolverMethod::Rodas4,
)];

/// Repeats per (fixture, order, method) for the wall-time estimate — median of a small number of
/// repeats, matching `generic_ode_solver_comparison.rs`'s own convention.
const TIMING_REPEATS: usize = 5;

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
    }
}

fn policy_for(order: &str, method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy::default();
    match order {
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
/// to evaluate every method/order at. Copied verbatim from `generic_ode_solver_comparison.rs`
/// (issue #137) — see that file's own doc comment for why each fixture is shaped the way it is.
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
    };
    let mut fixture = one_subject(model, 100.0, &[0.5, 1.0, 2.0, 4.0, 8.0], vec![0.1]);
    fixture.description = "linear elimination, joint dimension 2 (control)";
    fixture
}

/// Nonlinear Michaelis-Menten elimination, joint dimension 3 (`VMAX`, `KM`, `ETA_VMAX`). Copied
/// verbatim from `generic_ode_solver_comparison.rs`.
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
            history: Default::default(),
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

/// Linear elimination with 5 extra inert structural fixed effects widening the joint dimension to
/// 7 — the fixture #137 measured `rodas4`'s ~97x-vs-`bdf` Jacobian-cost blowup on at higher
/// order. Copied verbatim from `generic_ode_solver_comparison.rs`.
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
    };
    let mut fixture = one_subject(model, 100.0, &[0.5, 1.0, 2.0, 4.0, 8.0], vec![0.1]);
    fixture.description = "linear elimination, joint dimension 7 (5 inert extra fixed effects)";
    fixture
}

/// Issue #145 phase 2C: `wide_carrier` extended from 5 to 15 inert extra fixed effects (joint
/// dimension 17), to see whether the jet-valued win keeps widening past dimension 7 or plateaus.
/// Factored out of `wide_carrier_fixture` (kept as its own copy-adapted function per this file's
/// established convention) only because 15 extra IDs makes the literal-duplication version of
/// this function unreasonably long; the model shape is otherwise identical.
fn wide_carrier_15_fixture() -> Fixture {
    let extra_ids: Vec<String> = (1..=15).map(|i| format!("B{i}")).collect();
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
    for id in &extra_ids {
        parameters.push(PopulationParameter {
            id: SemanticId(id.clone()),
            value: 0.0,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
    }
    let mut exponent_args = vec![Expression::RandomEffect {
        id: SemanticId("ETA_CL".into()),
    }];
    for id in &extra_ids {
        exponent_args.push(Expression::Fixed {
            id: SemanticId(id.clone()),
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
        id: SemanticId("wide_carrier_15".into()),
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
    };
    let mut fixture = one_subject(model, 100.0, &[0.5, 1.0, 2.0, 4.0, 8.0], vec![0.1]);
    fixture.description = "linear elimination, joint dimension 17 (15 inert extra fixed effects)";
    fixture
}

/// Issue #145 phase 2C: `mm_stiff`'s model with 50 observation times instead of 12, to stress
/// run-batched dense-output interpolation specifically — phase 1's fixtures were all light on
/// observation density.
fn dense_observations_fixture() -> Fixture {
    let base = mm_stiff_fixture();
    let times: Vec<f64> = (1..=50).map(|i| i as f64 * 0.24).collect();
    let mut row = 0usize;
    let mut records = vec![EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time: 0.0,
        order: Some(0),
        source_row: row,
        event: EventKind::BolusDose { amount: 100.0 },
    }];
    row += 1;
    records.extend(observation_records("s1", &times, &mut row));
    let population: SegmentedPopulation =
        compile_events(&records).expect("fixture population compiles");
    let subject = population.subjects.into_iter().next().expect("one subject");
    Fixture {
        name: "dense_observations",
        description: "mm_stiff's model, 50 observation times instead of 12 (dense-output stress)",
        plan: base.plan,
        subject,
        eta: base.eta,
    }
}

/// Issue #145 phase 2C: `linear_twin`'s model, but the subject receives an infusion (`rate` over
/// `[0, duration]`) instead of a single bolus — the first fixture in this spike to exercise
/// `rodas4_jet.rs`'s `dose_index`/`infusion_rate` seam through `EventKind::InfusionStart`/
/// `InfusionStop`, not just `BolusDose`.
fn infusion_boundary_fixture() -> Fixture {
    let base = linear_twin_fixture();
    let rate = 50.0;
    let duration = 2.0;
    let mut row = 0usize;
    let mut records = vec![
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: row,
            event: EventKind::InfusionStart {
                rate,
                administration: DoseAdministration::Iv,
            },
        },
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: duration,
            order: Some(0),
            source_row: row + 1,
            event: EventKind::InfusionStop {
                rate,
                administration: DoseAdministration::Iv,
            },
        },
    ];
    row += 2;
    records.extend(observation_records(
        "s1",
        &[0.5, 1.0, 1.5, 2.5, 3.0, 4.0, 8.0],
        &mut row,
    ));
    let population: SegmentedPopulation =
        compile_events(&records).expect("fixture population compiles");
    let subject = population.subjects.into_iter().next().expect("one subject");
    Fixture {
        name: "infusion_boundary",
        description: "linear elimination, infusion boundary (not bolus) over [0, 2.0]",
        plan: base.plan,
        subject,
        eta: base.eta,
    }
}

/// Stiff two-compartment linear transfer system (`A -> B`, elimination from `B` only), rates
/// separated 100x — issue #145 phase 2C's independent-oracle fixture (validated against a
/// standalone `matrix_exponential::TransferMatrix` oracle in
/// `crates/mantra-engine/src/ode.rs`'s `generic_ode_rodas4_jet_matches_matrix_exponential_oracle_
/// on_stiff_linear_system` test, not in this wall-time benchmark) and this spike's first
/// `n_phys > 1` fixture.
fn stiff_linear_fixture() -> Fixture {
    let k_ab = 50.0;
    let k_b_elim = 0.5;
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
        id: SemanticId("stiff_linear".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("K_AB".into()),
                value: k_ab,
                unit: Unit::new("1/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("K_B_ELIM".into()),
                value: k_b_elim,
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
            effects: vec![SemanticId("ETA_K".into())],
            covariance: vec![vec![0.09]],
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
        individual_parameters: vec![
            IndividualParameter {
                id: SemanticId("K_AB_i".into()),
                unit: Unit::new("1/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        Expression::Fixed {
                            id: SemanticId("K_AB".into()),
                        },
                        Expression::Exp {
                            arg: Box::new(Expression::RandomEffect {
                                id: SemanticId("ETA_K".into()),
                            }),
                        },
                    ],
                },
            },
            IndividualParameter {
                id: SemanticId("K_B_ELIM_i".into()),
                unit: Unit::new("1/h").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("K_B_ELIM".into()),
                },
            },
        ],
        components: vec![StructuralComponent::GenericOde {
            reactions: Default::default(),
            history: Default::default(),
            state_units: Default::default(),
            initial_state: Default::default(),
            id: SemanticId("PK".into()),
            compartments: vec![SemanticId("A".into()), SemanticId("B".into())],
            derivatives: vec![
                Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Individual {
                                id: SemanticId("K_AB_i".into()),
                            },
                            Expression::State {
                                id: SemanticId("A".into()),
                            },
                        ],
                    }),
                },
                Expression::Subtract {
                    left: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Individual {
                                id: SemanticId("K_AB_i".into()),
                            },
                            Expression::State {
                                id: SemanticId("A".into()),
                            },
                        ],
                    }),
                    right: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Individual {
                                id: SemanticId("K_B_ELIM_i".into()),
                            },
                            Expression::State {
                                id: SemanticId("B".into()),
                            },
                        ],
                    }),
                },
            ],
            dosing: GenericOdeDosing::Direct {
                dose_compartment: SemanticId("A".into()),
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
                id: SemanticId("B".into()),
            },
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
            },
        }],
        interface: None,
    };
    let mut fixture = one_subject(model, 100.0, &[0.01, 0.05, 0.1, 0.5, 1.0, 2.0], vec![0.15]);
    fixture.description = "stiff 2-compartment linear transfer (rates separated 100x), n_phys = 2";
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

fn order_telemetry(recorder: &telemetry::Recorder, order_label: &str) -> telemetry::OrderTelemetry {
    let telemetry_label = match order_label {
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
        wide_carrier_15_fixture(),
        dense_observations_fixture(),
        infusion_boundary_fixture(),
        stiff_linear_fixture(),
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
                    if SKIPPED_CELLS.contains(&(fixture.name, order, method)) {
                        println!(
                            "  {order:<12} {:<10} SKIPPED (see SKIPPED_CELLS doc comment)",
                            method_label(method)
                        );
                        runs.push(RunResult {
                            fixture: fixture.name.to_string(),
                            fixture_description: fixture.description.to_string(),
                            order: order.to_string(),
                            method: method_label(method).to_string(),
                            ok: false,
                            error: Some(
                                "deliberately skipped: did not complete within 5 minutes, see \
                                 SKIPPED_CELLS doc comment"
                                    .into(),
                            ),
                            wall_time_ms_median: None,
                            telemetry: None,
                            prediction_max_abs_diff_vs_bdf: None,
                            gradient_max_abs_diff_vs_bdf: None,
                            hessian_max_abs_diff_vs_bdf: None,
                        });
                        continue;
                    }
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
                        "  {order:<12} {:<10} ok={ok:<5} time_ms={:>8} pred_diff={:>10} grad_diff={:>10} hess_diff={:>10}{}",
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

        for &order in &ORDERS {
            match order {
                "second_order" => sweep_order!(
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
                ),
                "higher_order" => sweep_order!(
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
                ),
                other => unreachable!("unknown order label {other}"),
            }
        }
    }

    let report = Report {
        schema_version: "mantra.validation.rodas4-jet-comparison/v1alpha1".into(),
        description: "Issue #145 phase 1: bdf/rodas4/rodas4_jet x second/higher order, across \
            the same linear control, nonlinear stiff, and wide-augmented-carrier generic_ode \
            fixtures issue #137 measured. Every non-bdf run is compared to bdf at the same \
            derivative order and fixture; a failed run (step budget/minimum step) is recorded, \
            not treated as a harness error."
            .into(),
        runs,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output_dir = root.join("validation/rodas4_jet_comparison/reports");
    fs::create_dir_all(&output_dir)?;
    let output_path = output_dir.join("rodas4_jet_comparison.json");
    fs::write(&output_path, serde_json::to_string_pretty(&report)?)?;
    println!("wrote {}", output_path.display());

    Ok(())
}
