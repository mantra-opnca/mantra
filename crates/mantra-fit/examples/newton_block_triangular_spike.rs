//! Issue #130 decision-gate spike: does exploiting the augmented Newton Jacobian's true
//! block-lower-triangular structure (vs. today's block-diagonal-approximate preconditioner) pay
//! off for `generic_ode`'s `bdf`/`esdirk34` second-order and higher-order solves?
//!
//! Reuses `generic_ode_solver_comparison.rs`'s (issue #137) `linear_twin`/`mm_stiff`/
//! `wide_carrier` fixtures verbatim — they already isolate "nothing stiff/wide" (control),
//! "genuinely nonlinear," and "wide joint dimension" — and adds `mammillary_carrier`: a
//! three-compartment mammillary system (Central + 2 peripherals) with nonlinear
//! Michaelis-Menten elimination from Central. That fourth fixture exists because all three
//! original fixtures use exactly **one** compartment, at which Phase 1's premise (reusing one
//! shared `n x n` block's factorization across every sensitivity slot) degenerates to a 1x1
//! block — trivial to factor either way, so it cannot demonstrate a factorization-cost win at
//! all. `mammillary_carrier`'s nonlinearity is also required to demonstrate Phase 2's coupling
//! terms doing anything: for a *linear* ODE, `f_yy` is identically zero, so the true
//! block-lower-triangular coupling this issue targets is exactly zero too — confirmed directly
//! in this session before adding the nonlinear elimination term.
//!
//! Only `{bdf, esdirk34}` x `{second_order, higher_order}` are swept (not `tsit45`/`rodas4`,
//! and not `value_only`/`first_order`): `SharedBlockLU` (Phase 1) and its forward-substitution
//! coupling extension (Phase 2) only ever plug into `bdf`/`esdirk34`'s Newton corrector, and
//! only ever change second-order/higher-order behavior (`solve_ode_segment_directional`/
//! `_run_directional` get Phase 1 only — see the README's Scope limits).
//!
//! No new independent oracle is built for any fixture (matching `generic_ode_solver_comparison`'s
//! own phase-1 scoping decision for this exact fixture family): `bdf` is this repository's
//! existing validated default, and every other method/order pair is compared to `bdf`'s own
//! second-order prediction at the same fixture.
//!
//! Generates `validation/newton_block_triangular_spike/reports/newton_block_triangular_spike.json`.
//! On-demand only (`just newton-block-triangular-spike`) — deliberately not part of
//! `just validation`, matching `validation/generic_ode_solver_comparison`'s own precedent.

use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation};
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

const METHODS: [GenericOdeSolverMethod; 2] = [
    GenericOdeSolverMethod::Bdf,
    GenericOdeSolverMethod::Esdirk34,
];
const ORDERS: [&str; 2] = ["second_order", "higher_order"];

/// Repeats per (fixture, order, method) for the wall-time estimate — median of a small number of
/// repeats, matching `generic_ode_solver_comparison.rs`'s own convention.
const TIMING_REPEATS: usize = 5;

fn method_label(method: GenericOdeSolverMethod) -> &'static str {
    match method {
        GenericOdeSolverMethod::Bdf => "bdf",
        GenericOdeSolverMethod::Esdirk34 => "esdirk34",
        GenericOdeSolverMethod::Auto
        | GenericOdeSolverMethod::Tsit45
        | GenericOdeSolverMethod::Rodas4
        | GenericOdeSolverMethod::Rodas4Jet
        | GenericOdeSolverMethod::Tsit45Jet
        | GenericOdeSolverMethod::Vern7Jet
        | GenericOdeSolverMethod::Rodas4StaticBdf => {
            unreachable!("not swept by this spike")
        }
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

/// Verbatim from `generic_ode_solver_comparison.rs`: linear one-compartment elimination, joint
/// dimension 2 — "nothing is stiff, nothing is wide" control.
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
    fixture.description = "n=1, linear elimination, joint dimension 2 (control)";
    fixture
}

/// Verbatim from `generic_ode_solver_comparison.rs`: nonlinear Michaelis-Menten elimination,
/// `VMAX/KM = 100`, joint dimension 3.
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
    fixture.description = "n=1, nonlinear Michaelis-Menten elimination, joint dimension 3";
    fixture
}

/// Verbatim from `generic_ode_solver_comparison.rs`: linear elimination again, joint dimension 7
/// (5 inert extra fixed effects).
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
    fixture.description =
        "n=1, linear elimination, joint dimension 7 (5 inert extra fixed effects)";
    fixture
}

/// New for this spike: three compartments (Central + 2 peripherals), nonlinear
/// Michaelis-Menten elimination from Central (the only source of `f_yy != 0` in this fixture —
/// distribution to/from the peripherals is linear), joint dimension 11 (`CL0`'s eta + 5 inert
/// extra fixed effects on its exponent + 4 untransformed rate constants `K12/K21/K13/K31` +
/// `KM`, all structural). Exists because `linear_twin`/`mm_stiff`/`wide_carrier` all use exactly
/// one compartment, at which Phase 1's shared-block premise degenerates to a 1x1 block.
fn mammillary_carrier_fixture() -> Fixture {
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
            id: SemanticId("K12".into()),
            value: 0.5,
            unit: Unit::new("1/h").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
        PopulationParameter {
            id: SemanticId("K21".into()),
            value: 0.2,
            unit: Unit::new("1/h").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
        PopulationParameter {
            id: SemanticId("K13".into()),
            value: 0.3,
            unit: Unit::new("1/h").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
        PopulationParameter {
            id: SemanticId("K31".into()),
            value: 0.1,
            unit: Unit::new("1/h").unwrap(),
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

    let state = |id: &str| Expression::State {
        id: SemanticId(id.into()),
    };
    let individual = |id: &str| Expression::Individual {
        id: SemanticId(id.into()),
    };
    let mul = |args: Vec<Expression>| Expression::Multiply { args };
    let add = |args: Vec<Expression>| Expression::Add { args };
    let neg = |arg: Expression| Expression::Negate { arg: Box::new(arg) };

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
        id: SemanticId("mammillary_carrier".into()),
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
        individual_parameters: vec![
            IndividualParameter {
                id: SemanticId("CL_i".into()),
                unit: Unit::new("1/h").unwrap(),
                expression: mul(vec![
                    Expression::Fixed {
                        id: SemanticId("CL0".into()),
                    },
                    Expression::Exp {
                        arg: Box::new(add(exponent_args)),
                    },
                ]),
            },
            IndividualParameter {
                id: SemanticId("K12_i".into()),
                unit: Unit::new("1/h").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("K12".into()),
                },
            },
            IndividualParameter {
                id: SemanticId("K21_i".into()),
                unit: Unit::new("1/h").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("K21".into()),
                },
            },
            IndividualParameter {
                id: SemanticId("K13_i".into()),
                unit: Unit::new("1/h").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("K13".into()),
                },
            },
            IndividualParameter {
                id: SemanticId("K31_i".into()),
                unit: Unit::new("1/h").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("K31".into()),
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
            compartments: vec![
                SemanticId("Central".into()),
                SemanticId("P1".into()),
                SemanticId("P2".into()),
            ],
            derivatives: vec![
                // dCentral/dt = -CL_i*Central/(KM_i+Central) [nonlinear MM elimination]
                //             - (K12_i+K13_i)*Central [linear distribution]
                //             + K21_i*P1 + K31_i*P2
                add(vec![
                    neg(Expression::Divide {
                        numerator: Box::new(mul(vec![individual("CL_i"), state("Central")])),
                        denominator: Box::new(add(vec![individual("KM_i"), state("Central")])),
                    }),
                    neg(mul(vec![
                        add(vec![individual("K12_i"), individual("K13_i")]),
                        state("Central"),
                    ])),
                    mul(vec![individual("K21_i"), state("P1")]),
                    mul(vec![individual("K31_i"), state("P2")]),
                ]),
                // dP1/dt = K12_i*Central - K21_i*P1
                add(vec![
                    mul(vec![individual("K12_i"), state("Central")]),
                    neg(mul(vec![individual("K21_i"), state("P1")])),
                ]),
                // dP2/dt = K13_i*Central - K31_i*P2
                add(vec![
                    mul(vec![individual("K13_i"), state("Central")]),
                    neg(mul(vec![individual("K31_i"), state("P2")])),
                ]),
            ],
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
    fixture.description =
        "n=3 (mammillary), nonlinear MM elimination from Central, joint dimension 11";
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
    prediction_max_abs_diff_vs_bdf_second_order: Option<f64>,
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
        mammillary_carrier_fixture(),
    ];

    let mut runs = Vec::new();

    for fixture in &fixtures {
        println!(
            "=== fixture: {} ({}) ===",
            fixture.name, fixture.description
        );

        let mut baseline_pred: Option<Vec<f64>> = None;

        for &order in &ORDERS {
            for &method in &METHODS {
                let policy = policy_for(order, method);
                let recorder = telemetry::Recorder::new();

                let pred: Option<Vec<f64>> = recorder.run(|| {
                    if order == "second_order" {
                        simulate_subject_with_joint_second_order_sensitivities(
                            &fixture.plan,
                            &fixture.subject,
                            &fixture.eta,
                            policy,
                        )
                        .ok()
                        .map(|v| v.iter().map(|p| p.prediction.prediction).collect())
                    } else {
                        simulate_subject_with_joint_higher_order_sensitivities(
                            &fixture.plan,
                            &fixture.subject,
                            &fixture.eta,
                            GradingPolicy::Dense,
                            policy,
                        )
                        .ok()
                        .map(|v| v.iter().map(|p| p.prediction.prediction).collect())
                    }
                });

                let ok = pred.is_some();
                let telem = if ok {
                    Some(order_telemetry(&recorder, order))
                } else {
                    None
                };

                let mut wall_time_ms_median = None;
                if ok {
                    let mut times = Vec::with_capacity(TIMING_REPEATS);
                    for _ in 0..TIMING_REPEATS {
                        let started = Instant::now();
                        let policy = policy_for(order, method);
                        let _ = if order == "second_order" {
                            simulate_subject_with_joint_second_order_sensitivities(
                                &fixture.plan,
                                &fixture.subject,
                                &fixture.eta,
                                policy,
                            )
                            .map(|_| ())
                        } else {
                            simulate_subject_with_joint_higher_order_sensitivities(
                                &fixture.plan,
                                &fixture.subject,
                                &fixture.eta,
                                GradingPolicy::Dense,
                                policy,
                            )
                            .map(|_| ())
                        };
                        times.push(started.elapsed().as_secs_f64() * 1000.0);
                    }
                    wall_time_ms_median = Some(median(times));
                }

                let pred_diff = if order == "second_order" && method == GenericOdeSolverMethod::Bdf
                {
                    baseline_pred = pred.clone();
                    None
                } else {
                    match (&pred, &baseline_pred) {
                        (Some(a), Some(b)) => max_diff(a, b),
                        _ => None,
                    }
                };

                println!(
                    "  {order:<13} {:<9} ok={ok:<5} time_ms={:>10} steps={:>6} newton_iter={:>7} pred_diff_vs_bdf_second={:>10}",
                    method_label(method),
                    wall_time_ms_median
                        .map(|t| format!("{t:.4}"))
                        .unwrap_or_else(|| "-".into()),
                    telem.as_ref().map(|t| t.steps.to_string()).unwrap_or_else(|| "-".into()),
                    telem
                        .as_ref()
                        .map(|t| t.newton_iterations.to_string())
                        .unwrap_or_else(|| "-".into()),
                    pred_diff.map(|d| format!("{d:.3e}")).unwrap_or_else(|| "-".into()),
                );

                runs.push(RunResult {
                    fixture: fixture.name.to_string(),
                    fixture_description: fixture.description.to_string(),
                    order: order.to_string(),
                    method: method_label(method).to_string(),
                    ok,
                    error: if ok {
                        None
                    } else {
                        Some("solve failed".into())
                    },
                    wall_time_ms_median,
                    telemetry: telem,
                    prediction_max_abs_diff_vs_bdf_second_order: pred_diff,
                });
            }
        }
    }

    let report = Report {
        schema_version: "mantra.validation.newton-block-triangular-spike/v1alpha1".into(),
        description: "Issue #130 decision-gate spike: bdf/esdirk34 x second/higher order, across \
            the three issue #137 fixtures (linear_twin/mm_stiff/wide_carrier, all n=1) plus a new \
            n=3 nonlinear mammillary_carrier fixture, comparing SharedBlockLU's Phase 1 \
            (shared-factorization) and Phase 2 (block-lower-triangular coupling, second-order \
            only) behavior against bdf's own second-order prediction at each fixture."
            .into(),
        runs,
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output_dir = root.join("validation/newton_block_triangular_spike/reports");
    fs::create_dir_all(&output_dir)?;
    let output_path = output_dir.join("newton_block_triangular_spike.json");
    fs::write(&output_path, serde_json::to_string_pretty(&report)?)?;
    println!("wrote {}", output_path.display());

    Ok(())
}
