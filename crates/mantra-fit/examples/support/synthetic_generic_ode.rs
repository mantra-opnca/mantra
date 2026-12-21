//! Synthetic `generic_ode` fixture family for issue #128 round 2: a linear (or Michaelis-Menten
//! terminal) compartment chain whose state count and parameter count vary independently — unlike
//! every existing `generic_ode` fixture, where the two axes are tied together by real PK
//! structure (see `validation/directional_sensitivity_spike/README.md`'s Round 2 section).
//!
//! Topology: dose enters `S_1`; each non-terminal compartment transfers onward at a single shared
//! rate `KT`; the terminal compartment `S_n` is eliminated either linearly (`KE`) or by
//! Michaelis-Menten (`VMAX`, `KM`, at `mm_stiff`'s own value ratio when `stiff` is requested, for
//! the same ~100/h local timescale separation). `n_states` therefore grows the chain without
//! touching the parameter count.
//!
//! Parameter/eta count beyond this structural floor is filled with **decoy** multiplicative fixed
//! effects/etas chained into the "carrier" individual parameter (`KT_i` when the chain has a
//! transfer step, else the terminal rate's own individual parameter) — a deliberate
//! benchmark-design choice, disclosed here rather than dressed up as realistic PK structure, so
//! every requested parameter and eta has a real, nonzero effect on the dynamics: an implementation
//! that silently dropped a decoy's derivative would show up as a zero JVP/gradient component, not
//! a passing "no panic" check.
//!
//! Shared, `#[path]`-included support module (the same pattern `support/heap.rs` already uses) —
//! each including binary only exercises a subset of these exports, so `dead_code` is disabled here
//! rather than per-binary.
#![allow(dead_code)]

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_model::{
    Endpoint, ExecutableModelPlan, Expression, GenericOdeDosing, IndividualParameter,
    ObservationLikelihood, ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
    RandomEffectBlock, ScientificModel, StructuralComponent,
};
use mantra_types::{SemanticId, SubjectId, Unit};

#[derive(Debug, Clone, Copy)]
pub struct SyntheticChainSpec {
    /// Chain length: `S_1` (dosed) -> `S_2` -> ... -> `S_n` (terminally eliminated). Must be >= 1.
    pub n_states: usize,
    /// Total fixed-effect count. Must be >= this spec's structural floor (1 or 2 terminal-rate
    /// parameters, plus 1 more `KT` when `n_states > 1`) — anything above the floor becomes decoy
    /// `SCALE_i` fixed effects.
    pub n_fixed: usize,
    /// Total eta count. Must be >= 1 (the carrier's own eta) — anything above 1 becomes decoy
    /// `ETA_i` random effects, all in one diagonal `OMEGA` block.
    pub n_eta: usize,
    /// `false`: linear terminal elimination (`KE`). `true`: Michaelis-Menten terminal elimination
    /// (`VMAX`, `KM`), at `mm_stiff`'s own values for the same local stiffness.
    pub stiff: bool,
}

impl SyntheticChainSpec {
    fn has_transfer(&self) -> bool {
        self.n_states > 1
    }

    /// Minimum `n_fixed` this spec can express: terminal-rate parameters (1 linear, 2
    /// Michaelis-Menten) plus `KT` when the chain has more than one compartment.
    pub fn floor_fixed(&self) -> usize {
        let terminal = if self.stiff { 2 } else { 1 };
        let transfer = if self.has_transfer() { 1 } else { 0 };
        terminal + transfer
    }
}

fn sid(name: impl Into<String>) -> SemanticId {
    SemanticId(name.into())
}

fn unit(symbol: &str) -> Unit {
    Unit::new(symbol).expect("valid unit symbol")
}

pub fn synthetic_chain_model(spec: SyntheticChainSpec) -> ExecutableModelPlan {
    synthetic_chain_model_with_residual(spec, SyntheticResidual::Additive)
}

/// Residual-error family for [`synthetic_chain_model_with_residual`] (issue #153's residual-count
/// axis). `synthetic_chain_model` itself always uses `Additive`.
#[derive(Debug, Clone, Copy)]
pub enum SyntheticResidual {
    /// The built-in `AdditiveNormal` likelihood with one `SIGMA_ADD` (`r = 1`).
    Additive,
    /// A typed custom normal likelihood with `r` residual scales `SIGMA_0..SIGMA_{r-1}` and
    /// variance `V = sum_i SIGMA_i^2 * f^i` (`f` the prediction): `nll = 0.5 (y - f)^2 / V +
    /// 0.5 log V`. A power-sum family chosen only because it expresses any `r` with every scale
    /// entering the likelihood distinctly — a benchmark-design choice, like the decoy fixed
    /// effects/etas, not a claim about realistic residual models.
    PowerSumVariance(usize),
}

pub fn synthetic_chain_model_with_residual(
    spec: SyntheticChainSpec,
    residual: SyntheticResidual,
) -> ExecutableModelPlan {
    assert!(
        spec.n_states >= 1,
        "synthetic chain needs at least one state"
    );
    assert!(spec.n_eta >= 1, "synthetic chain needs at least one eta");
    let floor = spec.floor_fixed();
    assert!(
        spec.n_fixed >= floor,
        "n_fixed={} below this spec's structural floor {floor} (n_states={}, stiff={})",
        spec.n_fixed,
        spec.n_states,
        spec.stiff
    );

    let has_transfer = spec.has_transfer();
    let n_decoy_fixed = spec.n_fixed - floor;
    let n_decoy_eta = spec.n_eta - 1;

    let mut parameters = Vec::new();
    if has_transfer {
        parameters.push(PopulationParameter {
            id: sid("KT"),
            value: 1.0,
            unit: unit("1/h"),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
    }
    if spec.stiff {
        parameters.push(PopulationParameter {
            id: sid("VMAX"),
            value: 50.0,
            unit: unit("ng/h"),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
        parameters.push(PopulationParameter {
            id: sid("KM"),
            value: 0.5,
            unit: unit("ng/mL"),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
    } else {
        parameters.push(PopulationParameter {
            id: sid("KE"),
            value: 1.0,
            unit: unit("1/h"),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
    }
    let residual_ids: Vec<SemanticId> = match residual {
        SyntheticResidual::Additive => vec![sid("SIGMA_ADD")],
        SyntheticResidual::PowerSumVariance(r) => {
            assert!(r >= 1, "power-sum residual family needs at least one scale");
            (0..r).map(|i| sid(format!("SIGMA_{i}"))).collect()
        }
    };
    for (i, id) in residual_ids.iter().enumerate() {
        parameters.push(PopulationParameter {
            id: id.clone(),
            value: 1.0 / (i + 1) as f64,
            unit: unit("ng/mL"),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Residual,
        });
    }

    let decoy_fixed_ids: Vec<SemanticId> = (0..n_decoy_fixed)
        .map(|i| sid(format!("SCALE_{}", i + 1)))
        .collect();
    for id in &decoy_fixed_ids {
        parameters.push(PopulationParameter {
            id: id.clone(),
            value: 1.0,
            unit: unit("1"),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
    }

    let carrier_eta_id = sid("ETA_0");
    let decoy_eta_ids: Vec<SemanticId> = (0..n_decoy_eta)
        .map(|i| sid(format!("ETA_{}", i + 1)))
        .collect();
    let eta_ids: Vec<SemanticId> = std::iter::once(carrier_eta_id.clone())
        .chain(decoy_eta_ids.iter().cloned())
        .collect();
    let q = eta_ids.len();
    let mut covariance = vec![vec![0.0; q]; q];
    for (i, row) in covariance.iter_mut().enumerate() {
        row[i] = 0.04;
    }
    let random_effects = vec![RandomEffectBlock {
        level: Default::default(),
        id: sid("OMEGA"),
        effects: eta_ids,
        covariance,
        same: Vec::new(),
        covariance_cholesky: None,
        structure: None,
    }];

    // The carrier is `KT` when the chain has a transfer step, else the terminal rate's own
    // parameter (`VMAX` when stiff, `KE` otherwise) — whichever parameter is guaranteed to exist
    // regardless of `n_fixed`/`n_eta`, so every decoy has somewhere real to attach.
    let carrier_base_id = if has_transfer {
        sid("KT")
    } else if spec.stiff {
        sid("VMAX")
    } else {
        sid("KE")
    };
    let carrier_individual_id = sid(format!("{}_i", carrier_base_id.0));
    let mut carrier_args = vec![
        Expression::Fixed {
            id: carrier_base_id,
        },
        Expression::Exp {
            arg: Box::new(Expression::RandomEffect { id: carrier_eta_id }),
        },
    ];
    for id in &decoy_fixed_ids {
        carrier_args.push(Expression::Fixed { id: id.clone() });
    }
    for id in &decoy_eta_ids {
        carrier_args.push(Expression::Exp {
            arg: Box::new(Expression::RandomEffect { id: id.clone() }),
        });
    }
    // `VMAX` is a rate of mass (ng/h); the units the model declares are checked at compilation.
    let carrier_unit = if !has_transfer && spec.stiff {
        "ng/h"
    } else {
        "1/h"
    };
    let mut individual_parameters = vec![IndividualParameter {
        id: carrier_individual_id.clone(),
        unit: unit(carrier_unit),
        expression: Expression::Multiply { args: carrier_args },
    }];

    // Terminal individual parameter(s) not already covered by the carrier.
    if has_transfer {
        if spec.stiff {
            individual_parameters.push(IndividualParameter {
                id: sid("VMAX_i"),
                unit: unit("ng/h"),
                expression: Expression::Fixed { id: sid("VMAX") },
            });
            individual_parameters.push(IndividualParameter {
                id: sid("KM_i"),
                unit: unit("ng/mL"),
                expression: Expression::Fixed { id: sid("KM") },
            });
        } else {
            individual_parameters.push(IndividualParameter {
                id: sid("KE_i"),
                unit: unit("1/h"),
                expression: Expression::Fixed { id: sid("KE") },
            });
        }
    } else if spec.stiff {
        individual_parameters.push(IndividualParameter {
            id: sid("KM_i"),
            unit: unit("ng/mL"),
            expression: Expression::Fixed { id: sid("KM") },
        });
    }
    // else (no transfer, not stiff): the carrier `KE_i` already covers the whole RHS.

    let compartment_ids: Vec<SemanticId> = (0..spec.n_states)
        .map(|i| sid(format!("S{}", i + 1)))
        .collect();
    let carrier_expr = || Expression::Individual {
        id: carrier_individual_id.clone(),
    };
    let terminal_term = |state_id: &SemanticId| -> Expression {
        if spec.stiff {
            let vmax_id = if has_transfer {
                sid("VMAX_i")
            } else {
                carrier_individual_id.clone()
            };
            Expression::Negate {
                arg: Box::new(Expression::Divide {
                    numerator: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Individual { id: vmax_id },
                            Expression::State {
                                id: state_id.clone(),
                            },
                        ],
                    }),
                    denominator: Box::new(Expression::Add {
                        args: vec![
                            Expression::Individual { id: sid("KM_i") },
                            Expression::State {
                                id: state_id.clone(),
                            },
                        ],
                    }),
                }),
            }
        } else {
            let ke_id = if has_transfer {
                sid("KE_i")
            } else {
                carrier_individual_id.clone()
            };
            Expression::Negate {
                arg: Box::new(Expression::Multiply {
                    args: vec![
                        Expression::Individual { id: ke_id },
                        Expression::State {
                            id: state_id.clone(),
                        },
                    ],
                }),
            }
        }
    };

    let mut derivatives = Vec::with_capacity(spec.n_states);
    for (idx, state_id) in compartment_ids.iter().enumerate() {
        let is_last = idx + 1 == spec.n_states;
        let own_term = if is_last {
            terminal_term(state_id)
        } else {
            Expression::Negate {
                arg: Box::new(Expression::Multiply {
                    args: vec![
                        carrier_expr(),
                        Expression::State {
                            id: state_id.clone(),
                        },
                    ],
                }),
            }
        };
        let expr = if idx == 0 {
            own_term
        } else {
            Expression::Add {
                args: vec![
                    Expression::Multiply {
                        args: vec![
                            carrier_expr(),
                            Expression::State {
                                id: compartment_ids[idx - 1].clone(),
                            },
                        ],
                    },
                    own_term,
                ],
            }
        };
        derivatives.push(expr);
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
        id: sid("synthetic_chain"),
        parameters,
        random_effects,
        individual_parameters,
        components: vec![StructuralComponent::GenericOde {
            reactions: Default::default(),
            state_units: Default::default(),
            initial_state: Default::default(),
            id: sid("PK"),
            compartments: compartment_ids.clone(),
            derivatives,
            dosing: GenericOdeDosing::Direct {
                dose_compartment: compartment_ids[0].clone(),
            },
            assignments: Vec::new(),
            history: Default::default(),
            algebraic: Vec::new(),
            process_noise: None,
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: sid("DV"),
            component: sid("PK"),
            prediction: PredictionSource::Compartment {
                id: compartment_ids
                    .last()
                    .expect("at least one compartment")
                    .clone(),
            },
            likelihood: match residual {
                SyntheticResidual::Additive => ObservationLikelihood::AdditiveNormal {
                    sigma_add: sid("SIGMA_ADD"),
                },
                SyntheticResidual::PowerSumVariance(_) => {
                    power_sum_variance_likelihood(&residual_ids)
                }
            },
        }],
        interface: None,
    };
    model.compile().expect("synthetic chain model compiles")
}

fn power_sum_variance_likelihood(residual_ids: &[SemanticId]) -> ObservationLikelihood {
    let mut terms: Vec<Expression> = residual_ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let mut factors = vec![
                Expression::Fixed { id: id.clone() },
                Expression::Fixed { id: id.clone() },
            ];
            factors.extend((0..i).map(|_| Expression::Prediction));
            Expression::Multiply { args: factors }
        })
        .collect();
    // Variadic `add` needs at least two arguments, so `r = 1` is the bare `SIGMA_0^2` term.
    let variance = if terms.len() == 1 {
        terms.remove(0)
    } else {
        Expression::Add { args: terms }
    };
    let residual = Expression::Subtract {
        left: Box::new(Expression::Observation),
        right: Box::new(Expression::Prediction),
    };
    let observed_nll = Expression::Add {
        args: vec![
            Expression::Multiply {
                args: vec![
                    Expression::Constant { value: 0.5 },
                    Expression::Divide {
                        numerator: Box::new(Expression::Multiply {
                            args: vec![residual.clone(), residual],
                        }),
                        denominator: Box::new(variance.clone()),
                    },
                ],
            },
            Expression::Multiply {
                args: vec![
                    Expression::Constant { value: 0.5 },
                    Expression::Log {
                        arg: Box::new(variance),
                    },
                ],
            },
        ],
    };
    ObservationLikelihood::Custom {
        parameters: residual_ids.to_vec(),
        observed_nll,
        censored_nll: None,
        right_censored_nll: None,
        interval_censored_nll: None,
        fisher_weight: None,
        expected_observation: None,
        support: None,
    }
}

fn observation_records(
    dose_events: Vec<EventRecord>,
    obs_events: Vec<EventRecord>,
) -> SubjectEvents {
    let mut records = dose_events;
    records.extend(obs_events);
    compile_events(&records)
        .expect("compile synthetic chain events")
        .subjects
        .remove(0)
}

/// A single bolus dose at `t=0` followed by sparse observations, the same schedule shape round 1's
/// fixtures use.
pub fn synthetic_chain_subject(dose: f64, obs_times: &[f64]) -> SubjectEvents {
    let dose_events = vec![EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time: 0.0,
        order: Some(0),
        source_row: 0,
        event: EventKind::BolusDose { amount: dose },
    }];
    let obs_events = obs_times
        .iter()
        .enumerate()
        .map(|(index, &t)| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: t,
            order: None,
            source_row: index + 1,
            event: EventKind::Observation { value: 0.0 },
        })
        .collect();
    observation_records(dose_events, obs_events)
}

/// `synthetic_chain_subject`'s sibling with a caller-controlled dose count/spacing, for issue
/// #128 round 2's event-density axis: `n_doses` boluses of `dose` spaced `interval` apart, each
/// followed by `obs_per_interval` sparse observations, parameterized instead of hardcoded (unlike
/// `validation/scripts/generate_sparse_multidose_study.py`'s fixed 24h/181-dose schedule).
pub fn synthetic_chain_multidose_subject(
    dose: f64,
    n_doses: usize,
    interval: f64,
    obs_per_interval: usize,
) -> SubjectEvents {
    let mut dose_events = Vec::with_capacity(n_doses);
    let mut obs_events = Vec::with_capacity(n_doses * obs_per_interval);
    let mut source_row = 0;
    for dose_index in 0..n_doses {
        let dose_time = dose_index as f64 * interval;
        dose_events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: dose_time,
            order: Some(0),
            source_row,
            event: EventKind::BolusDose { amount: dose },
        });
        source_row += 1;
        for obs_index in 1..=obs_per_interval {
            let t = dose_time + interval * (obs_index as f64) / (obs_per_interval as f64 + 1.0);
            obs_events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: t,
                order: None,
                source_row,
                event: EventKind::Observation { value: 0.0 },
            });
            source_row += 1;
        }
    }
    observation_records(dose_events, obs_events)
}

/// An `InfusionStart`/`InfusionStop` pair (`rate` sustained over `[0, duration]`) with sparse
/// observations both during and after the infusion, for issue #129 round 2's multi-segment adjoint
/// validation — round 1's scope covered only `synthetic_chain_subject`'s single-bolus-at-t0 shape.
pub fn synthetic_chain_infusion_subject(
    rate: f64,
    duration: f64,
    obs_times: &[f64],
) -> SubjectEvents {
    let dose_events = vec![
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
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
            source_row: 1,
            event: EventKind::InfusionStop {
                rate,
                administration: DoseAdministration::Iv,
            },
        },
    ];
    let obs_events = obs_times
        .iter()
        .enumerate()
        .map(|(index, &t)| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: t,
            order: None,
            source_row: index + 2,
            event: EventKind::Observation { value: 0.0 },
        })
        .collect();
    observation_records(dose_events, obs_events)
}
