//! Issue #81 axis 3, phase 3: stochastic-simulation support for residual-effect bindings.
//!
//! Phases 1-2 landed the grammar (`ScientificModel.residual_effects`) and compiled-plan structure
//! (`ExecutableModelPlan::residual_effect_bindings`/`CompiledResidualEffectBinding`), but nothing
//! read it — every execution entry point rejected a binding-bearing plan outright. This phase
//! wires `simulate_population_stochastic`/`simulate_subject_stochastic`(`_with_group`) through
//! `ExecutableModelPlan::resolved_endpoint_residual` (mantra-model's own unit tests cover that
//! function's exact arithmetic; this file covers the *wiring* — does the real stochastic
//! simulation pipeline actually call it and use the result).
//!
//! Two things below need to be demonstrated, not merely asserted to run without panicking (this
//! repo's validation philosophy: a test must fail under the plausible wrong implementation it
//! targets — here, "the binding is silently ignored and noise is drawn from the unbound scale"):
//!
//! - **Subject-level binding.** Standardizing each simulated record's own noise by the resolved
//!   scale computed from *that record's own reported `eta`* should give an empirical variance of
//!   1 (a real z-score recovery check); standardizing by the *unbound* scale instead (what the
//!   pre-phase-3 code effectively did) would give a variance systematically above 1.
//! - **Group-level binding, as a regression test for a real pre-existing gap found while scoping
//!   this phase.** `simulate_population_stochastic`'s guard loop only ever called
//!   `reject_residual_effect_bindings` when `group_chain` was empty; for a group-bearing model it
//!   was never called at all, and the private group-aware stochastic path did not thread its
//!   already-resolved `group` vector into residual-noise sampling either. A group-bound scale
//!   binding on such a model was therefore silently dropped before this phase. This test compiles
//!   the *same* model at two very different `sigma_group` values and confirms the population's
//!   pooled empirical residual variance responds — which it would not under the old silent-drop
//!   behavior.
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation,
};
use mantra_engine::{
    simulate_population_occasion_aware_stochastic, simulate_population_stochastic, SimulationConfig,
};
use mantra_model::{
    AdministrationRoute, Endpoint, ExecutableModelPlan, Expression, IndividualParameter,
    ObservationLikelihood, ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
    RandomEffectBlock, RandomEffectLevel, ResidualEffectBinding, RuntimePolicy, ScientificModel,
    SemanticId, StructuralComponent, Unit,
};
use mantra_types::SubjectId;

fn dose_record(subject: &str, time: f64, source_row: usize) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row,
        event: EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    }
}

fn observation_record(subject: &str, time: f64, source_row: usize) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row,
        event: EventKind::Observation { value: 0.0 },
    }
}

fn subjects_from(records: Vec<EventRecord>) -> Vec<mantra_data::SubjectEvents> {
    let mut subjects: BTreeMap<SubjectId, Vec<EventRecord>> = BTreeMap::new();
    for record in records {
        subjects
            .entry(record.subject.clone())
            .or_default()
            .push(record);
    }
    subjects
        .into_iter()
        .map(|(subject, events)| mantra_data::SubjectEvents { subject, events })
        .collect()
}

/// `CL_i = CL * exp(ETA_CL)`, `V_i = V` (fixed), a `proportional_normal` endpoint with `SIGMA_PROP`
/// bound to the subject-level `ETA_CL` (issue #81 axis 3, the motivating grammar example's
/// subject-level sibling): `sigma_prop_i = SIGMA_PROP * exp(ETA_CL)`.
fn subject_level_model() -> ExecutableModelPlan {
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("residual-subject-binding-test".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: 4.0,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("V".into()),
                value: 20.0,
                unit: Unit::new("L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_PROP".into()),
                value: 0.15,
                unit: Unit::new("1").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            id: SemanticId("IIV_CL".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            // A larger-than-typical IIV variance so exp(eta)'s spread gives this test real
            // discriminating power between "binding applied" and "binding silently ignored".
            covariance: vec![vec![0.25]],
            level: RandomEffectLevel::Subject,
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
        individual_parameters: vec![
            IndividualParameter {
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
            },
            IndividualParameter {
                id: SemanticId("V_i".into()),
                unit: Unit::new("L").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("V".into()),
                },
            },
        ],
        components: vec![StructuralComponent::OneCompartmentLinear {
            id: SemanticId("PK".into()),
            administration: Some(AdministrationRoute::IvBolus),
            routes: None,
            clearance: SemanticId("CL_i".into()),
            volume: SemanticId("V_i".into()),
            absorption_rate: None,
            initial_state: BTreeMap::new(),
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::CentralConcentration,
            likelihood: ObservationLikelihood::ProportionalNormal {
                sigma_prop: SemanticId("SIGMA_PROP".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        residual_effects: vec![ResidualEffectBinding {
            id: SemanticId("ROG_SIGMA_PROP".into()),
            scale: SemanticId("SIGMA_PROP".into()),
            effect: SemanticId("ETA_CL".into()),
        }],
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        interface: None,
    };
    model
        .compile()
        .expect("a subject-level residual-effect binding compiles (issue #81 axis 3 phase 2)")
}

fn subject_level_population(replicates_as_records: usize) -> SegmentedPopulation {
    // One subject, several dosed-and-observed cycles, run across many replicates by the caller —
    // each replicate draws its own eta on the `(seed, run_id, replicate, subject_id,
    // "random_effects")` stream, giving many independent (eta, noise) pairs to standardize.
    let mut records = Vec::new();
    let mut row = 0usize;
    for cycle in 0..replicates_as_records {
        let base = cycle as f64 * 24.0;
        records.push(dose_record("s1", base, row));
        row += 1;
        records.push(observation_record("s1", base + 1.0, row));
        row += 1;
        records.push(observation_record("s1", base + 4.0, row));
        row += 1;
    }
    let subjects = subjects_from(records);
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: EventDeclarations::default(),
    }
}

#[test]
fn subject_level_residual_effect_binding_scales_noise_with_the_resolved_eta() {
    let model = subject_level_model();
    // A single subject with many dose/observation cycles is not what drives the replicate count
    // here — replicates are what give each cycle's *own* independently-drawn eta, so build a
    // modest number of within-subject cycles and lean on replicates for statistical power.
    let population = subject_level_population(2);
    let config = SimulationConfig {
        seed: 0x5e51_1da1,
        replicates: 4000,
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy::default();
    let report = simulate_population_stochastic(&model, &population, &config, &policy, "h")
        .expect("a subject-level residual-effect binding is simulated end to end");

    let sigma_prop_base = 0.15;
    let mut standardized = Vec::new();
    for record in &report.records {
        if record.record_state != mantra_engine::PredictionRecordState::Observed {
            continue;
        }
        let Some(observed) = record.simulated_observation else {
            continue;
        };
        let resolved_sigma_prop = sigma_prop_base * math::exp(record.eta[0]);
        let expected_sd = (resolved_sigma_prop * record.prediction).abs();
        assert!(
            expected_sd > 0.0,
            "prediction must be nonzero for this to standardize"
        );
        standardized.push((observed - record.prediction) / expected_sd);
    }
    assert!(
        standardized.len() > 1000,
        "expected many standardized residuals across 4000 replicates, got {}",
        standardized.len()
    );

    let mean: f64 = standardized.iter().sum::<f64>() / standardized.len() as f64;
    let variance: f64 = standardized.iter().map(|z| (z - mean).powi(2)).sum::<f64>()
        / (standardized.len() as f64 - 1.0);
    // Standardizing by the *correctly resolved* per-record scale must give unit variance (a
    // Monte Carlo estimate with thousands of draws, so a generous but still discriminating
    // tolerance). Standardizing by the *unbound* base scale instead (the pre-phase-3 behavior)
    // would give E[exp(-2*ETA_CL)] = exp(2*Var(ETA_CL)) = exp(0.5) ≈ 1.65 here — well outside this
    // band, so this test fails under the "binding silently ignored" implementation it targets.
    assert!(
        (0.85..=1.15).contains(&variance),
        "standardized residual variance should be ~1.0 if the resolved eta-scaled sigma_prop is \
applied correctly, got {variance} (mean {mean})"
    );
}

/// Builds a group-level residual-effect binding model at a given `sigma_group` variance:
/// `sigma_add_i = SIGMA_ADD * exp(KAPPA_SITE)`, where `KAPPA_SITE` is declared purely for this
/// binding — never referenced by any individual parameter — so the mean prediction is completely
/// unaffected by group membership and only the residual noise scale varies by it (issue #81 axis
/// 3's own motivating `sigma_prop_i = sigma_prop * exp(kappa_study)` example, the group-level
/// sibling of `subject_level_model` above). `ETA_CL`'s own variance is held negligible (mirroring
/// `group_level_stochastic_simulation.rs`'s own isolation trick), not zero, since stochastic
/// simulation's eta sampler needs a strictly positive-definite Omega.
fn group_level_model(sigma_group_variance: f64) -> ExecutableModelPlan {
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("residual-group-binding-test".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: 4.0,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("V".into()),
                value: 20.0,
                unit: Unit::new("L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_ADD".into()),
                value: 0.5,
                unit: Unit::new("mg/L").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![
            RandomEffectBlock {
                id: SemanticId("IIV_CL".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![1e-8]],
                level: RandomEffectLevel::Subject,
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
            RandomEffectBlock {
                id: SemanticId("IOG_SITE".into()),
                effects: vec![SemanticId("KAPPA_SITE".into())],
                covariance: vec![vec![sigma_group_variance]],
                level: RandomEffectLevel::Group {
                    covariate: SemanticId("SITE".into()),
                    parent: None,
                },
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
        ],
        individual_parameters: vec![
            IndividualParameter {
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
            },
            IndividualParameter {
                id: SemanticId("V_i".into()),
                unit: Unit::new("L").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("V".into()),
                },
            },
        ],
        components: vec![StructuralComponent::OneCompartmentLinear {
            id: SemanticId("PK".into()),
            administration: Some(AdministrationRoute::IvBolus),
            routes: None,
            clearance: SemanticId("CL_i".into()),
            volume: SemanticId("V_i".into()),
            absorption_rate: None,
            initial_state: BTreeMap::new(),
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::CentralConcentration,
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        residual_effects: vec![ResidualEffectBinding {
            id: SemanticId("ROG_SIGMA_ADD".into()),
            scale: SemanticId("SIGMA_ADD".into()),
            effect: SemanticId("KAPPA_SITE".into()),
        }],
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        interface: None,
    };
    model
        .compile()
        .expect("a group-level residual-effect binding compiles (issue #81 axis 3 phase 2)")
}

fn covariate_record(subject: &str, source_row: usize, level: &str) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.into()),
        time: 0.0,
        order: Some(-1),
        source_row,
        event: EventKind::CovariateValue {
            covariate: "SITE".into(),
            value: Some(mantra_data::SeriesValue::Level(level.into())),
            missing: None,
        },
    }
}

/// 20 distinct `SITE` labels, 3 subjects each (60 subjects total), one dose/observation cycle
/// apiece — many independent group draws so a pooled empirical variance estimate is not dominated
/// by the luck of just one or two labels' draws.
fn group_level_population() -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0usize;
    for label_index in 0..20 {
        let label = format!("G{label_index}");
        for member in 0..3 {
            let subject = format!("s{label_index}_{member}");
            records.push(covariate_record(&subject, row, &label));
            row += 1;
            records.push(dose_record(&subject, 0.0, row));
            row += 1;
            records.push(observation_record(&subject, 1.0, row));
            row += 1;
            records.push(observation_record(&subject, 4.0, row));
            row += 1;
        }
    }
    let levels = (0..20).map(|i| format!("G{i}")).collect();
    let subjects = subjects_from(records);
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "SITE".into(),
                value: DeclaredValueType::Categorical { levels },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..EventDeclarations::default()
        },
    }
}

fn pooled_residual_variance(report: &mantra_engine::SimulationReport) -> f64 {
    let residuals: Vec<f64> = report
        .records
        .iter()
        .filter(|record| record.record_state == mantra_engine::PredictionRecordState::Observed)
        .filter_map(|record| {
            record
                .simulated_observation
                .map(|obs| obs - record.prediction)
        })
        .collect();
    let mean: f64 = residuals.iter().sum::<f64>() / residuals.len() as f64;
    residuals.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (residuals.len() as f64 - 1.0)
}

/// Regression test for the real pre-existing gap found while scoping this phase (see this file's
/// own module doc): before this session, a group-bearing model's residual-effect binding was
/// silently dropped by `simulate_population_stochastic` — both a tiny and a large `sigma_group`
/// would have produced statistically indistinguishable pooled residual variance, since the bound
/// scale never actually varied. With the binding genuinely applied, a much larger `sigma_group`
/// must inflate the pooled empirical residual variance well past the base `SIGMA_ADD^2`.
#[test]
fn group_level_residual_effect_binding_inflates_pooled_residual_variance_with_sigma_group() {
    let population = group_level_population();
    let config = SimulationConfig {
        seed: 0x0061_0ba1,
        run_id: Some("residual-group-binding".into()),
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy::default();

    let tiny = group_level_model(1e-6);
    let tiny_report = simulate_population_stochastic(&tiny, &population, &config, &policy, "h")
        .expect("a group-level residual-effect binding is simulated end to end");
    let tiny_variance = pooled_residual_variance(&tiny_report);

    let large = group_level_model(4.0);
    let large_report = simulate_population_stochastic(&large, &population, &config, &policy, "h")
        .expect("a group-level residual-effect binding is simulated end to end");
    let large_variance = pooled_residual_variance(&large_report);

    let base_sigma_add_squared = 0.5f64.powi(2);
    assert!(
        (tiny_variance - base_sigma_add_squared).abs() / base_sigma_add_squared < 0.3,
        "at a near-zero sigma_group, pooled variance should sit close to the base SIGMA_ADD^2 \
({base_sigma_add_squared}), got {tiny_variance}"
    );
    assert!(
        large_variance > 2.0 * tiny_variance,
        "a much larger sigma_group must measurably inflate pooled residual variance if the \
binding is genuinely applied (old silent-drop behavior would leave tiny_variance == \
large_variance): tiny={tiny_variance}, large={large_variance}"
    );
}

/// An occasion-level residual-effect binding still rejects stochastic simulation explicitly by
/// name (issue #81 axis 3 phase 3 covers `Subject`/`Group` only) — not a silent drop of the
/// binding the way the group-level gap above was before this phase.
#[test]
fn an_occasion_level_residual_effect_binding_is_still_rejected_by_name() {
    use mantra_model::{OccasionRule, OccasionSharing, OccasionTrigger, PreBoundaryPolicy};

    let mut model = subject_level_model().model.clone();
    model.random_effects.push(RandomEffectBlock {
        id: SemanticId("IOV_CL".into()),
        effects: vec![SemanticId("KAPPA_CL".into())],
        covariance: vec![vec![0.04]],
        level: RandomEffectLevel::Occasion(OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: None,
            },
            sharing: OccasionSharing::Independent,
            before_first_boundary: PreBoundaryPolicy::OwnOccasion,
            missing_value: None,
        }),
        same: Vec::new(),
        covariance_cholesky: None,
        structure: None,
    });
    model.individual_parameters[0].expression = Expression::Multiply {
        args: vec![
            Expression::Fixed {
                id: SemanticId("CL".into()),
            },
            Expression::Exp {
                arg: Box::new(Expression::Add {
                    args: vec![
                        Expression::RandomEffect {
                            id: SemanticId("ETA_CL".into()),
                        },
                        Expression::RandomEffect {
                            id: SemanticId("KAPPA_CL".into()),
                        },
                    ],
                }),
            },
        ],
    };
    model.residual_effects = vec![ResidualEffectBinding {
        id: SemanticId("ROG_SIGMA_PROP".into()),
        scale: SemanticId("SIGMA_PROP".into()),
        effect: SemanticId("KAPPA_CL".into()),
    }];
    let plan = model
        .compile()
        .expect("an occasion-level residual-effect binding compiles (issue #81 axis 3 phase 2)");
    assert!(plan.occasion_block.is_some());

    let population = subject_level_population(1);
    let config = SimulationConfig::default();
    let policy = RuntimePolicy::default();
    let error =
        simulate_population_occasion_aware_stochastic(&plan, &population, &config, &policy, "h")
            .expect_err(
                "an occasion-level residual-effect binding must reject stochastic simulation",
            );
    let message = error.to_string();
    assert!(
        message.contains("Occasion") && message.contains("phase 3"),
        "rejection message should name the still-unsupported level: {message}"
    );
}
