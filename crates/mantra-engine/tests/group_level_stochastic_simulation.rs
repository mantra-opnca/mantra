//! Issue #81 axis 1, phase 4b-i: stochastic simulation with a genuine per-group draw.
//!
//! Phases 1-3 landed the grammar (`RandomEffectLevel::Group`), the compiled plan
//! (`ExecutableModelPlan::group_chain`) and cross-subject membership resolution
//! (`mantra_engine::group_membership::resolve_group_membership`), but nothing threaded a resolved
//! group value into a kernel — every execution entry point rejected a group-bearing plan outright.
//! This phase wires `simulate_population_stochastic` through to a new
//! `mantra_engine::simulate_subject_with_group`, drawing each distinct resolved group label's value
//! once per population (not once per subject) and threading it through exactly like a subject's own
//! `eta`.
//!
//! Two things below need to be demonstrated, not merely asserted to run without panicking (this
//! repo's validation philosophy: a test must fail under the plausible wrong implementation it
//! targets):
//!
//! - **Determinism.** The same seed/run_id reproduces bit-identical predictions.
//! - **Shared-draw correctness.** Two subjects resolving to the same group label get an identical
//!   group-attributable contribution to their prediction; two subjects in different groups do not.
//!   A synthetic model with *no* subject-level random effect at all (so `CL_i` is a pure function of
//!   the group draw and declared covariates) isolates this from the confound a real eta would
//!   otherwise introduce — this is what would catch a "group value silently dropped/defaulted to
//!   zero" or "group value drawn per subject instead of per group" bug, which a mere
//!   "does it panic" check would not.
//!
//! A third check reuses the real worked example (issue #81 axis 1 phase 3's
//! `biomarker_meta_analysis.trial_nested.*`, a genuine meta-analysis scenario, not a fresh toy) to
//! confirm the capability runs end to end on the motivating case, not only on a synthetic model.

use std::collections::BTreeMap;

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation,
};
use mantra_engine::{simulate_population_stochastic, SimulationConfig};
use mantra_model::{
    AdministrationRoute, Endpoint, ExecutableModelPlan, Expression, IndividualParameter,
    ObservationLikelihood, ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
    RandomEffectBlock, RandomEffectLevel, RuntimePolicy, ScientificModel, SemanticId,
    StructuralComponent, Unit,
};
use mantra_types::SubjectId;

/// A model whose only *scientific* source of individual variability is meant to be the group draw:
/// the compiler's executable subset requires exactly one subject-level random-effect block, so
/// `ETA_CL` is declared with a variance four orders of magnitude below `KAPPA_SITE`'s own (see the
/// `random_effects` field's own doc comment below for why not exactly zero). `CL_i = CL *
/// exp(ETA_CL + KAPPA_SITE)`, `V_i = V` (fixed). Every subject resolving to the same `SITE` label
/// therefore gets a *near-identical* `CL_i`/`V_i` pair and, given an identical dose/observation
/// schedule, near-identical predictions — isolating the group draw's effect from any subject-level
/// confound up to `ETA_CL`'s own negligible pull.
fn group_only_model() -> ExecutableModelPlan {
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-only-stochastic-test".into()),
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
                id: SemanticId("SIGMA".into()),
                value: 0.2,
                unit: Unit::new("mg/L").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![
            // The compiler's executable subset requires exactly one subject-level block even for
            // a model whose scientific content is meant to be dominated by the group draw. A truly
            // zero-variance ("held") block would be the cleanest isolation, but stochastic
            // simulation's `sample_eta`/`cholesky(&model.omega)` path does not support a held
            // omega (a pre-existing, group-unrelated gap — `cholesky` requires strict positive-
            // definiteness): so this uses a variance four orders of magnitude below `KAPPA_SITE`'s
            // own instead, small enough that its contribution is negligible relative to a group
            // effect but the matrix stays genuinely positive definite.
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
                covariance: vec![vec![0.09]],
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
                            arg: Box::new(Expression::Add {
                                args: vec![
                                    Expression::RandomEffect {
                                        id: SemanticId("ETA_CL".into()),
                                    },
                                    Expression::RandomEffect {
                                        id: SemanticId("KAPPA_SITE".into()),
                                    },
                                ],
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
                sigma_add: SemanticId("SIGMA".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        interface: None,
    };
    model
        .compile()
        .expect("a group-only model (no subject-level random effect at all) compiles")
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

/// Two subjects per `SITE` label (`s1`/`s2` in `A`, `s3`/`s4` in `B`), each dosed and observed on an
/// identical schedule, so any prediction difference within a label is attributable only to the
/// group draw (there is nothing else in this model that could vary it).
fn group_only_population() -> SegmentedPopulation {
    let schedule = |subject: &str, site: &str, row_offset: usize| -> Vec<EventRecord> {
        vec![
            covariate_record(subject, row_offset, site),
            dose_record(subject, 0.0, row_offset + 1),
            observation_record(subject, 1.0, row_offset + 2),
            observation_record(subject, 4.0, row_offset + 3),
        ]
    };
    let mut records = Vec::new();
    records.extend(schedule("s1", "A", 0));
    records.extend(schedule("s2", "A", 10));
    records.extend(schedule("s3", "B", 20));
    records.extend(schedule("s4", "B", 30));

    let mut subjects: BTreeMap<SubjectId, Vec<EventRecord>> = BTreeMap::new();
    for record in records {
        subjects
            .entry(record.subject.clone())
            .or_default()
            .push(record);
    }
    let subjects: Vec<_> = subjects
        .into_iter()
        .map(|(subject, events)| mantra_data::SubjectEvents { subject, events })
        .collect();
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "SITE".into(),
                value: DeclaredValueType::Categorical {
                    levels: vec!["A".into(), "B".into()],
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..EventDeclarations::default()
        },
    }
}

fn predictions_for(subject: &str, report: &mantra_engine::SimulationReport) -> Vec<f64> {
    report
        .records
        .iter()
        .filter(|record| record.subject.0 == subject)
        .map(|record| record.prediction)
        .collect()
}

#[test]
fn subjects_sharing_a_group_label_get_identical_predictions_and_different_labels_do_not() {
    let model = group_only_model();
    assert!(
        model.omega[0][0] < 1e-6,
        "ETA_CL's variance must stay negligible relative to KAPPA_SITE's for this isolation to work"
    );
    let population = group_only_population();
    let config = SimulationConfig {
        seed: 0x814b_0081,
        with_residual_noise: false,
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy::default();
    let report =
        simulate_population_stochastic(&model, &population, &config, &policy, "group-only-hash")
            .expect("a group-only plan is simulated end to end (issue #81 axis 1, phase 4b-i)");

    let s1 = predictions_for("s1", &report);
    let s2 = predictions_for("s2", &report);
    let s3 = predictions_for("s3", &report);
    let s4 = predictions_for("s4", &report);
    assert_eq!(s1.len(), 2);
    assert_eq!(s2.len(), 2);
    assert_eq!(s3.len(), 2);
    assert_eq!(s4.len(), 2);

    // Same label ("A") -> nearly-identical predictions (up to ETA_CL's own negligible variance):
    // the group draw for "A" was resolved once and shared, not drawn independently per subject. A
    // "group value silently zeroed/dropped" bug would make every subject converge to the *same*
    // eta-only prediction regardless of label, which the cross-label check below catches instead; a
    // "group drawn per subject instead of per label" bug would blow this same-label tolerance by
    // roughly `KAPPA_SITE`'s own standard deviation (0.3 on the log-CL scale), far past it.
    let max_rel_diff = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1e-12))
            .fold(0.0, f64::max)
    };
    let same_label_tolerance = 1e-3; // orders of magnitude above ETA_CL's own ~1e-4 relative pull
    assert!(
        max_rel_diff(&s1, &s2) < same_label_tolerance,
        "s1 and s2 both resolve SITE=A and must share (near enough) the identical drawn \
KAPPA_SITE: {s1:?} vs {s2:?}"
    );
    assert!(
        max_rel_diff(&s3, &s4) < same_label_tolerance,
        "s3 and s4 both resolve SITE=B and must share (near enough) the identical drawn \
KAPPA_SITE: {s3:?} vs {s4:?}"
    );
    // Different label ("A" vs "B") -> substantially different predictions, well past the
    // same-label tolerance above (this would only coincidentally fail if two independent 0.3-SD
    // draws happened to land within 0.1% of each other).
    assert!(
        max_rel_diff(&s1, &s3) > same_label_tolerance,
        "SITE=A and SITE=B must draw substantially different KAPPA_SITE values: {s1:?} vs {s3:?}"
    );
}

#[test]
fn same_seed_and_run_id_reproduce_bit_identical_group_draws() {
    let model = group_only_model();
    let population = group_only_population();
    let config = SimulationConfig {
        seed: 0x814b_0002,
        run_id: Some("determinism-check".into()),
        with_residual_noise: false,
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy::default();
    let first = simulate_population_stochastic(&model, &population, &config, &policy, "h").unwrap();
    let second =
        simulate_population_stochastic(&model, &population, &config, &policy, "h").unwrap();
    let predictions = |report: &mantra_engine::SimulationReport| -> Vec<f64> {
        report
            .records
            .iter()
            .map(|record| record.prediction)
            .collect()
    };
    assert_eq!(
        predictions(&first),
        predictions(&second),
        "the same seed/run_id must draw the identical group value(s) and reproduce bit-identical \
predictions"
    );
}

/// Issue #81 axis 1 phase 3's real worked example (`biomarker_meta_analysis.trial_nested.*`, 20
/// arms nested under 4 trials via a declared `TRIAL` categorical covariate) now simulates end to
/// end, not merely compiles and resolves membership. Predictions are confounded by each arm's own
/// subject-level `ETA_R0`, so this does not isolate the group draw the way the synthetic model
/// above does; it demonstrates the capability on the motivating real scenario and pins down
/// determinism there too.
#[test]
fn the_real_mbma_trial_nested_worked_example_simulates_deterministically() {
    let directory =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/mbma/fixtures");
    let plan = mantra_model::load_model_package(
        std::fs::read(directory.join("biomarker_meta_analysis.trial_nested.model.json"))
            .unwrap()
            .as_slice(),
    )
    .unwrap()
    .package
    .compile()
    .expect("the trial-nested worked example compiles");
    assert_eq!(plan.group_chain.len(), 1);

    let document = mantra_data::load_event_document(
        std::fs::read(directory.join("biomarker_meta_analysis.trial_nested.events.json"))
            .unwrap()
            .as_slice(),
    )
    .unwrap()
    .document;
    let population = mantra_data::compile_event_document(&document).unwrap();

    let config = SimulationConfig {
        seed: 20260901,
        run_id: Some("mbma-trial-nested-smoke".into()),
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy::default();
    let first = simulate_population_stochastic(&plan, &population, &config, &policy, "h")
        .expect("the real MBMA trial-nested worked example simulates end to end");
    let second = simulate_population_stochastic(&plan, &population, &config, &policy, "h")
        .expect("second run");
    assert_eq!(first.records.len(), second.records.len());
    for (a, b) in first.records.iter().zip(second.records.iter()) {
        assert_eq!(
            a.prediction, b.prediction,
            "predictions must be deterministic"
        );
    }
    assert!(
        first
            .records
            .iter()
            .any(|r| r.prediction.is_finite() && r.prediction != 0.0),
        "sanity: the biomarker prediction is not trivially all-zero"
    );
}

/// A plan declaring both a group-level tier and an occasion-level block is an explicit, named
/// rejection (issue #81 axis 1) — not a silent drop of one or the other.
#[test]
fn a_group_chain_combined_with_an_occasion_block_is_rejected_by_name() {
    use mantra_model::{OccasionRule, OccasionSharing, OccasionTrigger, PreBoundaryPolicy};

    let model = group_only_model();
    // Graft on an occasion block directly onto the already-compiled plan's source model, then
    // recompile, mirroring how other occasion/period combined-block tests in this workspace build
    // their fixtures.
    let mut source = model.model.clone();
    source.random_effects.push(RandomEffectBlock {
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
    // `group_only_model()` already declares the mandatory subject-level block (`IIV_CL`/`ETA_CL`,
    // held at zero variance); only the individual parameter expression needs widening to reference
    // the new occasion-level `KAPPA_CL` alongside it.
    source.individual_parameters[0].expression = Expression::Multiply {
        args: vec![
            Expression::Fixed {
                id: SemanticId("CL".into()),
            },
            Expression::Exp {
                arg: Box::new(Expression::Add {
                    args: vec![
                        Expression::RandomEffect {
                            id: SemanticId("KAPPA_SITE".into()),
                        },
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
    let model = source
        .compile()
        .expect("group+occasion combination compiles");
    assert!(!model.group_chain.is_empty());
    assert!(model.occasion_block.is_some());

    let population = group_only_population();
    let config = SimulationConfig::default();
    let policy = RuntimePolicy::default();
    let error = simulate_population_stochastic(&model, &population, &config, &policy, "h")
        .expect_err("group + occasion combined must be rejected, not silently resolved");
    // `simulate_population_stochastic` rejects *any* occasion-bearing plan outright, regardless of
    // whether it also carries a group tier (issue #52's own pre-existing guard, run before this
    // phase's per-model group_chain check ever gets a chance to look at it) — so the combination is
    // caught here, just not by a group-specific message. `simulate_subject_with_group`'s own
    // "together with an occasion- or period-level random-effect block" rejection (see the model
    // module doc) would be the one to fire for an entry point that supported occasion-only plans
    // but not this combination; no such entry point exists yet.
    let message = error.to_string();
    assert!(
        message.contains("occasion"),
        "rejection message should name the unsupported combination: {message}"
    );
}
