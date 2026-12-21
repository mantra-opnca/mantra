//! Issue #81 axis 1 item C, phase C-xiv: stochastic simulation of the group + occasion/period
//! combination.
//!
//! Deterministic execution of this combination has been production capability since phase C-vii
//! (`occasion_execution::simulate_subject_occasion_aware_with_period_and_group`, wired into
//! `mantra simulate`); `mantra simulate --with-variability`'s occasion-aware stochastic population
//! loop rejected any group-bearing replicate model outright (phase C-xiii's own named guard). This
//! phase wires a new `mantra_engine::simulate_subject_occasion_aware_stochastic_with_group` through
//! the population loop, mirroring `simulate_subject_stochastic_with_group`'s own contract: a
//! subject's group value is resolved and drawn once per population (per distinct label), not per
//! subject, then threaded through exactly like eta/kappa_occasion.
//!
//! Two things below need to be demonstrated, not merely asserted to run without panicking (this
//! repo's validation philosophy: a test must fail under the plausible wrong implementation it
//! targets):
//!
//! - **Shared-draw correctness.** Two subjects on an identical occasion/dosing schedule who resolve
//!   to the same group label get near-identical predictions; two subjects with different labels do
//!   not. A synthetic model with negligible subject- and occasion-level variance (mirroring
//!   `group_level_stochastic_simulation.rs`'s own isolation trick) isolates this from any eta/kappa
//!   confound — this is what would catch a "group value silently dropped/defaulted to zero" or
//!   "group value drawn per subject instead of per group" bug.
//! - **Determinism.** The same seed/run_id reproduces bit-identical predictions.
//!
//! A third check reuses the real fixture already checked into the repo for this exact combination
//! (`fixtures/one_compartment_iv_bolus_group_iov.*`, also used by the CLI's `fit` on a group- and occasion-level plan
//! tests) to confirm the capability runs end to end on a genuine, non-synthetic model.

use std::collections::BTreeMap;

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation,
};
use mantra_engine::{simulate_population_occasion_aware_stochastic, SimulationConfig};
use mantra_model::{
    AdministrationRoute, Endpoint, ExecutableModelPlan, Expression, IndividualParameter,
    ObservationLikelihood, OccasionRule, OccasionSharing, OccasionTrigger, ParameterDomain,
    ParameterRole, PopulationParameter, PreBoundaryPolicy, PredictionSource, RandomEffectBlock,
    RandomEffectLevel, RuntimePolicy, ScientificModel, SemanticId, StructuralComponent, Unit,
};
use mantra_types::SubjectId;

/// A model whose only *scientific* source of variability is meant to be the group draw:
/// `ETA_CL` and `KAPPA_CL` (occasion) are both declared with variance four orders of magnitude
/// below `KAPPA_SITE`'s own, for the same reason `group_level_stochastic_simulation.rs`'s
/// `group_only_model()` can't hold either at exactly zero (stochastic simulation's
/// `sample_eta`/`cholesky` path needs strict positive-definiteness). `CL_i = CL * exp(ETA_CL +
/// KAPPA_CL + KAPPA_SITE)`, `V_i = V` (fixed). Every subject resolving to the same `SITE` label
/// on an identical dose/observation schedule therefore gets near-identical predictions, isolating
/// the group draw's effect from any subject-/occasion-level confound.
fn group_occasion_isolated_model() -> ExecutableModelPlan {
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-occasion-stochastic-test".into()),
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
                id: SemanticId("IOV_CL".into()),
                effects: vec![SemanticId("KAPPA_CL".into())],
                covariance: vec![vec![1e-8]],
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
                                        id: SemanticId("KAPPA_CL".into()),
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
        .expect("a group+occasion model with negligible eta/kappa_occasion variance compiles")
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

/// Two subjects per `SITE` label (`s1`/`s2` in `A`, `s3`/`s4` in `B`), each on two doses (two
/// occasion boundaries) and an identical observation schedule, so any prediction difference within
/// a label is attributable only to the group draw.
fn group_occasion_population() -> SegmentedPopulation {
    let schedule = |subject: &str, site: &str, row_offset: usize| -> Vec<EventRecord> {
        vec![
            covariate_record(subject, row_offset, site),
            dose_record(subject, 0.0, row_offset + 1),
            observation_record(subject, 1.0, row_offset + 2),
            observation_record(subject, 4.0, row_offset + 3),
            dose_record(subject, 12.0, row_offset + 4),
            observation_record(subject, 13.0, row_offset + 5),
            observation_record(subject, 16.0, row_offset + 6),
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
    let model = group_occasion_isolated_model();
    assert!(
        model.omega[0][0] < 1e-6,
        "ETA_CL's variance must stay negligible relative to KAPPA_SITE's for this isolation to work"
    );
    let population = group_occasion_population();
    let config = SimulationConfig {
        seed: 0x0c0c_0081,
        with_residual_noise: false,
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy::default();
    let report = simulate_population_occasion_aware_stochastic(
        &model,
        &population,
        &config,
        &policy,
        "group-occasion-hash",
    )
    .expect(
        "a group tier combined with an occasion block is simulated end to end \
         (issue #81 axis 1 item C, phase C-xiv)",
    );

    let s1 = predictions_for("s1", &report);
    let s2 = predictions_for("s2", &report);
    let s3 = predictions_for("s3", &report);
    let s4 = predictions_for("s4", &report);
    assert_eq!(s1.len(), 4);
    assert_eq!(s2.len(), 4);
    assert_eq!(s3.len(), 4);
    assert_eq!(s4.len(), 4);

    let max_rel_diff = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1e-12))
            .fold(0.0, f64::max)
    };
    // Same label ("A") -> nearly-identical predictions (up to ETA_CL's/KAPPA_CL's own negligible
    // variance): the group draw for "A" was resolved once and shared, not drawn independently per
    // subject. A "group value silently zeroed/dropped" bug would make every subject converge to
    // the same eta/kappa-only prediction regardless of label, which the cross-label check below
    // catches instead; a "group drawn per subject instead of per label" bug would blow this
    // same-label tolerance by roughly `KAPPA_SITE`'s own standard deviation (0.3 on the log-CL
    // scale), far past it.
    let same_label_tolerance = 1e-3;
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
    assert!(
        max_rel_diff(&s1, &s3) > same_label_tolerance,
        "SITE=A and SITE=B must draw substantially different KAPPA_SITE values: {s1:?} vs {s3:?}"
    );
}

#[test]
fn same_seed_and_run_id_reproduce_bit_identical_group_draws() {
    let model = group_occasion_isolated_model();
    let population = group_occasion_population();
    let config = SimulationConfig {
        seed: 0x0c0c_0002,
        run_id: Some("determinism-check".into()),
        with_residual_noise: false,
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy::default();
    let first =
        simulate_population_occasion_aware_stochastic(&model, &population, &config, &policy, "h")
            .unwrap();
    let second =
        simulate_population_occasion_aware_stochastic(&model, &population, &config, &policy, "h")
            .unwrap();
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

/// The real fixture already checked into the repo for this exact combination
/// (`fixtures/one_compartment_iv_bolus_group_iov.*`, also exercised by
/// `crates/mantra-cli/tests/fit_group_occasion_cli.rs`) now simulates stochastically end to end,
/// not only deterministically.
#[test]
fn the_real_group_occasion_fixture_simulates_stochastically_and_deterministically() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let plan = mantra_model::load_model_package(
        std::fs::read(root.join("fixtures/one_compartment_iv_bolus_group_iov.model.json"))
            .unwrap()
            .as_slice(),
    )
    .unwrap()
    .package
    .compile()
    .expect("the real group+occasion fixture compiles");
    assert!(plan.occasion_block.is_some());
    assert_eq!(plan.group_chain.len(), 1);

    let document = mantra_data::load_event_document(
        std::fs::read(root.join("fixtures/one_compartment_iv_bolus_group_iov.events.json"))
            .unwrap()
            .as_slice(),
    )
    .unwrap()
    .document;
    let population = mantra_data::compile_event_document(&document).unwrap();

    let config = SimulationConfig {
        seed: 20260927,
        run_id: Some("group-occasion-fixture-smoke".into()),
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy::default();
    let first =
        simulate_population_occasion_aware_stochastic(&plan, &population, &config, &policy, "h")
            .expect("the real group+occasion fixture simulates stochastically end to end");
    let second =
        simulate_population_occasion_aware_stochastic(&plan, &population, &config, &policy, "h")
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
        "sanity: the prediction is not trivially all-zero"
    );
}
