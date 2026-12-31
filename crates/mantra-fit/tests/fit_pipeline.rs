//! Issue #305 (#180's first chain): `FirstOrderGaussianContinuous / full-fisher-rao-trust-region
//! -> LaplaceContinuous / rtr` as one pipeline, and its hand-over.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::occasion_fit::OccasionInnerTreatment;
use mantra_fit::pipeline::handover_package;
use mantra_fit::pipeline::{
    run_pipeline, ContinuationPolicy, PipelineRequest, StageFailurePolicy, StageOutcome,
    StageRequest, DISCARDED_AT_HANDOVER, FIT_PIPELINE_REQUEST_SCHEMA,
};
use mantra_fit::{
    fit_any, fit_with_optimizer, FitConfig, LatentStructure, LatentStructureSettings,
    OptimizerKind, PopulationObjective,
};
use mantra_information::FirstOrderInformationVariant;
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const FIX: &str = "validation/first_order_gaussian/fixtures";

/// The oral combined-error model with CL started half again too high and V a fifth too low.
fn far_start() -> ModelPackage {
    let mut value: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join(format!("{FIX}/oral_combined.model.json"))).unwrap(),
    )
    .unwrap();
    for parameter in value["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        let scale = match parameter["id"].as_str().unwrap() {
            "CL" => 1.5,
            "V" => 0.8,
            _ => 1.0,
        };
        parameter["value"] = (parameter["value"].as_f64().unwrap() * scale).into();
    }
    load_model_package(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .package
}

fn population(path: &str) -> SegmentedPopulation {
    let events = load_event_document(&std::fs::read(root().join(path)).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn oral_population() -> SegmentedPopulation {
    population(&format!("{FIX}/oral.events.json"))
}

fn compile(package: &ModelPackage) -> mantra_types::Result<ExecutableModelPlan> {
    package.compile()
}

fn first_order_stage(max_iterations: usize) -> StageRequest {
    StageRequest {
        id: "fo".into(),
        optimizer: OptimizerKind::FullFisherRaoTrustRegion,
        config: FitConfig {
            max_iterations,
            population_objective: PopulationObjective::FirstOrderGaussianContinuous {
                information: FirstOrderInformationVariant::Full,
            },
            ..FitConfig::default()
        },
        from: None,
        on_failure: StageFailurePolicy::Stop,
        continuation: ContinuationPolicy::RequireConverged,
        transfer: Default::default(),
        latent_seed: Default::default(),
        latent_structure: Default::default(),
    }
}

fn laplace_stage(id: &str, from: Option<&str>) -> StageRequest {
    StageRequest {
        id: id.into(),
        optimizer: OptimizerKind::Rtr,
        config: FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        },
        from: from.map(String::from),
        on_failure: StageFailurePolicy::Stop,
        continuation: ContinuationPolicy::RequireConverged,
        transfer: Default::default(),
        latent_seed: Default::default(),
        latent_structure: Default::default(),
    }
}

fn request(stages: Vec<StageRequest>) -> PipelineRequest {
    PipelineRequest {
        schema_version: FIT_PIPELINE_REQUEST_SCHEMA.into(),
        stages,
    }
}

/// The Laplace stage after the first-order one is exactly an ordinary Rtr fit from the
/// transferred package: nothing of the first-order stage reaches it but the transferred values.
#[test]
fn the_laplace_stage_is_an_ordinary_fit_from_the_transferred_package() {
    let package = far_start();
    let population = oral_population();
    let policy = RuntimePolicy::default();
    let result = run_pipeline(
        &package,
        &population,
        &policy,
        &request(vec![
            first_order_stage(200),
            laplace_stage("laplace", Some("fo")),
        ]),
        &compile,
    )
    .unwrap();
    assert_eq!(
        (result.planned, result.ran, result.failed, result.not_run),
        (2, 2, 0, 0)
    );
    let fo = result.stage("fo").unwrap();
    assert!(fo.first_order().is_some() && fo.header.converged);
    assert_eq!(fo.header.objective_name, "FirstOrderGaussianContinuous");
    let laplace = result.stage("laplace").unwrap();
    let fit = laplace.marginal_fit().unwrap();
    assert_eq!(laplace.header.objective_name, "LaplaceContinuous");
    let record = result.stages[1].transfer_in.as_ref().unwrap();
    assert_eq!(record.source_stage, "fo");
    assert_eq!(record.destination_chart, "declared");
    assert_eq!(record.latent_seed, "none");
    assert!(!record.continued_from_unconverged);
    assert_eq!(record.discarded.len(), DISCARDED_AT_HANDOVER.len());
    // Every population parameter and every covariance cell was taken, by name.
    assert!(record.transfer.parameters.contains_key("CL"));
    assert!(record
        .transfer
        .parameters
        .contains_key("omega(ETA_CL,ETA_V)"));
    assert!(record.transfer.kept_declared.is_empty());

    // The same fit, run directly from the transferred values.
    let mut value = serde_json::to_value(&package).unwrap();
    for parameter in value["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        let id = parameter["id"].as_str().unwrap().to_string();
        parameter["value"] = record.transfer.parameters[&id].into();
    }
    let effects: Vec<String> = value["scientific_model"]["random_effects"][0]["effects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e.as_str().unwrap().to_string())
        .collect();
    for (i, a) in effects.iter().enumerate() {
        for (j, b) in effects.iter().enumerate() {
            let name = if i <= j {
                format!("omega({a},{b})")
            } else {
                format!("omega({b},{a})")
            };
            value["scientific_model"]["random_effects"][0]["covariance"][i][j] =
                record.transfer.parameters[&name].into();
        }
    }
    let direct_start = load_model_package(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let direct = fit_with_optimizer(
        OptimizerKind::Rtr,
        &direct_start,
        &population,
        &policy,
        &laplace_stage("x", None).config,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(fit).unwrap(),
        serde_json::to_value(&direct).unwrap()
    );
    // Two traces, each under its own objective.
    assert!(!fo.first_order().unwrap().iterations.is_empty());
    assert!(!fit.iterations.is_empty());
    if laplace.header.converged {
        assert_eq!(result.authoritative_stage.as_deref(), Some("laplace"));
    }
}

#[test]
fn an_unconverged_initializer_is_a_start_only_when_the_request_says_so() {
    let package = far_start();
    let population = oral_population();
    let policy = RuntimePolicy::default();
    let refused = run_pipeline(
        &package,
        &population,
        &policy,
        &request(vec![
            first_order_stage(2),
            laplace_stage("laplace", Some("fo")),
        ]),
        &compile,
    )
    .unwrap();
    assert!(!refused.stage("fo").unwrap().header.converged);
    assert!(matches!(
        refused.stages[1].outcome,
        StageOutcome::NotRun { .. }
    ));
    assert_eq!(refused.not_run, 1);
    assert_eq!(refused.authoritative_stage, None);

    let mut fo = first_order_stage(2);
    fo.continuation = ContinuationPolicy::AllowFiniteSeed;
    let allowed = run_pipeline(
        &package,
        &population,
        &policy,
        &request(vec![fo, laplace_stage("laplace", Some("fo"))]),
        &compile,
    )
    .unwrap();
    assert_eq!(allowed.ran, 2);
    let record = allowed.stages[1].transfer_in.as_ref().unwrap();
    assert!(record.continued_from_unconverged);
    let status = record.transfer.source_status.as_ref().unwrap();
    assert!(!status.converged && status.accepted_unconverged);
    assert_eq!(
        status.terminal_reason.as_deref(),
        Some("iteration_budget_exhausted")
    );
}

/// A first-order stage that cannot be evaluated (a censored record) has no seed; its declared
/// fallback, a Laplace fit from the package, runs instead, and the stage it would have seeded
/// is not run. Every stage stays in the result.
#[test]
fn a_failed_initializer_falls_back_as_declared_and_stays_in_the_result() {
    // The oral data with one observation censored: the first-order law has no term for it.
    let mut events: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join(format!("{FIX}/oral.events.json"))).unwrap(),
    )
    .unwrap();
    let records = events["records"].as_array_mut().unwrap();
    let row = records
        .iter()
        .position(|r| r["kind"] == "observation")
        .unwrap();
    records[row]["kind"] = "censored_observation".into();
    records[row]["lloq"] = 0.5.into();
    records[row].as_object_mut().unwrap().remove("value");
    let loaded = load_event_document(&serde_json::to_vec(&events).unwrap()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let package = far_start();
    let mut fo = first_order_stage(50);
    fo.on_failure = StageFailurePolicy::Fallback {
        stage: "laplace-from-package".into(),
    };
    let result = run_pipeline(
        &package,
        &population,
        &RuntimePolicy::default(),
        &request(vec![
            fo,
            laplace_stage("laplace", Some("fo")),
            laplace_stage("laplace-from-package", None),
        ]),
        &compile,
    )
    .unwrap();
    assert_eq!(result.planned, 3);
    let fo = result.stage("fo").unwrap();
    assert_eq!(fo.header.terminal_reason, "evaluation_failure");
    assert!(!result.stages[0].seed_available);
    assert!(matches!(
        result.stages[1].outcome,
        StageOutcome::NotRun { .. }
    ));
    assert!(result.stage("laplace-from-package").is_some());
    assert!(result.stages[2].transfer_in.is_none());
}

/// A Laplace stage that fails before it has a result (here its adaptive grid is over the
/// runtime policy's guard) is a failed stage of the pipeline, not a silent drop, and no stage is
/// authoritative.
#[test]
fn a_failed_laplace_stage_stays_in_the_denominator() {
    let mut laplace = laplace_stage("laplace", Some("fo"));
    laplace.config.marginal_approximation =
        mantra_model::MarginalApproximation::from_nodes(5).unwrap();
    let result = run_pipeline(
        &far_start(),
        &oral_population(),
        &RuntimePolicy {
            max_quadrature_points_per_subject: 10,
            ..RuntimePolicy::default()
        },
        &request(vec![first_order_stage(200), laplace]),
        &compile,
    )
    .unwrap();
    assert_eq!((result.ran, result.failed), (1, 1));
    assert!(matches!(
        result.stages[1].outcome,
        StageOutcome::Failed { .. }
    ));
    assert_eq!(result.authoritative_stage, None);
}

#[test]
fn an_ill_declared_request_is_refused_before_any_stage_runs() {
    let package = far_start();
    let population = oral_population();
    let policy = RuntimePolicy::default();
    let refuse = |stages, needle: &str| {
        let error = run_pipeline(&package, &population, &policy, &request(stages), &compile)
            .unwrap_err()
            .to_string();
        assert!(error.contains(needle), "{error}");
    };
    refuse(
        vec![laplace_stage("a", Some("b")), laplace_stage("b", None)],
        "not an earlier stage",
    );
    refuse(
        vec![laplace_stage("a", None), laplace_stage("a", None)],
        "unique",
    );
    let mut wrong = laplace_stage("a", None);
    wrong.optimizer = OptimizerKind::FullFisherRaoTrustRegion;
    refuse(vec![wrong], "declare one");
    let mut back = laplace_stage("a", None);
    back.on_failure = StageFailurePolicy::Fallback { stage: "a".into() };
    refuse(vec![back], "not a later stage");
}

fn package_at(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .package
}

/// A short structured stage that a later one may start from unconverged.
fn structured_stage(
    id: &str,
    from: Option<&str>,
    settings: LatentStructureSettings,
) -> StageRequest {
    StageRequest {
        id: id.into(),
        optimizer: OptimizerKind::Rtr,
        config: FitConfig {
            max_iterations: 2,
            ..FitConfig::default()
        },
        from: from.map(String::from),
        on_failure: StageFailurePolicy::Stop,
        continuation: ContinuationPolicy::AllowFiniteSeed,
        transfer: Default::default(),
        latent_seed: Default::default(),
        latent_structure: settings,
    }
}

/// Issue #315: a marginal stage on an occasion- or group-level plan is its structure's
/// trust-region fitter, and the stage after it is exactly `fit_any` from the transferred package:
/// nothing of the source stage reaches it but the transferred values.
#[test]
fn a_structured_stage_is_an_ordinary_structured_fit_from_the_transferred_package() {
    for (model, events, structure, settings) in [
        (
            "fixtures/one_compartment_oral_iov_formulation.model.json",
            "fixtures/one_compartment_oral_iov.events.json",
            LatentStructure::Occasion,
            LatentStructureSettings {
                occasion_inner: Some(OccasionInnerTreatment::WarmStart),
                ..Default::default()
            },
        ),
        (
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json",
            LatentStructure::Group,
            LatentStructureSettings::default(),
        ),
    ] {
        let package = package_at(model);
        let population = population(events);
        let policy = RuntimePolicy::default();
        let result = run_pipeline(
            &package,
            &population,
            &policy,
            &request(vec![
                structured_stage("first", None, settings),
                structured_stage("second", Some("first"), LatentStructureSettings::default()),
            ]),
            &compile,
        )
        .unwrap();
        assert_eq!((result.ran, result.failed, result.not_run), (2, 0, 0));
        let first = result.stage("first").unwrap();
        let second = result.stage("second").unwrap();
        for stage in [first, second] {
            let fit = stage.structured_fit().expect("a structured stage");
            assert_eq!(fit.latent_structure(), structure);
            assert!(stage.is_marginal_integral() && stage.marginal_fit().is_none());
            assert_eq!(stage.header.objective_name, "LaplaceContinuous");
            assert!(stage.header.cost.objective_evaluations > 0);
            // A header read back is the one its payload derives.
            let written = serde_json::to_vec(stage).unwrap();
            serde_json::from_slice::<mantra_fit::stage::StageResult>(&written)
                .unwrap()
                .verified()
                .unwrap();
        }
        assert_eq!(
            first.header.standing.groups.is_some(),
            structure == LatentStructure::Group
        );
        let record = result.stages[1].transfer_in.as_ref().unwrap();
        assert_eq!(record.latent_seed, "none");
        // The direct fit from the package the hand-over wrote.
        let (transferred, _) = handover_package(first, &package, &Default::default()).unwrap();
        let direct = fit_any(
            OptimizerKind::Rtr,
            &compile(&transferred).unwrap(),
            &population,
            &policy,
            &FitConfig {
                max_iterations: 2,
                ..FitConfig::default()
            },
            &LatentStructureSettings::default(),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(second.structured_fit().unwrap()).unwrap(),
            serde_json::to_value(&direct).unwrap(),
            "{structure:?}"
        );
        // The first stage read its settings: the occasion fitter names its inner treatment.
        if structure == LatentStructure::Occasion {
            assert!(
                first.header.optimizer.contains("warm_start"),
                "{}",
                first.header.optimizer
            );
            assert!(second
                .header
                .optimizer
                .contains("warm_start_with_predictor"));
        }
    }
}

/// A recovery stage on a group-level plan hands its estimates to the structure's own fitter
/// (issue #494): each stage ran on the groups as units, under the package's own parameters.
#[test]
fn recovery_stages_run_before_the_marginal_stage_of_a_group_level_plan() {
    let group = package_at("fixtures/one_compartment_iv_bolus_group_only.model.json");
    let population = population("fixtures/one_compartment_iv_bolus_group_iov.events.json");
    for stage in [first_order_stage(3), iterative_two_stage_stage(2)] {
        let mut stage = stage;
        stage.continuation = ContinuationPolicy::AllowFiniteSeed;
        stage.config.allow_fewer_subjects_than_omega_coordinates = true;
        let id = stage.id.clone();
        let mut laplace = laplace_stage("laplace", Some(&id));
        laplace.config.max_iterations = 1;
        laplace.config.allow_fewer_subjects_than_omega_coordinates = true;
        let result = run_pipeline(
            &group,
            &population,
            &RuntimePolicy::default(),
            &request(vec![stage, laplace]),
            &compile,
        )
        .unwrap_or_else(|error| panic!("{id}: {error}"));
        assert_eq!((result.ran, result.failed), (2, 0), "{id}");
        let ids = |stage: &str| -> Vec<_> {
            let model = &result.stage(stage).unwrap().header.model;
            model.random_effects.iter().map(|b| b.id.clone()).collect()
        };
        assert_eq!(ids(&id), ids("laplace"), "{id}");
    }
}

/// A stage not defined for the plan's structure is refused by name before any stage runs
/// (issue #315): the conditional and prior-moment laws are single-level, NPAG has no meaning over
/// groups, and the structured settings are refused where nothing reads them.
#[test]
fn a_stage_not_defined_for_the_structure_is_refused_before_any_stage_runs() {
    let occasion = package_at("fixtures/one_compartment_oral_iov_formulation.model.json");
    let occasion_population = population("fixtures/one_compartment_oral_iov.events.json");
    let group = package_at("fixtures/one_compartment_iv_bolus_group_only.model.json");
    let group_population = population("fixtures/one_compartment_iv_bolus_group_iov.events.json");
    let refuse =
        |package: &ModelPackage, population: &SegmentedPopulation, stages, needle: &str| {
            let error = run_pipeline(
                package,
                population,
                &RuntimePolicy::default(),
                &request(stages),
                &compile,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(needle), "{needle}: {error}");
        };
    let mut npag = first_order_stage(5);
    npag.id = "npag".into();
    npag.optimizer = OptimizerKind::Npag;
    npag.config.population_objective = PopulationObjective::DiscreteMixingContinuous;
    refuse(
        &group,
        &group_population,
        vec![npag, laplace_stage("laplace", Some("npag"))],
        "npag is not defined for group-level plans",
    );
    let mut conditional = first_order_stage(5);
    conditional.config.population_objective =
        PopulationObjective::FirstOrderConditionalGaussianContinuous {
            information: FirstOrderInformationVariant::Full,
        };
    refuse(
        &occasion,
        &occasion_population,
        vec![conditional],
        "is defined for single-level plans; this plan is occasion-level",
    );
    let settings = LatentStructureSettings {
        logdet_step: Some(1e-3),
        ..Default::default()
    };
    refuse(
        &far_start(),
        &oral_population(),
        vec![structured_stage("laplace", None, settings)],
        "latent_structure settings are read only by a marginal stage",
    );
    let mut fo = first_order_stage(5);
    fo.latent_structure = settings;
    refuse(
        &occasion,
        &occasion_population,
        vec![fo],
        "latent_structure settings are read only by a marginal stage",
    );
}

/// A stage request is read from a document that states only what it changes.
#[test]
fn a_stage_request_states_only_what_it_changes() {
    let request: PipelineRequest = serde_json::from_value(serde_json::json!({
        "schema_version": FIT_PIPELINE_REQUEST_SCHEMA,
        "stages": [
            {"id": "fo", "optimizer": "full-fisher-rao-trust-region",
             "config": {"population_objective": {"kind": "first_order_gaussian_continuous"}},
             "continuation": "allow_finite_seed"},
            {"id": "laplace", "optimizer": "rtr", "from": "fo", "config": {"max_iterations": 60}}
        ]
    }))
    .unwrap();
    request.validate().unwrap();
    assert_eq!(request.stages[1].config.max_iterations, 60);
    assert_eq!(
        request.stages[1].config.gradient_tolerance,
        FitConfig::default().gradient_tolerance
    );
}

// ---------------------------------------------------------------------------------------------
// Issue #307: the iterative two-stage stage hands its modes to the Laplace stage.

fn iterative_two_stage_stage(max_iterations: usize) -> StageRequest {
    StageRequest {
        id: "its".into(),
        optimizer: OptimizerKind::IterativeTwoStage,
        config: FitConfig {
            max_iterations,
            population_objective: PopulationObjective::IterativeTwoStageGaussian,
            ..FitConfig::default()
        },
        from: None,
        on_failure: StageFailurePolicy::Stop,
        continuation: ContinuationPolicy::AllowFiniteSeed,
        transfer: Default::default(),
        latent_seed: Default::default(),
        latent_structure: Default::default(),
    }
}

/// The Laplace stage after an iterative two-stage one is exactly an ordinary Rtr fit from the
/// transferred package started from the stage's modes: the values and the modes are all that
/// cross, and every search still runs.
#[test]
fn the_laplace_stage_after_iterative_two_stage_is_an_ordinary_fit_from_its_modes() {
    let package = far_start();
    let population = oral_population();
    let policy = RuntimePolicy::default();
    let result = run_pipeline(
        &package,
        &population,
        &policy,
        &request(vec![
            iterative_two_stage_stage(40),
            laplace_stage("laplace", Some("its")),
        ]),
        &compile,
    )
    .unwrap();
    assert_eq!((result.ran, result.failed), (2, 0), "{result:#?}");
    let its = result.stage("its").unwrap();
    assert!(its.iterative_two_stage().is_some());
    assert_eq!(its.header.objective_name, "IterativeTwoStageGaussian");
    let seed = its
        .header
        .latent_seed
        .as_ref()
        .expect("a finite stage carries its modes");
    assert_eq!(seed.coordinates, "prior_whitened");
    assert_eq!(seed.subjects.len(), population.subjects.len());
    let record = result.stages[1].transfer_in.as_ref().unwrap();
    assert_eq!(
        record.latent_seed, "seeded",
        "{:?}",
        record.latent_seed_note
    );
    assert_eq!(result.authoritative_stage.as_deref(), Some("laplace"));
    // Verified by reading it back: the stage result round-trips and its header is its payload's.
    let text = serde_json::to_string(its).unwrap();
    let back: mantra_fit::stage::StageResult = serde_json::from_str(&text).unwrap();
    back.verified().unwrap();

    // The same fit, run directly from the transferred package with the same modes.
    let (transferred, _) =
        mantra_fit::pipeline::handover_package(its, &package, &Default::default()).unwrap();
    let plan = transferred.compile().unwrap();
    let start = mantra_fit::pipeline::latent_start_of(seed, &plan, &Default::default()).unwrap();
    let config = FitConfig {
        max_iterations: 60,
        latent_start: Some(std::sync::Arc::new(start)),
        ..FitConfig::default()
    };
    let direct =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config).unwrap();
    let laplace = result.stage("laplace").unwrap().marginal_fit().unwrap();
    let strip = |fit: &mantra_fit::FitResult| {
        let mut fit = fit.clone();
        for iteration in &mut fit.iterations {
            iteration.evaluations = Default::default();
        }
        serde_json::to_string(&fit).unwrap()
    };
    assert_eq!(strip(laplace), strip(&direct));

    // Discarded by declaration, the Laplace stage is the unseeded fit, and says so.
    let mut discard = laplace_stage("laplace", Some("its"));
    discard.latent_seed = mantra_fit::pipeline::LatentSeedPolicy::Discard;
    let unseeded = run_pipeline(
        &package,
        &population,
        &policy,
        &request(vec![iterative_two_stage_stage(40), discard]),
        &compile,
    )
    .unwrap();
    let record = unseeded.stages[1].transfer_in.as_ref().unwrap();
    assert_eq!(record.latent_seed, "discarded");
    let cold = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert_eq!(
        strip(unseeded.stage("laplace").unwrap().marginal_fit().unwrap()),
        strip(&cold)
    );
}
