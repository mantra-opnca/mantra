//! Issue #476: a `generic_ode` fit whose ODE solver is left to it (`OdeSolverChoice::PerFit`)
//! chooses one solver before its first evaluation, by step counts and named failures alone, and
//! runs on it throughout, or starts again from its start on the declared one. The record says
//! which, why and what was thrown away; a declared or named solver is always kept.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::ode_solver::{with_the_fits_solver, OdeSolverReason, OdeSolverRecord};
use mantra_fit::pipeline::{
    run_pipeline, ContinuationPolicy, PipelineRequest, StageFailurePolicy, StageRequest,
    FIT_PIPELINE_REQUEST_SCHEMA,
};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind, PopulationObjective};
use mantra_information::FirstOrderInformationVariant;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    ModelPackage, RuntimePolicy,
};
use mantra_types::{
    ExecutionPolicy, JointPassRealization, OdeGradientRealization, OdeSolverChoice,
};
use serde_json::Value;

const MM_ORAL: [&str; 2] = [
    "validation/ferx/cases/mm_oral_ode/mantra/model.template.json",
    "validation/ferx/cases/mm_oral_ode/mantra/events.json",
];
const STIFF: [&str; 2] = [
    "validation/execution/fixtures/stiff_binding_64x.model.json",
    "validation/execution/fixtures/stiff_binding_64x.events.json",
];

struct Case {
    package: ModelPackage,
    plan: ExecutableModelPlan,
    population: SegmentedPopulation,
}

/// A committed case with its first `subjects` subjects and the named parameters multiplied.
fn case([model, events]: [&str; 2], subjects: usize, factors: &[(&str, f64)]) -> Case {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let read = |path: &str| std::fs::read(format!("{root}{path}")).unwrap();
    let mut package = load_model_package(&read(model)).unwrap().package;
    for (name, factor) in factors {
        package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == *name)
            .unwrap()
            .value *= factor;
    }
    let mut population =
        compile_event_document(&load_event_document(&read(events)).unwrap().document).unwrap();
    population.subjects.truncate(subjects);
    Case {
        plan: package.compile().unwrap(),
        package,
        population,
    }
}

fn policy(ode_solver: OdeSolverChoice, threads: usize, lanes: Option<usize>) -> RuntimePolicy {
    RuntimePolicy {
        execution: ExecutionPolicy {
            joint_pass: JointPassRealization::Auto,
            ode_solver,
            ..ExecutionPolicy::default()
        },
        num_threads: Some(threads),
        lanes,
        ..RuntimePolicy::default()
    }
}

/// Every derivative order on `method`.
fn named(method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        ..GenericOdeSolverPolicy::default()
    }
}

/// The cases keep two subjects or so, because it is the solver that is tested and not an estimate.
fn config(max_iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations,
        allow_fewer_subjects_than_omega_coordinates: true,
        ..FitConfig::default()
    }
}

fn fit(case: &Case, policy: &RuntimePolicy, max_iterations: usize) -> FitResult {
    fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &case.plan,
        &case.population,
        policy,
        &config(max_iterations),
    )
    .unwrap()
}

/// A result without its lane counts, and without how its solver was chosen.
fn numbers(fit: &FitResult) -> Value {
    let mut value = serde_json::to_value(fit).unwrap();
    let object = value.as_object_mut().unwrap();
    object.remove("lanes");
    object.remove("ode_solver");
    if let Some(execution) = object.get_mut("execution").and_then(Value::as_object_mut) {
        execution.remove("ode_solver");
    }
    for iteration in object["iterations"].as_array_mut().unwrap() {
        if let Some(evaluations) = iteration
            .get_mut("evaluations")
            .and_then(Value::as_object_mut)
        {
            evaluations.remove("passes_offered_to_lanes");
        }
    }
    value
}

fn record(fit: &FitResult) -> &OdeSolverRecord {
    fit.ode_solver.as_deref().expect("the choice is recorded")
}

/// An ordinary model takes the explicit pair, the choice and every number the same at each thread
/// and lane count, and the numbers those of a fit that names the pair: one solver throughout.
#[test]
fn an_ordinary_fit_takes_one_explicit_pair_at_every_thread_and_lane_count() {
    let case = case(MM_ORAL, 3, &[]);
    let first = fit(&case, &policy(OdeSolverChoice::PerFit, 1, None), 2);
    let chosen = record(&first);
    assert_eq!(chosen.solver, OdeSolverChoice::Vern7Jet);
    assert_eq!(chosen.reason, OdeSolverReason::ExplicitTakesFewerSteps);
    assert!(chosen.restart.is_none());
    let probe = chosen.probe.unwrap();
    assert_eq!((probe.subjects, probe.explicit_failures), (3, 0));
    assert!(probe.explicit_steps > 0 && probe.explicit_steps <= probe.declared_steps);
    let execution = first.execution.unwrap();
    assert_eq!(execution.ode_solver, OdeSolverChoice::Vern7Jet);
    assert_eq!(execution.joint_pass, JointPassRealization::Factored);
    for (threads, lanes) in [(2, None), (8, Some(4))] {
        let again = fit(&case, &policy(OdeSolverChoice::PerFit, threads, lanes), 2);
        assert_eq!(record(&again), chosen, "{threads} threads, lanes {lanes:?}");
        assert_eq!(numbers(&again), numbers(&first), "{threads} threads");
    }
    let naming = RuntimePolicy {
        generic_ode_solver: named(GenericOdeSolverMethod::Vern7Jet),
        ..policy(OdeSolverChoice::Declared, 2, None)
    };
    let named_fit = fit(&case, &naming, 2);
    assert!(named_fit.ode_solver.is_none());
    assert_eq!(numbers(&named_fit), numbers(&first));
    // A fit left on its declared solver is another run.
    let declared = fit(&case, &policy(OdeSolverChoice::Declared, 2, None), 2);
    assert!(declared.ode_solver.is_none());
    assert!(!serde_json::to_string(&declared)
        .unwrap()
        .contains("ode_solver"));
    assert_ne!(declared.objective.to_bits(), first.objective.to_bits());
}

/// A model stiff at its start keeps the declared solver: the declared fit's numbers, the record
/// naming the failed probe solves.
#[test]
fn a_model_stiff_at_its_start_keeps_the_declared_solver() {
    let case = case(STIFF, 2, &[]);
    let chosen = fit(&case, &policy(OdeSolverChoice::PerFit, 2, None), 1);
    let record = record(&chosen);
    assert_eq!(record.solver, OdeSolverChoice::Declared);
    assert!(
        matches!(
            record.reason,
            OdeSolverReason::StiffAtStart | OdeSolverReason::ExplicitTakesMoreSteps
        ),
        "{record:?}"
    );
    assert!(record.restart.is_none());
    let declared = fit(&case, &policy(OdeSolverChoice::Declared, 2, None), 1);
    assert_eq!(chosen.execution, declared.execution);
    assert_eq!(numbers(&chosen), numbers(&declared));
}

/// A model that is ordinary where the fit starts and stiff on its way: the fit starts on the pair,
/// gives it up and ends with every number of the declared fit, naming what it threw away, at each
/// thread count.
#[test]
fn a_fit_that_meets_stiffness_on_its_way_starts_again_on_the_declared_solver() {
    let case = case(STIFF, 2, &[("KON", 0.0015625), ("KOFF", 0.0015625)]);
    let first = fit(&case, &policy(OdeSolverChoice::PerFit, 2, None), 12);
    let chosen = record(&first);
    assert_eq!(chosen.solver, OdeSolverChoice::Declared, "{chosen:?}");
    assert!(
        matches!(
            chosen.reason,
            OdeSolverReason::StiffDuringTheFit | OdeSolverReason::MoreStepsDuringTheFit
        ),
        "{chosen:?}"
    );
    let restart = chosen.restart.unwrap();
    assert_eq!(restart.from, OdeSolverChoice::Vern7Jet);
    assert!(restart.completed_iterations > 0 && restart.discarded_gradient_evaluations > 0);
    let declared = fit(&case, &policy(OdeSolverChoice::Declared, 2, None), 12);
    assert_eq!(first.execution, declared.execution);
    assert_eq!(numbers(&first), numbers(&declared));
    let again = fit(&case, &policy(OdeSolverChoice::PerFit, 8, None), 12);
    assert_eq!(record(&again), chosen);
    assert_eq!(numbers(&again), numbers(&first));
}

/// A network's free weights in the dynamics shut the factored pass out: the fit takes the pair
/// under the contracted adjoint, named in its `execution`, with the numbers of a fit that names
/// both. An optimizer that does not read that gradient keeps the declared solver, by name.
#[test]
fn a_network_in_the_dynamics_takes_the_contracted_adjoint() {
    let case = case(
        [
            "fixtures/neural_hybrid_ode.model.json",
            "fixtures/neural_hybrid_ode.events.json",
        ],
        8,
        &[],
    );
    let per_fit = policy(OdeSolverChoice::PerFit, 2, None);
    let chosen = fit(&case, &per_fit, 1);
    let taken = record(&chosen);
    assert_eq!(taken.solver, OdeSolverChoice::Vern7Jet, "{taken:?}");
    let execution = chosen.execution.unwrap();
    assert_eq!(
        execution.ode_gradient,
        OdeGradientRealization::ContractedAdjoint
    );
    assert_eq!(execution.joint_pass, JointPassRealization::Direct);
    let base = policy(OdeSolverChoice::Declared, 2, None);
    let naming = RuntimePolicy {
        execution: ExecutionPolicy {
            ode_gradient: OdeGradientRealization::ContractedAdjoint,
            ..base.execution
        },
        generic_ode_solver: named(GenericOdeSolverMethod::Vern7Jet),
        ..base
    };
    assert_eq!(numbers(&chosen), numbers(&fit(&case, &naming, 1)));
    let euclidean = fit_with_optimizer(
        OptimizerKind::Euclidean,
        &case.plan,
        &case.population,
        &per_fit,
        &config(1),
    )
    .unwrap();
    let kept = record(&euclidean);
    assert_eq!(kept.reason, OdeSolverReason::ExplicitRefused);
    assert!(
        kept.detail
            .as_ref()
            .unwrap()
            .contains("does not read the contracted adjoint"),
        "{kept:?}"
    );
}

/// A named solver, or another choice only the declared one was measured with, is kept and named; a
/// fit that is not covered chooses nothing and records nothing.
#[test]
fn a_named_solver_is_kept_and_an_uncovered_fit_records_nothing() {
    let case = case(MM_ORAL, 2, &[]);
    let base = policy(OdeSolverChoice::PerFit, 2, None);
    let direct = RuntimePolicy {
        execution: ExecutionPolicy {
            joint_pass: JointPassRealization::Direct,
            ..base.execution
        },
        ..base.clone()
    };
    let bdf_named = RuntimePolicy {
        generic_ode_solver: named(GenericOdeSolverMethod::Bdf),
        ..base.clone()
    };
    for (what, held, says) in [
        ("a named method", &bdf_named, "names a solver method"),
        ("the direct pass", &direct, "direct joint pass"),
    ] {
        let chosen = fit(&case, held, 1);
        let record = record(&chosen);
        assert_eq!(record.reason, OdeSolverReason::HeldByTheRequest, "{what}");
        assert!(record.detail.as_ref().unwrap().contains(says), "{record:?}");
        let declared = RuntimePolicy {
            execution: ExecutionPolicy {
                ode_solver: OdeSolverChoice::Declared,
                ..held.execution
            },
            ..held.clone()
        };
        assert_eq!(
            numbers(&chosen),
            numbers(&fit(&case, &declared, 1)),
            "{what}"
        );
    }
    let analytical = crate::case(
        [
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
        ],
        3,
        &[],
    );
    assert!(fit(&analytical, &base, 1).ode_solver.is_none());
}

/// Work that reads a fit takes the solver the fit names, unless it names one itself.
#[test]
fn work_that_reads_a_fit_takes_its_solver() {
    let case = case(MM_ORAL, 2, &[]);
    let base = policy(OdeSolverChoice::PerFit, 2, None);
    let chosen = fit(&case, &base, 1);
    let read = with_the_fits_solver(&base, chosen.execution.as_ref());
    assert_eq!(read.execution.ode_solver, OdeSolverChoice::Vern7Jet);
    assert_eq!(
        read.generic_ode_solver,
        named(GenericOdeSolverMethod::Vern7Jet)
    );
    let declared = policy(OdeSolverChoice::Declared, 2, None);
    assert_eq!(
        with_the_fits_solver(&declared, chosen.execution.as_ref()),
        declared
    );
    let of_a_declared_fit = with_the_fits_solver(&base, None);
    assert_eq!(
        of_a_declared_fit.generic_ode_solver,
        GenericOdeSolverPolicy::default()
    );
    assert_eq!(
        of_a_declared_fit.execution.ode_solver,
        OdeSolverChoice::Declared
    );
}

fn stage(
    id: &str,
    from: Option<&str>,
    optimizer: OptimizerKind,
    config: FitConfig,
) -> StageRequest {
    StageRequest {
        id: id.into(),
        optimizer,
        config,
        from: from.map(String::from),
        on_failure: StageFailurePolicy::Stop,
        continuation: ContinuationPolicy::AllowFiniteSeed,
        transfer: Default::default(),
        latent_seed: Default::default(),
        latent_structure: Default::default(),
    }
}

/// The stages of one pipeline run on one solver, chosen once at its start; a stage whose solver is
/// not left to it holds the whole pipeline on the declared one, by name.
#[test]
fn a_pipeline_chooses_once_for_every_stage() {
    let case = case(MM_ORAL, 2, &[]);
    let run = |stages| {
        run_pipeline(
            &case.package,
            &case.population,
            &policy(OdeSolverChoice::PerFit, 2, None),
            &PipelineRequest {
                schema_version: FIT_PIPELINE_REQUEST_SCHEMA.into(),
                stages,
            },
            &|package: &ModelPackage| package.compile(),
        )
        .unwrap()
    };
    let laplace = |id, from| stage(id, from, OptimizerKind::Lbfgs, config(1));
    let both = run(vec![
        laplace("first", None),
        laplace("second", Some("first")),
    ]);
    let chosen = both.ode_solver.as_deref().unwrap();
    assert_eq!(chosen.solver, OdeSolverChoice::Vern7Jet);
    for id in ["first", "second"] {
        let fit = both.stage(id).unwrap().marginal_fit().unwrap();
        assert_eq!(
            fit.execution.unwrap().ode_solver,
            OdeSolverChoice::Vern7Jet,
            "{id}"
        );
        assert!(fit.ode_solver.is_none(), "{id} chose again");
    }
    let first_order = FitConfig {
        population_objective: PopulationObjective::FirstOrderGaussianContinuous {
            information: FirstOrderInformationVariant::Full,
        },
        ..config(1)
    };
    let mixed = run(vec![
        stage(
            "fo",
            None,
            OptimizerKind::FullFisherRaoTrustRegion,
            first_order,
        ),
        laplace("laplace", Some("fo")),
    ]);
    let held = mixed.ode_solver.as_deref().unwrap();
    assert_eq!(
        (held.solver, held.reason),
        (OdeSolverChoice::Declared, OdeSolverReason::HeldByTheRequest)
    );
    assert_eq!(
        mixed
            .stage("laplace")
            .unwrap()
            .marginal_fit()
            .unwrap()
            .execution,
        None
    );
}
