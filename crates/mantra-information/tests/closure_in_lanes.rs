//! Issue #17: the Laplace closure of a population is the same closure whether each subject takes
//! its joint kernel pass on its own or the runtime policy asks for lanes, and it says how many
//! passes were taken in lanes.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::eval_counts;
use mantra_information::population_laplace_nll_implicit_function_theorem_closure_subject_level_cached as closure;
use mantra_information::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached as mixture_closure,
};
use mantra_model::{load_model_package, ExecutableModelPlan, LogDetHessianModel, RuntimePolicy};

macro_rules! fixture {
    ($model:literal, $events:literal) => {{
        let plan = load_model_package(include_bytes!(concat!("../../../", $model)))
            .unwrap()
            .package
            .compile()
            .unwrap();
        let population = compile_event_document(
            &load_event_document(include_bytes!(concat!("../../../", $events)))
                .unwrap()
                .document,
        )
        .unwrap();
        (plan, population)
    }};
}

/// Everything the closure returns, or its error, with every number as its shortest decimal that
/// reads back to the same bits (which tells `-0.0` from `0.0`), and the passes it offered to
/// lanes and took in them.
fn run(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> (String, u64, u64) {
    eval_counts::reset();
    let shown = format!("{:?}", closure(plan, population, policy, None));
    let counts = eval_counts::take_delta();
    (
        shown,
        counts.passes_offered_to_lanes,
        counts.passes_in_lanes,
    )
}

/// The closure at every lane count and thread count against the closure with no lanes asked for.
/// `offered` and `in_lanes` are the passes a lane request must offer and take in lanes; on
/// `threads_too_many_for_lanes` threads there are too few passes to give every thread a task
/// with any in lanes, so none is.
fn check_on(
    name: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    base: &RuntimePolicy,
    offered: u64,
    in_lanes: u64,
    threads_too_many_for_lanes: Option<usize>,
) -> String {
    let per_subject = run(
        plan,
        population,
        &RuntimePolicy {
            num_threads: Some(1),
            ..base.clone()
        },
    );
    assert_eq!((per_subject.1, per_subject.2), (0, 0), "{name}");
    for threads in [1, 4] {
        for lanes in [1, 2, 4, 8] {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                lanes: Some(lanes),
                ..base.clone()
            };
            let (shown, was_offered, was_in_lanes) = run(plan, population, &policy);
            assert_eq!(
                shown, per_subject.0,
                "{name}: {lanes} lanes, {threads} threads"
            );
            let expected = if lanes == 1 {
                (0, 0)
            } else if threads_too_many_for_lanes == Some(threads) {
                (offered, 0)
            } else {
                (offered, in_lanes)
            };
            assert_eq!(
                (was_offered, was_in_lanes),
                expected,
                "{name}: {lanes} lanes, {threads} threads"
            );
        }
    }
    per_subject.0
}

fn check(
    name: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    base: &RuntimePolicy,
    offered: u64,
    in_lanes: u64,
) -> String {
    check_on(name, plan, population, base, offered, in_lanes, None)
}

#[test]
fn the_closure_is_the_same_bits_with_its_passes_in_lanes() {
    let exact = RuntimePolicy::default();
    let without_logdet_curvature = RuntimePolicy {
        logdet_hessian: LogDetHessianModel::Excluded,
        ..RuntimePolicy::default()
    };

    let (plan, population) = fixture!(
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json"
    );
    let subjects = population.subjects.len() as u64;
    let fourth = check("basic", &plan, &population, &exact, subjects, subjects);
    // The third-order pass the adaptive trust region asks for is a different closure, and it too
    // is the same in lanes.
    let third = check(
        "basic, third order",
        &plan,
        &population,
        &without_logdet_curvature,
        subjects,
        subjects,
    );
    assert_ne!(fourth, third);
    // Control: a closure that is not an error and holds each subject's own contribution, so a
    // lane path that gave one subject another's derivative would differ.
    assert!(fourth.starts_with("Ok("), "{fourth}");

    // Each subject's pass runs on its own covariate-bound plan.
    let (plan, population) = fixture!(
        "validation/covariates/fixtures/initial_covariate.model.json",
        "validation/covariates/fixtures/population.events.json"
    );
    let subjects = population.subjects.len() as u64;
    check("covariates", &plan, &population, &exact, subjects, subjects);

    // The mammillary kernel with a depot, which steps its doses through its state.
    let (plan, population) = fixture!(
        "validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary_initial.model.json",
        "validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary.events.json"
    );
    let subjects = population.subjects.len() as u64;
    check(
        "two compartments",
        &plan,
        &population,
        &exact,
        subjects,
        subjects,
    );

    // A linear compartmental system stepped by its matrix exponential: seven compartments and
    // two endpoints, each reading its own.
    let (plan, mut population) = fixture!(
        "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json",
        "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json"
    );
    population.subjects.truncate(8);
    let subjects = population.subjects.len() as u64;
    check(
        "a matrix exponential with two endpoints",
        &plan,
        &population,
        &exact,
        subjects,
        subjects,
    );

    // A mammillary kernel with an absorption model has no lane form: every pass is offered and
    // none is taken in lanes.
    let (plan, population) = fixture!(
        "fixtures/mammillary_k0ka.model.json",
        "fixtures/mammillary_k0ka.events.json"
    );
    let subjects = population.subjects.len() as u64;
    check("mammillary", &plan, &population, &exact, subjects, 0);

    // An `omega` cell read: the pass runs on the plan with the cell promoted to a coordinate, and
    // the closure is folded back afterwards.
    let (plan, population) = fixture!(
        "validation/omega_sigma_leaves/fixtures/omega_mean_scale_variance_form.model.json",
        "validation/omega_sigma_leaves/fixtures/omega_mean_scale.events.json"
    );
    let subjects = population.subjects.len() as u64;
    check("omega read", &plan, &population, &exact, subjects, subjects);

    // A `sigma` read: the kernel pass runs on a shadow plan built per subject, which is the
    // per-subject function's.
    let (plan, population) = fixture!(
        "validation/omega_sigma_leaves/fixtures/sigma_mean_scale_variance_form.model.json",
        "validation/omega_sigma_leaves/fixtures/sigma_mean_scale.events.json"
    );
    let subjects = population.subjects.len() as u64;
    check("sigma read", &plan, &population, &exact, subjects, 0);
}

#[test]
fn a_failing_subject_fails_the_same_way_with_lanes() {
    // Subject 2 of 3 cannot be evaluated (a log-normal observation of a zero prediction).
    let (plan, population) = fixture!(
        "validation/error-handling/fixtures/oral_lognormal.model.json",
        "validation/error-handling/fixtures/mixed_population.events.json"
    );
    let aborting = RuntimePolicy::default();
    let capturing = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    // The failing subject never reaches its pass, so two are offered: one lane pass on one
    // thread, and a pass each on four, where a lane pass would leave three threads idle.
    let aborted = check_on("abort", &plan, &population, &aborting, 2, 2, Some(4));
    assert!(aborted.starts_with("Err("), "{aborted}");
    let captured = check_on("capture", &plan, &population, &capturing, 2, 2, Some(4));
    assert!(
        captured.starts_with("Ok(") && captured.contains("subject-2"),
        "{captured}"
    );

    // Every subject failing is an error under either policy.
    let (plan, population) = fixture!(
        "validation/error-handling/fixtures/oral_lognormal.model.json",
        "validation/error-handling/fixtures/all_adversarial_population.events.json"
    );
    let all_failed = check("all fail", &plan, &population, &capturing, 0, 0);
    assert!(all_failed.starts_with("Err("), "{all_failed}");
}

#[test]
fn a_lane_count_with_no_lane_pass_is_an_error() {
    let (plan, population) = fixture!(
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json"
    );
    for lanes in [0, 3, 16] {
        let policy = RuntimePolicy {
            lanes: Some(lanes),
            ..RuntimePolicy::default()
        };
        let error = closure(&plan, &population, &policy, None).unwrap_err();
        assert!(
            error.to_string().contains("lanes must be 1, 2, 4 or 8"),
            "{lanes}: {error}"
        );
    }
}

/// Everything the adaptive Gauss-Hermite closure returns, or its error, as [`run`] shows the
/// Laplace closure.
fn run_quadrature(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    nodes: usize,
    with_hessian: bool,
) -> (String, u64, u64) {
    eval_counts::reset();
    let result = if with_hessian {
        population_agq_nll_observed_hessian_cached(plan, population, policy, nodes, None)
    } else {
        population_agq_nll_gradient_cached(plan, population, policy, nodes, None)
    };
    let shown = match result {
        Ok(closure) => format!(
            "{:?} {:?} {:?} {:?} {:?} {:?} {:?}",
            closure.objective,
            closure.gradient,
            closure.hessian,
            closure.declaration,
            closure.sensitivities,
            closure.unconverged_subjects,
            closure.failed_subjects
        ),
        Err(error) => format!("error: {error}"),
    };
    let counts = eval_counts::take_delta();
    (
        shown,
        counts.passes_offered_to_lanes,
        counts.passes_in_lanes,
    )
}

/// The node passes one subject's grid offers to lane passes and how many a lane pass
/// computes: the points away from the centre, taken `lanes` consecutive points at a time. A
/// group with one point away from the centre takes it on its own.
fn node_passes(nodes: usize, dimension: usize, lanes: usize) -> (u64, u64) {
    let points = nodes.pow(dimension as u32);
    // An odd grid has its centre at the mode, whose blocks the closure already holds.
    let centre = (nodes % 2 == 1).then_some((points - 1) / 2);
    let (mut offered, mut in_lanes) = (0, 0);
    for first in (0..points).step_by(lanes) {
        let away = (first..points.min(first + lanes))
            .filter(|point| Some(*point) != centre)
            .count() as u64;
        offered += away;
        in_lanes += if away > 1 { away } else { 0 };
    }
    (offered, in_lanes)
}

/// Issue #17: the adaptive Gauss-Hermite closure takes each subject's joint pass at its mode the
/// way the Laplace closure does, and is the same closure with those passes in lanes: its
/// gradient (a third-order pass) and its observed Hessian (a fourth-order one). The passes at
/// the nodes are in lanes too, the nodes of one subject side by side: second-order ones for the
/// Hessian, and (issue #362) first-order ones for the gradient.
#[test]
fn the_quadrature_closure_is_the_same_bits_with_its_passes_in_lanes() {
    let check = |name: &str,
                 plan: &ExecutableModelPlan,
                 population: &SegmentedPopulation,
                 base: &RuntimePolicy,
                 nodes: usize,
                 offered: u64,
                 in_lanes: u64| {
        let mut shown = Vec::new();
        for with_hessian in [false, true] {
            let per_subject = run_quadrature(
                plan,
                population,
                &RuntimePolicy {
                    num_threads: Some(1),
                    ..base.clone()
                },
                nodes,
                with_hessian,
            );
            assert_eq!((per_subject.1, per_subject.2), (0, 0), "{name}");
            for threads in [1, 4] {
                for lanes in [2, 8] {
                    let policy = RuntimePolicy {
                        num_threads: Some(threads),
                        lanes: Some(lanes),
                        ..base.clone()
                    };
                    let (laned, was_offered, was_in_lanes) =
                        run_quadrature(plan, population, &policy, nodes, with_hessian);
                    assert_eq!(
                        laned, per_subject.0,
                        "{name}: {lanes} lanes, {threads} threads, Hessian {with_hessian}"
                    );
                    // The mode passes, and every subject's node passes: second order for the
                    // Hessian, first order for the gradient (issue #362).
                    let (node_offered, node_in_lanes) =
                        node_passes(nodes, plan.eta_dimension(), lanes);
                    assert_eq!(
                        (was_offered, was_in_lanes),
                        (
                            offered + offered * node_offered,
                            in_lanes + offered * node_in_lanes
                        ),
                        "{name}: {lanes} lanes, {threads} threads, Hessian {with_hessian}"
                    );
                }
            }
            shown.push(per_subject.0);
        }
        shown
    };
    let exact = RuntimePolicy::default();

    let (plan, population) = fixture!(
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json"
    );
    let subjects = population.subjects.len() as u64;
    let shown = check("basic", &plan, &population, &exact, 3, subjects, subjects);
    // Control: both are closures and not errors, and the Hessian is a different result.
    assert!(!shown[0].starts_with("error") && !shown[1].starts_with("error"));
    assert_ne!(shown[0], shown[1]);

    // The closure reduces its subjects in the order of their ids, whatever order the population
    // holds them in: a population held in another order gives each id its own subject's result.
    let mut reversed = population.clone();
    reversed.subjects.reverse();
    assert!(reversed.subjects[0].subject > reversed.subjects[1].subject);
    let backwards = check(
        "basic, held in reverse",
        &plan,
        &reversed,
        &exact,
        3,
        subjects,
        subjects,
    );
    assert_eq!(backwards, shown);

    // Each subject's pass runs on its own covariate-bound plan.
    let (plan, population) = fixture!(
        "validation/covariates/fixtures/initial_covariate.model.json",
        "validation/covariates/fixtures/population.events.json"
    );
    let subjects = population.subjects.len() as u64;
    check(
        "covariates",
        &plan,
        &population,
        &exact,
        2,
        subjects,
        subjects,
    );

    // An `omega` cell read: the closure is folded back after the nodes.
    let (plan, population) = fixture!(
        "validation/omega_sigma_leaves/fixtures/omega_mean_scale_variance_form.model.json",
        "validation/omega_sigma_leaves/fixtures/omega_mean_scale.events.json"
    );
    let subjects = population.subjects.len() as u64;
    check(
        "omega read",
        &plan,
        &population,
        &exact,
        2,
        subjects,
        subjects,
    );

    // A subject that cannot be evaluated, captured and not: the same failure either way.
    let (plan, population) = fixture!(
        "validation/error-handling/fixtures/oral_lognormal.model.json",
        "validation/error-handling/fixtures/mixed_population.events.json"
    );
    let capturing = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    for (name, policy) in [("abort", &exact), ("capture", &capturing)] {
        let per_subject = run_quadrature(&plan, &population, policy, 2, true);
        let laned = run_quadrature(
            &plan,
            &population,
            &RuntimePolicy {
                lanes: Some(2),
                num_threads: Some(1),
                ..policy.clone()
            },
            2,
            true,
        );
        assert_eq!(laned.0, per_subject.0, "{name}");
        // Two subjects reach their mode pass. Their node passes are counted where the closure
        // has results to count them from, which an aborted call does not.
        let (node_offered, node_in_lanes) = if name == "capture" {
            node_passes(2, plan.eta_dimension(), 2)
        } else {
            (0, 0)
        };
        assert_eq!(
            (laned.1, laned.2),
            (2 + 2 * node_offered, 2 + 2 * node_in_lanes),
            "{name}"
        );
    }
    let captured = run_quadrature(&plan, &population, &capturing, 2, true).0;
    assert!(captured.contains("subject-2"), "{captured}");
    assert!(run_quadrature(&plan, &population, &exact, 2, true)
        .0
        .starts_with("error"));
}

/// Issue #17: a population mixture's closure takes one joint pass per class at that class's
/// mode, and with lanes asked for a subject's classes share a lane pass: each class has its own
/// plan and its own mode, and the subject's records are the same in every lane.
#[test]
fn the_mixture_closure_is_the_same_bits_with_its_classes_in_lanes() {
    // The checked-in events hold two subjects; six dose levels of them make twelve.
    let mut document = load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap()
    .document;
    let once = std::mem::take(&mut document.records);
    for copy in 0..6 {
        for record in &once {
            let mut record = record.clone();
            record.subject = mantra_types::SubjectId(format!("{}-{copy}", record.subject.0));
            record.source_row = document.records.len();
            if let mantra_data::EventKind::Dose {
                amount: Some(amount),
                ..
            } = &mut record.event
            {
                *amount *= 1.0 + 0.15 * copy as f64;
            }
            document.records.push(record);
        }
    }
    let population = compile_event_document(&document).unwrap();
    let subjects = population.subjects.len() as u64;
    assert_eq!(subjects, 12);

    for (name, model) in [
        (
            "fixed weights",
            &include_bytes!(
                "../../../validation/population_mixture/fixtures/two_class_recovery.model.json"
            )[..],
        ),
        (
            "fitted weights",
            &include_bytes!(
                "../../../validation/population_mixture/fixtures/two_class_recovery_fit_weights.model.json"
            )[..],
        ),
    ] {
        let plan = load_model_package(model).unwrap().package.compile().unwrap();
        let classes = plan.population_mixture.as_ref().unwrap().classes.len() as u64;
        assert_eq!(classes, 2, "{name}");
        let run = |policy: &RuntimePolicy| {
            eval_counts::reset();
            let shown = match mixture_closure(&plan, &population, policy, None) {
                Ok(closure) => format!("{closure:?}"),
                Err(error) => format!("error: {error}"),
            };
            let counts = eval_counts::take_delta();
            (
                shown,
                counts.passes_offered_to_lanes,
                counts.passes_in_lanes,
            )
        };
        let per_subject = run(&RuntimePolicy {
            num_threads: Some(1),
            ..RuntimePolicy::default()
        });
        assert_eq!((per_subject.1, per_subject.2), (0, 0), "{name}");
        // Control: a closure, whose classes' contributions differ, so a class given the other's
        // derivative would show.
        assert!(!per_subject.0.starts_with("error"), "{name}: {}", per_subject.0);
        for threads in [1, 4] {
            for lanes in [2, 4, 8] {
                let (laned, offered, in_lanes) = run(&RuntimePolicy {
                    num_threads: Some(threads),
                    lanes: Some(lanes),
                    ..RuntimePolicy::default()
                });
                assert_eq!(laned, per_subject.0, "{name}: {lanes} lanes, {threads} threads");
                // Every subject's two classes are one lane pass of two, whatever is asked: the
                // classes are taken inside the subject's task.
                assert_eq!(
                    (offered, in_lanes),
                    (subjects * classes, subjects * classes),
                    "{name}: {lanes} lanes, {threads} threads"
                );
            }
        }
    }
}
