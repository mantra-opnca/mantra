//! Issue #413: `rtr`'s declared conventional trust-region step on the population fitters.
//!
//! Under a box wide enough to hold the optimum, the step reaches `rtr`'s own optimum on the
//! single-level fixture and on every structure's cohort, and the result's optimizer names it. A
//! side that cuts the optimum off holds the fit at that side, converged on the scaled gradient,
//! which vanishes there, and the fit names the coordinate `estimate_at_declared_bound`. The fit
//! is bitwise independent of the thread count. An optimizer that takes no trust-region step, a
//! start outside the box and a mixture's fitted class weights are refused by name.

#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/structured_cohorts.rs"]
mod cohorts;
#[path = "support/group_hub_recovery.rs"]
mod group_hub;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod group_occasion;
#[path = "support/population_mixture.rs"]
mod mixture;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::any_fit::{fit_any, LatentStructureSettings};
use mantra_fit::global_search::{CoordinateBox, CoordinateRange, CoordinateTarget};
use mantra_fit::{
    fit_with_optimizer, ConventionalTrustRegion, FitConfig, FitResult, OptimizerKind,
    TrustRegionStep,
};
use mantra_model::chart_coordinate::ChartCoordinate;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, SemanticId};

fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(include_bytes!(
        "../../../validation/basic/fixtures/simple_initial.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = compile_event_document(
        &load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    (plan, population)
}

/// A box of `half_width` chart units either side of the start on every one of `coordinates`.
fn wide(coordinates: &[ChartCoordinate], half_width: f64) -> Vec<CoordinateBox> {
    coordinates
        .iter()
        .map(|coordinate| CoordinateBox {
            target: coordinate.target.clone(),
            range: CoordinateRange::chart_offset(-half_width, half_width),
            scale: None,
        })
        .collect()
}

fn conventional(config: &FitConfig, bounds: Vec<CoordinateBox>) -> FitConfig {
    FitConfig {
        trust_region_step: TrustRegionStep::Conventional(ConventionalTrustRegion {
            bounds,
            scales: Vec::new(),
        }),
        ..config.clone()
    }
}

fn single_level(config: &FitConfig, policy: &RuntimePolicy) -> mantra_types::Result<FitResult> {
    let (plan, population) = fixture();
    fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, policy, config)
}

fn coordinates(plan: &ExecutableModelPlan) -> Vec<ChartCoordinate> {
    plan.chart_coordinates(&plan.theta_blocks())
}

/// The log of the positive parameter `coordinate` moves, in `model`.
fn log_value(model: &mantra_model::ScientificModel, coordinate: &ChartCoordinate) -> f64 {
    let CoordinateTarget::Parameter { id } = &coordinate.target else {
        panic!("{} is not a parameter", coordinate.target);
    };
    let parameter = model.parameters.iter().find(|p| p.id == *id).unwrap();
    mantra_types::math::ln(parameter.value)
}

#[test]
fn the_conventional_step_reaches_rtrs_optimum_on_the_single_level_fixture() {
    let (plan, _) = fixture();
    let base = cohorts::config();
    let policy = cohorts::policy();
    let reference = single_level(&base, &policy).unwrap();
    assert!(reference.converged);
    let fit = single_level(
        &conventional(&base, wide(&coordinates(&plan), 10.0)),
        &policy,
    )
    .unwrap();
    assert!(fit.converged, "{:?}", fit.iterations.last());
    assert_eq!(
        fit.optimizer,
        format!("{}[trust_region=conventional]", reference.optimizer)
    );
    assert!(
        !fit.boundary_diagnostics
            .iter()
            .any(|line| line.starts_with("estimate_at_declared_bound")),
        "{:?}",
        fit.boundary_diagnostics
    );
    let gap = (fit.objective - reference.objective).abs();
    assert!(
        gap < cohorts::OBJECTIVE_AGREEMENT,
        "conventional {} against rtr {}",
        fit.objective,
        reference.objective
    );
}

#[test]
fn a_side_that_cuts_the_optimum_off_holds_the_fit_there() {
    let (plan, _) = fixture();
    let base = cohorts::config();
    let policy = cohorts::policy();
    let reference = single_level(&base, &policy).unwrap();
    let coordinates = coordinates(&plan);
    let start_of = |coordinate: &ChartCoordinate| log_value(&plan.model, coordinate);
    // The logged parameter (structural or residual) the fit moves furthest.
    let moved = |coordinate: &ChartCoordinate| {
        (log_value(&reference.model, coordinate) - start_of(coordinate)).abs()
    };
    let label = coordinates
        .iter()
        .filter(|c| matches!(c.target, CoordinateTarget::Parameter { .. }) && c.is_log())
        .max_by(|a, b| moved(a).total_cmp(&moved(b)))
        .unwrap()
        .clone();
    let start = start_of(&label);
    let optimum = log_value(&reference.model, &label);
    assert!(
        (optimum - start).abs() > 0.1,
        "{}: {start} -> {optimum}",
        label.target
    );
    // The side halfway from the start to the optimum, the other one far away.
    let side = start + 0.5 * (optimum - start);
    let range = if optimum > start {
        [start - 5.0, side]
    } else {
        [side, start + 5.0]
    };
    let mut bounds = wide(&coordinates, 10.0);
    bounds.retain(|bound| bound.target != label.target);
    bounds.push(CoordinateBox {
        target: label.target.clone(),
        range: CoordinateRange::chart(range[0], range[1]),
        scale: None,
    });
    let fit = single_level(&conventional(&base, bounds), &policy).unwrap();
    assert!(fit.converged, "{:?}", fit.iterations.last());
    let held = log_value(&fit.model, &label);
    assert!(
        (held - side).abs() < 1e-3 && range[0] < held && held < range[1],
        "{}: held at {held}, side {side}",
        label.target
    );
    assert!(fit.objective > reference.objective);
    // Named, so the fit's uncertainty is not qualified; no other coordinate is at a side.
    let at_bound: Vec<&String> = fit
        .boundary_diagnostics
        .iter()
        .filter(|line| line.starts_with("estimate_at_declared_bound"))
        .collect();
    assert_eq!(at_bound.len(), 1, "{at_bound:?}");
    assert!(
        at_bound[0].starts_with(&format!(
            "estimate_at_declared_bound: {} = ",
            label.describe()
        )),
        "{}",
        at_bound[0]
    );
}

#[test]
fn the_conventional_step_reaches_rtrs_optimum_on_every_structure() {
    for case in cohorts::cases() {
        let run = |config: &FitConfig| {
            fit_any(
                OptimizerKind::Rtr,
                &case.plan,
                &case.population,
                &cohorts::policy(),
                config,
                &LatentStructureSettings::default(),
            )
            .unwrap_or_else(|error| panic!("{}: {error}", case.name))
        };
        let reference = run(&cohorts::config());
        let names = coordinates(&case.plan);
        let fit = run(&conventional(&cohorts::config(), wide(&names, 10.0)));
        assert!(fit.converged(), "{}", case.name);
        assert_eq!(
            fit.optimizer(),
            format!("{}[trust_region=conventional]", reference.optimizer()),
            "{}",
            case.name
        );
        assert!(
            !fit.boundary_diagnostics()
                .iter()
                .any(|line| line.starts_with("estimate_at_declared_bound")),
            "{}",
            case.name
        );
        let gap = (fit.objective() - reference.objective()).abs();
        assert!(
            gap < cohorts::OBJECTIVE_AGREEMENT,
            "{}: conventional {} against rtr {}",
            case.name,
            fit.objective(),
            reference.objective()
        );
    }
}

#[test]
fn a_conventional_fit_is_the_same_bytes_at_any_thread_count() {
    let (plan, _) = fixture();
    let config = conventional(&cohorts::config(), wide(&coordinates(&plan), 10.0));
    let bytes = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..cohorts::policy()
        };
        serde_json::to_vec(&single_level(&config, &policy).unwrap()).unwrap()
    };
    let one = bytes(1);
    assert_eq!(one, bytes(2));
    assert_eq!(one, bytes(8));
}

#[test]
fn the_conventional_step_is_refused_where_it_cannot_be_taken() {
    let (plan, population) = fixture();
    let coordinates = coordinates(&plan);
    let config = conventional(&cohorts::config(), wide(&coordinates, 10.0));
    let error = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &plan,
        &population,
        &cohorts::policy(),
        &config,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("trust_region_step"), "{error}");

    let mut outside = wide(&coordinates, 10.0);
    outside[0].range = CoordinateRange::chart_offset(1.0, 2.0);
    let error = single_level(
        &conventional(&cohorts::config(), outside),
        &cohorts::policy(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("start_outside_box"), "{error}");

    // A mixture's fitted class weights have no box; fixed weights add no coordinate.
    let population = mixture::balanced_truth_population();
    let fitted = mixture::two_class_mixture_model(
        3.0,
        6.0,
        serde_json::json!({"kind": "fit", "initial": [0.5, 0.5]}),
    );
    let config = conventional(&cohorts::config(), Vec::new());
    let error = fit_with_optimizer(
        OptimizerKind::Rtr,
        &fitted,
        &population,
        &cohorts::policy(),
        &config,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("class weights"), "{error}");
    let fixed = mixture::two_class_mixture_model(
        3.0,
        6.0,
        serde_json::json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let short = FitConfig {
        max_iterations: 3,
        ..config
    };
    fit_with_optimizer(
        OptimizerKind::Rtr,
        &fixed,
        &population,
        &cohorts::policy(),
        &short,
    )
    .unwrap();
}

/// A population search hands the step to its `rtr` polish. The box is the search's: an offset side
/// is read from the searched package's value, so every polish reads the same box from wherever the
/// search started it, and only each polish's own start must lie inside it. Here the package's own
/// `log_CL` lies below the box and every start inside it: under a box read at each polish's start,
/// or a start test at the package, every polish would be refused.
#[test]
fn a_search_hands_the_step_to_its_rtr_polish_under_the_searched_package_box() {
    use mantra_fit::global_search::{
        BoxPolicy, GlobalSearchRequest, HeldCoordinates, MultistartSpec, PolishSpec,
        SearchAlgorithm, SearchBudget, GLOBAL_SEARCH_REQUEST_SCHEMA,
    };
    let search = |polish: OptimizerKind| GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm: SearchAlgorithm::Multistart(MultistartSpec {
            starts: 4,
            include_package_start: false,
            same_optimum_radius: 1e-3,
        }),
        coordinates: vec![CoordinateBox {
            target: CoordinateTarget::parameter("CL"),
            range: CoordinateRange::chart_offset(0.5, 1.0),
            scale: None,
        }],
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget { evaluations: 4 },
        seed: 413,
        stops: None,
        inventory: None,
        polish: Some(PolishSpec {
            optimizer: polish,
            representatives: 2,
            alternative_optimum_tolerance: 1e-3,
        }),
    };
    let side = vec![CoordinateBox {
        target: CoordinateTarget::parameter("CL"),
        range: CoordinateRange::chart_offset(0.25, 2.0),
        scale: None,
    }];
    let (plan, population) = fixture();
    let run = |polish: OptimizerKind| {
        let config = conventional(
            &FitConfig {
                global_search: Some(Box::new(search(polish))),
                max_iterations: 60,
                ..cohorts::config()
            },
            side.clone(),
        );
        fit_with_optimizer(
            OptimizerKind::Multistart,
            &plan,
            &population,
            &cohorts::policy(),
            &config,
        )
    };
    let result = run(OptimizerKind::Rtr).unwrap();
    assert!(
        result.optimizer.ends_with("[trust_region=conventional]"),
        "{}",
        result.optimizer
    );
    let report = result.global_search.as_deref().unwrap();
    let polish = report.polish.as_ref().unwrap();
    assert_eq!(polish.fits.len(), 2);
    let clearance = ChartCoordinate::of_parameter(
        &SemanticId("CL".into()),
        mantra_model::ParameterDomain::Positive,
    );
    let package_cl = log_value(&plan.model, &clearance);
    for fit in &polish.fits {
        assert!(fit.failure.is_none(), "{:?}", fit.failure);
        // The reported fit is the result itself, moved out of the report.
        let fitted = fit.result.as_deref().unwrap_or(&result);
        assert!(
            fitted.optimizer.ends_with("[trust_region=conventional]"),
            "{}",
            fitted.optimizer
        );
        // Every polish stays inside the searched package's box, whatever it started from.
        let cl = log_value(&fitted.model, &clearance);
        assert!(
            cl > package_cl + 0.25 && cl < package_cl + 2.0,
            "{cl} {package_cl}"
        );
    }

    // A polish other than rtr takes no step the box could replace.
    let error = run(OptimizerKind::Lbfgs).unwrap_err().to_string();
    assert!(error.contains("trust_region_step"), "{error}");
}
