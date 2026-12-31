//! A population search over a population mixture and over a baseline FREM model (issue #308): the
//! class weights and the joint covariance rows are searched as any other chart coordinate is,
//! every candidate is the fit's own objective at its point, and a polish reaches the optimum a
//! local fit started in the right basin finds. The one refusal left is `gage`'s closed-form scale
//! profile on a mixture, by its reason.

#[path = "support/population_mixture.rs"]
mod support;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_fit::global_search::*;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::json;
use support::{balanced_truth_population, two_class_mixture_model, CL_FAST, CL_SLOW};

fn offset(target: CoordinateTarget, low: f64, high: f64) -> CoordinateBox {
    CoordinateBox {
        target,
        range: CoordinateRange::chart_offset(low, high),
        scale: None,
    }
}

fn request(coordinates: Vec<CoordinateBox>, starts: usize) -> GlobalSearchRequest {
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm: SearchAlgorithm::Multistart(MultistartSpec {
            starts,
            include_package_start: true,
            same_optimum_radius: 0.05,
        }),
        coordinates,
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget {
            evaluations: starts + 1,
        },
        seed: 308,
        stops: None,
        inventory: None,
        polish: Some(PolishSpec {
            optimizer: OptimizerKind::Lbfgs,
            representatives: 1,
            alternative_optimum_tolerance: 1e-3,
        }),
    }
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

fn search(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: GlobalSearchRequest,
    threads: usize,
) -> FitResult {
    fit_with_optimizer(
        OptimizerKind::Multistart,
        plan,
        population,
        &policy(threads),
        &FitConfig {
            global_search: Some(Box::new(request)),
            ..FitConfig::default()
        },
    )
    .unwrap()
}

/// Every scored candidate is the Laplace objective at its own point, evaluated here from the
/// plan the chart gives there.
fn candidates_are_the_objective(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    result: &FitResult,
    targets: &[CoordinateTarget],
) {
    let runtime = policy(2);
    let field = PopulationMetricField::new(
        plan,
        population,
        &runtime,
        ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        0.0,
    )
    .unwrap();
    let chart = field.chart_coordinates();
    let start = field.coordinates().unwrap();
    let mut scored = 0;
    for row in &result.global_search.as_ref().unwrap().archive_rows {
        let Outcome::Finite { value } = row.outcome else {
            continue;
        };
        let mut full = start.clone();
        for (target, x) in targets.iter().zip(&row.point) {
            full[chart.iter().position(|c| c.is_named_by(target)).unwrap()] = *x;
        }
        let at = field.apply_coordinates(&full).unwrap();
        let direct = mantra_engine::evaluate_population(&at, population, &runtime).unwrap();
        assert_eq!(value.to_bits(), direct.objective.unwrap().to_bits());
        scored += 1;
    }
    assert!(scored >= 6, "{scored} candidates scored");
}

/// From the midpoint of the two clearances, where a gradient method sits on the symmetric saddle
/// and never leaves, the search separates the classes and fits their weights.
#[test]
fn a_mixture_is_searched_over_its_class_weights_from_its_symmetric_saddle() {
    let midpoint = 0.5 * (CL_SLOW + CL_FAST);
    let weights = json!({"kind": "fit", "initial": [0.5, 0.5]});
    let plan = two_class_mixture_model(midpoint, midpoint, weights);
    let population = balanced_truth_population();
    let weight = plan
        .chart_coordinates(&[mantra_model::chart_coordinate::ChartBlock::MixtureWeights])[0]
        .target
        .clone();
    let targets = [
        CoordinateTarget::parameter("CL_SLOW"),
        CoordinateTarget::parameter("CL_FAST"),
        weight,
    ];
    let boxes = || {
        vec![
            offset(targets[0].clone(), -1.5, 1.0),
            offset(targets[1].clone(), -1.5, 1.0),
            offset(targets[2].clone(), -1.0, 1.0),
        ]
    };
    let result = search(&plan, &population, request(boxes(), 12), 2);
    candidates_are_the_objective(&plan, &population, &result, &targets);
    let local = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &plan,
        &population,
        &policy(2),
        &FitConfig::default(),
    )
    .unwrap();
    assert!(
        result.objective < local.objective - 5.0,
        "the search {} against the fit from the saddle {}",
        result.objective,
        local.objective
    );
    let slow = support::fixed_value(&result, "CL_SLOW");
    let fast = support::fixed_value(&result, "CL_FAST");
    let (low, high) = (slow.min(fast), slow.max(fast));
    assert!((low / CL_SLOW - 1.0).abs() < 0.25, "{low}");
    assert!((high / CL_FAST - 1.0).abs() < 0.25, "{high}");
    let eight = search(&plan, &population, request(boxes(), 12), 8);
    assert_eq!(
        serde_json::to_value(&result).unwrap()["model"],
        serde_json::to_value(&eight).unwrap()["model"]
    );
}

/// `gage`'s scale profile reads one prediction a record; a mixture has one for each class.
#[test]
fn a_scale_profile_on_a_mixture_is_refused_by_its_reason() {
    let plan = two_class_mixture_model(2.0, 8.0, json!({"kind": "fixed", "values": [0.5, 0.5]}));
    let gage = GlobalSearchRequest {
        algorithm: SearchAlgorithm::Gage(GageSpec {
            population: 8,
            elite_fraction: 0.2,
            max_parents: 4,
            archive_size: 2,
            initial_population: InitialPopulation::Uniform,
            include_package_start: false,
            crossover: Crossover::FixedFraction { split: 0.5 },
            mutation: Mutation::RandomReset {
                per_gene_probability: 0.2,
            },
            engineering: Engineering {
                scale_profile: Some(ScaleProfileSpec {
                    target: CoordinateTarget::parameter("V"),
                    rule: ScaleProfileRule::MedianRatio,
                }),
                ..Engineering::default()
            },
        }),
        stops: Some(SearchStops {
            sigma_tolerance: 1e-9,
            flat_window: 5,
            flat_resolution: 1e-9,
            max_consecutive_refusals: 50,
        }),
        polish: None,
        ..request(
            vec![offset(CoordinateTarget::parameter("V"), -1.0, 1.0)],
            16,
        )
    };
    let error = fit_with_optimizer(
        OptimizerKind::Gage,
        &plan,
        &balanced_truth_population(),
        &policy(1),
        &FitConfig {
            global_search: Some(Box::new(gage)),
            ..FitConfig::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("scale_profile") && error.contains("one for each class"),
        "{error}"
    );
}

fn frem(name: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/frem/");
    let read = |part: &str| std::fs::read(format!("{folder}{name}.{part}.json")).unwrap();
    let plan = load_model_package(&read("model")[..])
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(&read("events")[..]).unwrap().document;
    let population = compile_event_document(&events).unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    (plan, population)
}

/// A FREM model's joint covariance rows, covariate means and cell probabilities are coordinates
/// of the search: a candidate is the joint observed-data objective at its point, and the polished
/// fit is no worse than the local fit from the package.
#[test]
fn a_frem_model_is_searched_over_its_joint_block() {
    for name in [
        "one_compartment_oral_frem",
        "one_compartment_oral_frem_categorical",
        "linear_ordinal",
    ] {
        let (plan, population) = frem(name);
        let runtime = policy(2);
        let field = PopulationMetricField::new(
            &plan,
            &population,
            &runtime,
            ExperimentalMetricKind::ObservedLaplaceHessian,
            1e-4,
            0.0,
        )
        .unwrap();
        let names = field.chart_coordinates();
        // The first population coordinate and the last two: the joint block's own.
        let labels = [&names[0], &names[names.len() - 2], &names[names.len() - 1]];
        let targets = labels.map(|c| c.target.clone());
        let boxes = targets
            .iter()
            .map(|target| CoordinateBox {
                // A real-domain effect has no chart unit of its own: its scale is declared.
                scale: (*target == CoordinateTarget::parameter("R1")).then_some(1.0),
                ..offset(target.clone(), -0.3, 0.3)
            })
            .collect();
        let result = search(&plan, &population, request(boxes, 8), 2);
        candidates_are_the_objective(&plan, &population, &result, &targets);
        let local = fit_with_optimizer(
            OptimizerKind::Lbfgs,
            &plan,
            &population,
            &runtime,
            &FitConfig::default(),
        )
        .unwrap();
        println!(
            "{name} {targets:?}: {} {}",
            result.objective, local.objective
        );
        assert!(
            result.objective <= local.objective + 1e-3,
            "{name}: {} {}",
            result.objective,
            local.objective
        );
    }
}
