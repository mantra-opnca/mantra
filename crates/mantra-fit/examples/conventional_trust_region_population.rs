//! Issue #413's population evidence: `rtr`'s declared conventional trust-region step on the
//! population fitters, against `rtr`'s own step on the same fit.
//!
//! On the single-level fixture (`validation/basic`) and on each latent structure's acceptance
//! cohort (`tests/support/structured_cohorts.rs`), from one start, it fits `rtr` and `rtr` under
//! `trust_region_step = conventional` over a box ten chart units either side of the start on every
//! coordinate, and records each fit's objective, convergence, iterations, the largest difference of
//! a chart estimate and any coordinate named at a side. On the single-level fixture it then puts
//! one side halfway from the start to the logged parameter the fit moves furthest, and records where
//! the fit holds that coordinate and what it names; and it fits the wide box at 1, 2 and 8 threads
//! and records each result's SHA-256. `validation/scripts/render_conventional_trust_region.py`
//! renders the page and `verify_conventional_trust_region.py` holds it to what the page states.
//!
//!     cargo run --release -p mantra-fit --example conventional_trust_region_population -- [ROOT]

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

#[path = "../tests/support/group_chain.rs"]
mod chain;
#[path = "../tests/support/structured_cohorts.rs"]
mod cohorts;
#[path = "../tests/support/group_hub_recovery.rs"]
mod group_hub;
#[path = "../tests/support/group_occasion_recovery_fixture.rs"]
mod group_occasion;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::any_fit::{fit_any, AnyFitResult, LatentStructureSettings};
use mantra_fit::global_search::{CoordinateBox, CoordinateRange, CoordinateTarget};
use mantra_fit::{ConventionalTrustRegion, FitConfig, OptimizerKind, TrustRegionStep};
use mantra_model::chart_coordinate::ChartCoordinate;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const OUTPUT: &str = "validation/conventional_trust_region/reports/population.json";
/// Chart units either side of the start on every coordinate.
const WIDE: f64 = 10.0;

fn fixture(root: &std::path::Path) -> (ExecutableModelPlan, SegmentedPopulation) {
    let read = |name: &str| std::fs::read(root.join("validation/basic/fixtures").join(name));
    let plan = load_model_package(&read("simple_initial.model.json").unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population = compile_event_document(
        &load_event_document(&read("simple_population.events.json").unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    (plan, population)
}

fn boxed(chart: &[ChartCoordinate]) -> Vec<CoordinateBox> {
    chart
        .iter()
        .map(|coordinate| CoordinateBox {
            target: coordinate.target.clone(),
            range: CoordinateRange::chart_offset(-WIDE, WIDE),
            scale: None,
        })
        .collect()
}

fn conventional(bounds: Vec<CoordinateBox>) -> FitConfig {
    FitConfig {
        trust_region_step: TrustRegionStep::Conventional(ConventionalTrustRegion {
            bounds,
            scales: Vec::new(),
        }),
        ..cohorts::config()
    }
}

fn fit(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> AnyFitResult {
    fit_any(
        OptimizerKind::Rtr,
        plan,
        population,
        policy,
        config,
        &LatentStructureSettings::default(),
    )
    .expect("the fit runs")
}

fn at_bound(result: &AnyFitResult) -> Vec<String> {
    result
        .boundary_diagnostics()
        .iter()
        .filter(|line| line.starts_with("estimate_at_declared_bound"))
        .cloned()
        .collect()
}

fn summary(result: &AnyFitResult) -> Value {
    json!({
        "optimizer": result.optimizer(),
        "objective": result.objective(),
        "converged": result.converged(),
        "iterations": result.iterations().len(),
        "at_declared_bound": at_bound(result),
    })
}

/// The largest difference between two fits' chart estimates, and the coordinate it is on.
fn largest_difference(a: &AnyFitResult, b: &AnyFitResult) -> (f64, String) {
    let ours = cohorts::chart_estimates(a.model());
    let theirs = cohorts::chart_estimates(b.model());
    ours.iter()
        .zip(&theirs)
        .map(|((name, x), (_, y))| ((x - y).abs(), name.clone()))
        .fold((0.0, String::new()), |best, next| {
            if next.0 > best.0 {
                next
            } else {
                best
            }
        })
}

fn row(
    case: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    chart: &[ChartCoordinate],
) -> Value {
    let policy = cohorts::policy();
    let riemannian = fit(plan, population, &policy, &cohorts::config());
    let conventional = fit(plan, population, &policy, &conventional(boxed(chart)));
    let (largest, coordinate) = largest_difference(&conventional, &riemannian);
    json!({
        "case": case,
        "coordinates": chart.len(),
        "riemannian": summary(&riemannian),
        "conventional": summary(&conventional),
        "objective_gap": conventional.objective() - riemannian.objective(),
        "largest_chart_difference": largest,
        "largest_chart_difference_on": coordinate,
    })
}

fn log_value(model: &mantra_model::ScientificModel, coordinate: &ChartCoordinate) -> f64 {
    let CoordinateTarget::Parameter { id } = &coordinate.target else {
        panic!("{} is not a parameter", coordinate.target);
    };
    mantra_types::math::ln(
        model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .expect("the parameter")
            .value,
    )
}

fn main() {
    let root = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let (plan, population) = fixture(&root);
    let chart = plan.chart_coordinates(&plan.theta_blocks());
    let mut rows = vec![row("single_level", &plan, &population, &chart)];
    for case in cohorts::cases() {
        let chart = case.plan.chart_coordinates(&case.plan.theta_blocks());
        rows.push(row(case.name, &case.plan, &case.population, &chart));
    }

    // A side halfway from the start to the logged parameter the fit moves furthest.
    let policy = cohorts::policy();
    let reference = fit(&plan, &population, &policy, &cohorts::config());
    let label = chart
        .iter()
        .filter(|c| matches!(c.target, CoordinateTarget::Parameter { .. }) && c.is_log())
        .max_by(|a, b| {
            let moved = |c: &ChartCoordinate| {
                (log_value(reference.model(), c) - log_value(&plan.model, c)).abs()
            };
            moved(a).total_cmp(&moved(b))
        })
        .expect("a logged fixed effect")
        .clone();
    let start = log_value(&plan.model, &label);
    let optimum = log_value(reference.model(), &label);
    let side = start + 0.5 * (optimum - start);
    let range = if optimum > start {
        [start - 5.0, side]
    } else {
        [side, start + 5.0]
    };
    let mut bounds = boxed(&chart);
    bounds.retain(|bound| bound.target != label.target);
    bounds.push(CoordinateBox {
        target: label.target.clone(),
        range: CoordinateRange::chart(range[0], range[1]),
        scale: None,
    });
    let held = fit(&plan, &population, &policy, &conventional(bounds));
    let held_at = log_value(held.model(), &label);
    let binding = json!({
        "coordinate": label.label,
        "start": start,
        "unconstrained_optimum": optimum,
        "side": side,
        "held_at": held_at,
        "distance_inside": (held_at - side).abs(),
        "inside": range[0] < held_at && held_at < range[1],
        "objective": held.objective(),
        "objective_above_unconstrained": held.objective() - reference.objective(),
        "converged": held.converged(),
        "at_declared_bound": at_bound(&held),
    });

    // The wide box's fit at 1, 2 and 8 threads.
    let threads: Vec<Value> = [1, 2, 8]
        .into_iter()
        .map(|count| {
            let policy = RuntimePolicy {
                num_threads: Some(count),
                ..cohorts::policy()
            };
            let result = fit(&plan, &population, &policy, &conventional(boxed(&chart)));
            let bytes = serde_json::to_vec(&result).expect("serializes");
            json!({
                "threads": count,
                "sha256": format!("{:x}", Sha256::digest(&bytes)),
            })
        })
        .collect();

    let mut report = json!({
        "schema_version": "mantra.conventional-trust-region-population/v1alpha1",
        "issue": 413,
        "box_half_width": WIDE,
        "at_declared_bound_within": mantra_fit::AT_DECLARED_BOUND_WITHIN,
        "gradient_tolerance": cohorts::config().gradient_tolerance,
        "cases": rows,
        "binding_side": binding,
        "thread_invariance": threads,
    });
    evidence_provenance::stamp(&mut report, &root);
    let path = root.join(OUTPUT);
    std::fs::create_dir_all(path.parent().expect("a directory")).expect("creates the directory");
    let mut text = serde_json::to_string_pretty(&report).expect("serializes");
    text.push('\n');
    std::fs::write(&path, text).expect("writes the report");
    eprintln!("wrote {}", path.display());
}
