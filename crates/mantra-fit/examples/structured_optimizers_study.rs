//! Issue #314's on-demand study: every optimizer that fits a marginal objective, on each latent
//! structure's acceptance cohort, against `rtr`'s fit of the same cohort.
//!
//! For each structure (`tests/support/structured_cohorts.rs`) this fits `rtr`, every line-search
//! optimizer (through `fit_any` where the catalog lists the structure for it, through
//! `research_fit_any` where it does not) and every population search (polished by `rtr` over a box
//! of the fixed effects and the structure's own variance coordinate), from one start, and records
//! for each: whether the catalog lists it, whether it converged, its objective less `rtr`'s, the
//! largest difference of a chart coordinate from `rtr`'s, its iterations, the gradient norm it
//! stopped at and its wall time. `validation/scripts/render_structured_optimizers.py` renders the
//! page and fails unless the catalog is exactly the evidence.
//!
//!     cargo run --release -p mantra-fit --example structured_optimizers_study -- [ROOT] [--output PATH]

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

use mantra_fit::any_fit::{fit_any, research_fit_any, AnyFitResult, LatentStructureSettings};
use mantra_fit::global_search::{polished_probe_config, CoordinateBox, CoordinateRange};
use mantra_fit::OptimizerKind;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Instant;

const OUTPUT: &str = "validation/structured_optimizers/reports/structured_optimizers.json";

fn row(
    optimizer: OptimizerKind,
    listed: bool,
    result: Result<AnyFitResult, mantra_types::MantraError>,
    reference: Option<&AnyFitResult>,
    seconds: f64,
) -> Value {
    let result = match result {
        Ok(result) => result,
        Err(error) => {
            return json!({
                "optimizer": optimizer.name(),
                "listed": listed,
                "converged": false,
                "error": error.to_string(),
                "wall_seconds": seconds,
            })
        }
    };
    let (gap, largest, coordinate) = match reference {
        Some(reference) => {
            let ours = cohorts::chart_estimates(result.model());
            let theirs = cohorts::chart_estimates(reference.model());
            let (largest, coordinate) = ours
                .iter()
                .zip(&theirs)
                .map(|((name, a), (_, b))| ((a - b).abs(), name.clone()))
                .fold((0.0_f64, String::new()), |best, next| {
                    if next.0 > best.0 {
                        next
                    } else {
                        best
                    }
                });
            (
                result.objective() - reference.objective(),
                largest,
                coordinate,
            )
        }
        None => (0.0, 0.0, String::new()),
    };
    json!({
        "optimizer": optimizer.name(),
        "listed": listed,
        "converged": result.converged(),
        "objective": result.objective(),
        "objective_gap": gap,
        "largest_chart_difference": largest,
        "largest_chart_coordinate": coordinate,
        "iterations": result.iterations().len(),
        "final_gradient_norm": result.iterations().last().map_or(f64::NAN, |it| it.gradient_norm),
        "wall_seconds": seconds,
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut root = PathBuf::from(".");
    let mut output = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--output" => output = args.next().map(PathBuf::from),
            other => root = PathBuf::from(other),
        }
    }
    let output = output.unwrap_or_else(|| root.join(OUTPUT));
    let mut report = json!({
        "issue": 314,
        "max_iterations": cohorts::config().max_iterations,
        "objective_agreement": cohorts::OBJECTIVE_AGREEMENT,
        "threads": rayon_threads(),
    });
    evidence_provenance::stamp(&mut report, &root);
    let settings = LatentStructureSettings::default();
    let policy = cohorts::policy();
    let config = cohorts::config();
    let mut cases = Vec::new();
    for case in cohorts::cases() {
        let structure = mantra_engine::latent_structure(&case.plan, "study").unwrap();
        let start = Instant::now();
        let reference = fit_any(
            OptimizerKind::Rtr,
            &case.plan,
            &case.population,
            &policy,
            &config,
            &settings,
        );
        let seconds = start.elapsed().as_secs_f64();
        let reference = reference.expect("rtr fits every acceptance cohort");
        let mut rows = vec![row(
            OptimizerKind::Rtr,
            true,
            Ok(reference.clone()),
            None,
            seconds,
        )];
        for optimizer in OptimizerKind::ALL.into_iter().filter(|kind| {
            kind.fits_marginal_objective()
                && *kind != OptimizerKind::Rtr
                && *kind != OptimizerKind::JointSimultaneous
        }) {
            let listed = optimizer.spec().latent_structures.contains(&structure);
            let start = Instant::now();
            let result = if optimizer.is_population_search() {
                let mut config = polished_probe_config(optimizer, &case.plan, &config);
                config
                    .global_search
                    .as_deref_mut()
                    .unwrap()
                    .coordinates
                    .push(CoordinateBox {
                        label: case.variance.into(),
                        range: CoordinateRange::Offset([-0.5, 0.5]),
                        scale: None,
                    });
                fit_any(
                    optimizer,
                    &case.plan,
                    &case.population,
                    &policy,
                    &config,
                    &settings,
                )
            } else if listed {
                fit_any(
                    optimizer,
                    &case.plan,
                    &case.population,
                    &policy,
                    &config,
                    &settings,
                )
            } else {
                research_fit_any(
                    optimizer,
                    &case.plan,
                    &case.population,
                    &policy,
                    &config,
                    &settings,
                )
            };
            let seconds = start.elapsed().as_secs_f64();
            eprintln!("{} {}: {seconds:.1}s", case.name, optimizer.name());
            rows.push(row(optimizer, listed, result, Some(&reference), seconds));
        }
        cases.push(json!({"structure": structure, "rows": rows}));
    }
    report["cases"] = json!(cases);
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    std::fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    eprintln!("wrote {}", output.display());
}

fn rayon_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}
