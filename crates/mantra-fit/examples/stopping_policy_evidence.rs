//! Issue #263: what each declared stopping and step-acceptance rule does to a fit.
//!
//! One fixture (`validation/basic`), one family of fits per rule: the rule is varied alone and the
//! outcome (converged, iterations, objective, the largest trust-region radius, the number of
//! rejected steps) is recorded beside the default policy's. Writes
//! `validation/stopping_policy/reports/stopping_policy.json`; `plot_stopping_policy.py` turns it
//! into the figure and the README tables. The default row of every group is the historical rule,
//! so each table also shows what a caller who declares nothing gets.

use std::fs;
use std::path::{Path, PathBuf};

use mantra_fit::IterationRejectionReason;
use mantra_fit::{
    fit_with_optimizer, FitConfig, FitResult, OptimizerKind, PlateauObjective, PlateauStepGate,
    StoppingPolicy,
};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The gradient tolerance is unreachable and the multiplier makes the plateau's gradient bound
/// vacuous, so a plateau is how these configs stop, or, where no step can pass the plateau test, the
/// stop at the objective's resolution that shares the same bound (issue #34). The tolerance is far below rounding because a
/// fit of this fixture does reach `5e-14`: since issue #280 it passes `1e-12`, which it never did
/// in 60 iterations before.
fn plateau_config(objective_tolerance: f64, stopping: StoppingPolicy) -> FitConfig {
    FitConfig {
        max_iterations: 60,
        gradient_tolerance: 1e-30,
        objective_tolerance,
        plateau_gradient_multiplier: 1e33,
        stopping,
        ..FitConfig::default()
    }
}

/// What ended a fit: when it did not converge, a collapsed radius, its iteration budget, or a
/// search that took no step before it; else the stop at the objective's resolution, the gradient
/// tolerance or the plateau.
fn ended_on(result: &FitResult, config: &FitConfig) -> &'static str {
    let last = result.iterations.last();
    if !result.converged {
        return match last.and_then(|entry| entry.rejection_reason) {
            Some(IterationRejectionReason::TrustRegionCollapsed) => "collapsed radius",
            _ if result.iterations.len() >= config.max_iterations => "budget",
            _ => "no step found",
        };
    }
    if result.stopped_at_noise_floor {
        "objective's resolution"
    } else if last.is_some_and(|entry| entry.gradient_norm < config.gradient_tolerance) {
        "gradient tolerance"
    } else {
        "plateau"
    }
}

fn row(label: &str, optimizer: &str, result: &FitResult, config: &FitConfig) -> Value {
    let radius = result
        .iterations
        .iter()
        .filter_map(|entry| entry.trust_region_radius)
        .fold(f64::NAN, f64::max);
    json!({
        "rule": label,
        "optimizer": optimizer,
        "converged": result.converged,
        "iterations": result.iterations.len(),
        "objective": result.objective,
        "largest_radius": if radius.is_nan() { Value::Null } else { json!(radius) },
        "rejected_steps": result.iterations.iter()
            .filter(|entry| entry.rejection_reason.is_some()).count(),
        "first_step": result.iterations.first().map(|entry| entry.step),
        "stopping_policy_recorded": result.stopping_policy.is_some(),
        "ended_on": ended_on(result, config),
    })
}

fn main() {
    let package = load_model_package(
        &fs::read(root().join("validation/basic/fixtures/simple_initial.model.json")).unwrap(),
    )
    .unwrap()
    .package;
    let document = mantra_data::load_event_document(
        &fs::read(root().join("validation/basic/fixtures/simple_population.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let plan = package.compile().unwrap();
    let policy = RuntimePolicy::default();
    let run = |optimizer: OptimizerKind, config: &FitConfig| {
        fit_with_optimizer(optimizer, &plan, &population, &policy, config).unwrap()
    };

    let mut groups = Vec::new();

    // Plateau form, per family, at a tolerance where absolute and relative differ.
    let mut rows = Vec::new();
    for (optimizer, name, tolerance) in [
        (OptimizerKind::Rtr, "rtr", 5e-2),
        (OptimizerKind::JointSimultaneous, "joint-simultaneous", 5e-2),
        (OptimizerKind::NaturalGradient, "natural-gradient", 1e-3),
        (OptimizerKind::Bfgs, "bfgs", 1e-3),
        (OptimizerKind::Rbfgs, "rbfgs", 1e-3),
    ] {
        for (label, form) in [
            ("historical", PlateauObjective::Historical),
            ("absolute", PlateauObjective::Absolute),
            ("relative", PlateauObjective::Relative),
        ] {
            let stopping = StoppingPolicy {
                plateau_objective: form,
                // No step gate to remove outside the trust-region fitters; removed there so the
                // objective test alone decides.
                plateau_step_gate: if optimizer == OptimizerKind::Rtr {
                    PlateauStepGate::Disabled
                } else {
                    PlateauStepGate::Historical
                },
                ..Default::default()
            };
            let config = plateau_config(tolerance, stopping);
            let result = run(optimizer, &config);
            rows.push(row(label, name, &result, &config));
        }
    }
    groups.push(json!({
        "name": "plateau_objective",
        "title": "Plateau objective form (plateau is the only stopping rule; rtr has its step gate removed)",
        "rows": rows,
    }));

    // Step gate on the trust-region fitter.
    let mut rows = Vec::new();
    for (label, gate) in [
        ("historical (1e-5)", PlateauStepGate::Historical),
        ("1e-1", PlateauStepGate::Below(1e-1)),
        ("none", PlateauStepGate::Disabled),
        ("0 (never)", PlateauStepGate::Below(0.0)),
    ] {
        let stopping = StoppingPolicy {
            plateau_step_gate: gate,
            ..Default::default()
        };
        let config = plateau_config(1e-3, stopping);
        rows.push(row(
            label,
            "rtr",
            &run(OptimizerKind::Rtr, &config),
            &config,
        ));
    }
    groups.push(json!({
        "name": "plateau_step_gate",
        "title": "Trust-region plateau step gate",
        "rows": rows,
    }));

    // Trust-region acceptance ratio and radius bounds, default stopping thresholds.
    let base = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };
    let mut rows = Vec::new();
    for (label, stopping) in [
        ("default", StoppingPolicy::default()),
        (
            "acceptance_ratio 0.2",
            StoppingPolicy {
                acceptance_ratio: Some(0.2),
                ..Default::default()
            },
        ),
        (
            "radius_max 0.5",
            StoppingPolicy {
                radius_max: Some(0.5),
                ..Default::default()
            },
        ),
        (
            "radius_max 10",
            StoppingPolicy {
                radius_max: Some(10.0),
                ..Default::default()
            },
        ),
    ] {
        let config = FitConfig {
            stopping,
            ..base.clone()
        };
        rows.push(row(
            label,
            "rtr",
            &run(OptimizerKind::Rtr, &config),
            &config,
        ));
    }
    groups.push(json!({
        "name": "trust_region",
        "title": "Trust-region acceptance ratio and radius bounds",
        "rows": rows,
    }));

    // Armijo constants, line-search optimizers, from an overshooting first step.
    let line_search = FitConfig {
        max_iterations: 60,
        initial_step: 100.0,
        ..FitConfig::default()
    };
    let mut rows = Vec::new();
    for (optimizer, name) in [
        (OptimizerKind::NaturalGradient, "natural-gradient"),
        (OptimizerKind::Bfgs, "bfgs"),
        (OptimizerKind::Rbfgs, "rbfgs"),
    ] {
        for (label, stopping) in [
            ("default", StoppingPolicy::default()),
            (
                "armijo_c1 0.9",
                StoppingPolicy {
                    armijo_c1: Some(0.9),
                    ..Default::default()
                },
            ),
            (
                "armijo_backtrack 0.9",
                StoppingPolicy {
                    armijo_backtrack: Some(0.9),
                    ..Default::default()
                },
            ),
            (
                "armijo_max_trials 1",
                StoppingPolicy {
                    armijo_max_trials: Some(1),
                    ..Default::default()
                },
            ),
        ] {
            let config = FitConfig {
                stopping,
                ..line_search.clone()
            };
            rows.push(row(label, name, &run(optimizer, &config), &config));
        }
    }
    groups.push(json!({
        "name": "armijo",
        "title": "Armijo line-search constants (initial step 100)",
        "rows": rows,
    }));

    let out = root().join("validation/stopping_policy/reports");
    fs::create_dir_all(&out).unwrap();
    let report = json!({ "issue": 263, "fixture": "validation/basic/fixtures/simple_initial.model.json", "groups": groups });
    fs::write(
        out.join("stopping_policy.json"),
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
}
