//! Production side of the optimizer-invariance study (issue #42).
//!
//! Three subcommands (`fixed-point`, `step-sweep`, `fit`), each printing one JSON document on stdout; the independent reference and every
//! comparison live in `validation/scripts/run_optimizer_invariance.py`, so the production code
//! here never judges itself.
//!
//! * `fixed-point MODEL EVENTS [--ridge R] [--fixed-effect-metric auto|eta-zero|conditional-gauss-newton]`
//!   — gradient, block metric and search direction of the production `NaturalGradient`, `Fisher`
//!   and RTR metric constructions at the model's own point (`fixed_point_direction_experimental`).
//!   Both accept `--held-request PATH` (a `mantra.held-parameter-request/v1alpha1` document).
//! * `step-sweep MODEL EVENTS [same flags]` — the trial model `x - 2^-k d` (k = 0..8) along each
//!   extracted direction, for the fixed-step retraction-order sweep on production models.
//! * `fit MODEL EVENTS --optimizer KIND [--ridge R] [--max-iterations N]` — the same fit the CLI
//!   runs, with `FitConfig::metric_ridge` exposed (the CLI has no such flag: the ridge is a research
//!   knob of this harness, not a user-facing option) and wall time recorded. A failed fit is
//!   reported as `{"error": ...}`, never dropped.
//!
//! Not part of `just validation`'s Rust tests; driven by `just optimizer-invariance`.

use std::time::Instant;

use mantra_data::{compile_events, load_event_document};
use mantra_fit::fixed_point::{
    fixed_point_direction_experimental, retracted_model_experimental, FixedPointMetric,
};
use mantra_fit::{fit_with_optimizer, FitConfig, FixedEffectMetric, OptimizerKind};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::json;

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args
        .first()
        .expect("subcommand: fixed-point | fit")
        .as_str();
    let package = load_model_package(&std::fs::read(&args[1]).unwrap())
        .unwrap()
        .package;
    let mut plan = package.compile().unwrap();
    if let Some(path) = flag(&args, "--held-request") {
        let request: HeldParameterRequest =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let held = resolve_held_parameters(&package.scientific_model, &request).unwrap();
        plan = plan.with_held_parameters(&held).unwrap();
    }
    let population = compile_events(
        &load_event_document(&std::fs::read(&args[2]).unwrap())
            .unwrap()
            .document
            .records,
    )
    .unwrap();
    let mut config = FitConfig::default();
    if let Some(ridge) = flag(&args, "--ridge") {
        config.metric_ridge = ridge.parse().expect("--ridge takes a float");
    }
    if let Some(n) = flag(&args, "--max-iterations") {
        config.max_iterations = n.parse().expect("--max-iterations takes an integer");
    }
    if let Some(m) = flag(&args, "--fixed-effect-metric") {
        config.fixed_effect_metric = match m.as_str() {
            "auto" => FixedEffectMetric::Auto,
            "eta-zero" => FixedEffectMetric::EtaZeroExpected,
            "conditional-gauss-newton" => FixedEffectMetric::ConditionalGaussNewton,
            other => panic!("unknown fixed-effect metric {other}"),
        };
    }
    let policy = RuntimePolicy::default();
    match command {
        "fixed-point" => {
            let mut out = serde_json::Map::new();
            for (name, kind) in [
                ("natural_gradient", FixedPointMetric::NaturalGradient),
                ("fisher", FixedPointMetric::Fisher),
                ("rtr_metric", FixedPointMetric::Rtr),
            ] {
                let value = match fixed_point_direction_experimental(
                    &plan,
                    &population,
                    &policy,
                    &config,
                    kind,
                ) {
                    Ok(report) => serde_json::to_value(report).unwrap(),
                    Err(e) => json!({ "error": e.to_string() }),
                };
                out.insert(name.into(), value);
            }
            println!("{}", serde_json::Value::Object(out));
        }
        "step-sweep" => {
            // Trial model after `x - alpha d` for alpha = 2^-k, k = 0..=8, per metric construction.
            let mut out = serde_json::Map::new();
            for (name, kind) in [
                ("natural_gradient", FixedPointMetric::NaturalGradient),
                ("fisher", FixedPointMetric::Fisher),
                ("rtr_metric", FixedPointMetric::Rtr),
            ] {
                let rows: Vec<_> = (0..=8)
                    .map(|k| {
                        let alpha = 0.5f64.powi(k);
                        match retracted_model_experimental(
                            &plan,
                            &population,
                            &policy,
                            &config,
                            kind,
                            alpha,
                        ) {
                            Ok(model) => json!({ "alpha": alpha, "model": model }),
                            Err(e) => json!({ "alpha": alpha, "error": e.to_string() }),
                        }
                    })
                    .collect();
                out.insert(name.into(), json!(rows));
            }
            println!("{}", serde_json::Value::Object(out));
        }
        "fit" => {
            let optimizer: OptimizerKind =
                serde_json::from_value(json!(
                    flag(&args, "--optimizer").expect("--optimizer required")
                ))
                .expect("unknown optimizer");
            let start = Instant::now();
            let result = fit_with_optimizer(optimizer, &plan, &population, &policy, &config);
            let wall_ms = start.elapsed().as_secs_f64() * 1e3;
            let value = match result {
                Ok(r) => json!({
                    "optimizer": r.optimizer,
                    "metric": r.metric,
                    "converged": r.converged,
                    "objective": r.objective,
                    "iterations": r.iterations,
                    "model": r.model,
                    "boundary_diagnostics": r.boundary_diagnostics,
                    "metric_ridge": config.metric_ridge,
                    "wall_ms": wall_ms,
                }),
                Err(e) => json!({ "error": e.to_string(), "wall_ms": wall_ms }),
            };
            println!("{value}");
        }
        other => panic!("unknown subcommand {other}"),
    }
}
