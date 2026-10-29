//! Issue #315: the first-order Gaussian law of an occasion-level plan as a recovery stage ahead of
//! the occasion fit, against that fit alone, on the five kernels of issue #100's occasion recovery
//! (Michaelis-Menten, zero-order elimination, `mammillary_linear`, `matrix_exponential`, transit).
//!
//! Each kernel's data (36 subjects, three doses, an independent occasion at every dose, `pi^2 =
//! 0.09`) come from `tests/support/occasion_kernel_recovery.rs`, which simulates them by its own RK4
//! integrator, so the committed numbers there and here are on identical data. Two starts per kernel
//! (every structural parameter 1.3x and 2.5x its true value, `pi^2 = 0.2`, the residual SD twice
//! the truth), two arms per start, one `mantra_fit::pipeline::run_pipeline` request each:
//!
//! - `direct`: `rtr` on the occasion plan (`rtr[occasion; warm_start_with_predictor]`);
//! - `staged`: `full-fisher-rao-trust-region` on `FirstOrderGaussianContinuous`, continuing from
//!   a finite seed, then the same `rtr` stage from what the estimate transfer writes;
//! - `staged_declared_pi`: the same, with the transfer restricted (`only`) to the fixed effects,
//!   the residual SD and Omega, so Pi starts the `rtr` stage at its declared value: a first-order
//!   stage that takes `pi^2` to its boundary hands the Laplace stage a variance it cannot leave on
//!   its log-Cholesky chart (the gradient vanishes with the variance).
//!
//! Writes `validation/occasion_first_order/reports/pipeline_kernels.json` (or `--output PATH`),
//! stamped with the revision (issue #279); `validation/scripts/render_occasion_first_order.py`
//! renders the README's table from it. Release build; a few minutes.

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;
#[path = "../tests/support/occasion_kernel_recovery.rs"]
mod fixture;

use fixture::{policy, population, Kernel, Mode, OMEGA_VAR, PI_VAR, SEED, SUBJECTS};
use mantra_fit::pipeline::{
    run_pipeline, ContinuationPolicy, PipelineRequest, PipelineResult, StageFailurePolicy,
    StageOutcome, StageRequest, FIT_PIPELINE_REQUEST_SCHEMA,
};
use mantra_fit::{FitConfig, OptimizerKind, PopulationObjective};
use mantra_information::FirstOrderInformationVariant;
use mantra_model::{ModelPackage, ScientificModel};
use serde_json::{json, Value};
use std::path::Path;

const STARTS: [(&str, f64); 2] = [("near", 1.3), ("far", 2.5)];

fn stage(id: &str, from: Option<&str>, recovery: bool) -> StageRequest {
    let config = if recovery {
        FitConfig {
            max_iterations: 200,
            population_objective: PopulationObjective::FirstOrderGaussianContinuous {
                information: FirstOrderInformationVariant::Full,
            },
            ..FitConfig::default()
        }
    } else {
        // The occasion fit of issue #100's recovery (`fixture::fit_occasion`).
        FitConfig {
            max_iterations: 400,
            gradient_tolerance: 1e-3,
            ..FitConfig::default()
        }
    };
    StageRequest {
        id: id.into(),
        optimizer: if recovery {
            OptimizerKind::FullFisherRaoTrustRegion
        } else {
            OptimizerKind::Rtr
        },
        config,
        from: from.map(String::from),
        on_failure: StageFailurePolicy::Stop,
        continuation: ContinuationPolicy::AllowFiniteSeed,
        transfer: Default::default(),
        latent_seed: Default::default(),
        latent_structure: Default::default(),
    }
}

/// The transfer that leaves Pi at its declaration: every parameter and Omega's cells by id.
fn without_pi(package: &ModelPackage) -> mantra_model::estimate_transfer::EstimateTransferRequest {
    let science = &package.scientific_model;
    let mut only: std::collections::BTreeSet<String> =
        science.parameters.iter().map(|p| p.id.0.clone()).collect();
    for block in science.random_effects.iter().filter(|b| b.id.0 == "IIV") {
        for (i, a) in block.effects.iter().enumerate() {
            for b in &block.effects[..=i] {
                only.insert(format!("omega({},{})", a.0, b.0));
            }
        }
    }
    mantra_model::estimate_transfer::EstimateTransferRequest {
        only: Some(only),
        ..Default::default()
    }
}

fn variance(model: &ScientificModel, block: &str) -> f64 {
    fixture::variance(model, block)
}

fn stage_summary(result: &PipelineResult, id: &str, kernel: Kernel) -> Value {
    let entry = result.stages.iter().find(|s| s.stage_id == id).unwrap();
    match &entry.outcome {
        StageOutcome::Ran { result } => {
            let header = &result.header;
            json!({
                "objective_name": header.objective_name,
                "optimizer": header.optimizer,
                "converged": header.converged,
                "terminal_reason": header.terminal_reason,
                "objective": header.standing.objective,
                "iterations": header.cost.iterations,
                "objective_evaluations": header.cost.objective_evaluations,
                "gradient_evaluations": header.cost.gradient_evaluations,
                "wall_seconds": header.cost.wall_seconds,
                "parameters": kernel.truth().iter().map(|(id, _)| {
                    json!({"id": id, "value": fixture::parameter(&header.model, id)})
                }).collect::<Vec<_>>(),
                "sigma": fixture::parameter(&header.model, "SIGMA"),
                "omega": variance(&header.model, "IIV"),
                "pi": variance(&header.model, "IOV"),
            })
        }
        StageOutcome::Failed { message, .. } => json!({"failed": message}),
        StageOutcome::NotRun { reason } => json!({"not_run": reason}),
    }
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = std::env::args()
        .skip_while(|a| a != "--output")
        .nth(1)
        .map(Into::into)
        .unwrap_or_else(|| {
            root.join("validation/occasion_first_order/reports/pipeline_kernels.json")
        });
    let mut report = json!({
        "schema": "mantra.validation.occasion-first-order-pipeline/v1",
        "subjects": SUBJECTS,
        "truth": {"omega": OMEGA_VAR, "pi": PI_VAR},
    });
    evidence_provenance::stamp(&mut report, &root);
    let policy = policy();
    let mut cases = Vec::new();
    for kernel in Kernel::ALL {
        let data = population(kernel, SEED, SUBJECTS);
        for (start_name, factor) in STARTS {
            eprintln!("{} {start_name}", kernel.label());
            let start: Vec<(&str, f64)> = kernel
                .truth()
                .iter()
                .map(|(id, v)| (*id, v * factor))
                .collect();
            let document = kernel.model(&start, 0.2, 2.0 * kernel.sigma(), Mode::Occasion);
            let package: ModelPackage =
                mantra_model::load_model_package(&serde_json::to_vec(&document).unwrap())
                    .unwrap()
                    .package;
            let compile = |p: &ModelPackage| p.compile();
            let run = |stages: Vec<StageRequest>| {
                run_pipeline(
                    &package,
                    &data,
                    &policy,
                    &PipelineRequest {
                        schema_version: FIT_PIPELINE_REQUEST_SCHEMA.into(),
                        stages,
                    },
                    &compile,
                )
                .unwrap()
            };
            let direct = run(vec![stage("laplace", None, false)]);
            let staged = run(vec![
                stage("fo", None, true),
                stage("laplace", Some("fo"), false),
            ]);
            let mut declared_pi = stage("laplace", Some("fo"), false);
            declared_pi.transfer = without_pi(&package);
            let staged_declared_pi = run(vec![stage("fo", None, true), declared_pi]);
            cases.push(json!({
                "kernel": kernel.label(),
                "start": start_name,
                "start_factor": factor,
                "truth": kernel.truth().iter().map(|(id, v)| json!({"id": id, "value": v})).collect::<Vec<_>>(),
                "sigma_truth": kernel.sigma(),
                "direct": {
                    "authoritative": direct.authoritative_stage,
                    "laplace": stage_summary(&direct, "laplace", kernel),
                },
                "staged": {
                    "authoritative": staged.authoritative_stage,
                    "first_order": stage_summary(&staged, "fo", kernel),
                    "laplace": stage_summary(&staged, "laplace", kernel),
                },
                "staged_declared_pi": {
                    "authoritative": staged_declared_pi.authoritative_stage,
                    "laplace": stage_summary(&staged_declared_pi, "laplace", kernel),
                },
            }));
        }
    }
    report["cases"] = Value::Array(cases);
    std::fs::create_dir_all(Path::new(&output).parent().unwrap()).unwrap();
    std::fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    eprintln!("wrote {}", Path::new(&output).display());
}
