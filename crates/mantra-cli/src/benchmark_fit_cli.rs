//! `mantra benchmark-fit` (issue #86, `docs/benchmark-fit.md`): a short strong-scaling probe of a
//! declared population fit. The model package, the events, the benchmark request and the runtime
//! policy stay separate; only `num_threads` differs between arms.

use super::{apply_held_request, load_events, read_json, Ctx, Exit, RuntimePolicyArgs};
use anyhow::{bail, Context, Result};
use mantra_api::benchmark;
use mantra_api::data;
use mantra_api::engine;
use mantra_api::model;
use std::fs;
use std::path::Path;

#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    ctx: &Ctx<'_>,
    runtime: &RuntimePolicyArgs,
    generic_ode_solver: model::GenericOdeSolverPolicy,
    source: &Path,
    events: &Path,
    request_path: &Path,
    held_request: Option<&Path>,
    start_package: Option<&Path>,
    output: Option<&Path>,
) -> Result<Exit> {
    if runtime.threads.is_some() {
        bail!(
            "mantra benchmark-fit varies the thread count itself: give the counts as the \
             request's `threads`, not as --threads"
        );
    }
    let request: benchmark::FitBenchmarkRequest = read_json(request_path)?;
    request.validate().map_err(anyhow::Error::msg)?;
    let request_digest = request.digest().map_err(anyhow::Error::msg)?;

    let started = std::time::Instant::now();
    let (package, population) = ctx.load(source, events)?;
    let events_document = load_events(events)?.document;
    let plan = ctx.compile_checked(&package, &population)?;
    let (plan, _) = apply_held_request(plan, &package, held_request)?;
    let structure =
        engine::latent_structure(&plan, "mantra benchmark-fit").map_err(anyhow::Error::msg)?;
    let policy = runtime.policy(
        generic_ode_solver,
        model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
    )?;
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let digests = benchmark::Digests {
        model: package.semantic_hash().map_err(anyhow::Error::msg)?,
        events: data::semantic_fingerprint(&events_document).map_err(anyhow::Error::msg)?,
        request: request_digest,
    };

    let report = match &request.data {
        benchmark::DataSource::Actual => {
            let population = ctx.declared_exclusion(&plan, population, generic_ode_solver)?;
            let data = benchmark::DataRecord {
                mode: "actual".into(),
                subjects: population.subjects.len(),
                records: population.total_records,
                events_fingerprint: digests.events.clone(),
                synthetic: None,
            };
            let prepared = benchmark::Prepared {
                plan: &plan,
                population: &population,
                policy: &policy,
                digests: digests.clone(),
                data,
                preflight: None,
                preparation_seconds: started.elapsed().as_secs_f64(),
                available_parallelism: available,
                unusable_reason: None,
            };
            let _phase = ctx.progress.phase("benchmark");
            benchmark::run(&request, &prepared)
        }
        benchmark::DataSource::Synthetic(spec) => {
            if start_package.is_some() && !matches!(spec.start, benchmark::StartSpec::Package) {
                bail!("--start-package is read only by a synthetic request whose start.source is package");
            }
            let start_plan = match start_package {
                Some(path) => {
                    let bytes =
                        fs::read(path).with_context(|| format!("read {}", path.display()))?;
                    let start = model::load_model_package(&bytes)
                        .map_err(anyhow::Error::msg)?
                        .package;
                    let compiled = ctx.compile_checked(&start, &population)?;
                    Some(apply_held_request(compiled, &start, held_request)?.0)
                }
                None => None,
            };
            let objective = benchmark::objective_name(&request.fit.config);
            let supported = request.fit.config.marginal_approximation.is_default()
                && request.fit.config.population_prior.is_none();
            let _phase = ctx.progress.phase("benchmark-prepare");
            let prepared = benchmark::prepare_synthetic(benchmark::SyntheticSource {
                request: &request,
                spec,
                template: &events_document,
                truth_plan: &plan,
                start_package_plan: start_plan.as_ref(),
                policy: &policy,
                structure,
                objective: &objective,
                objective_supported: supported,
            });
            match prepared {
                Err(refused) => benchmark::refused_report(
                    digests,
                    available,
                    refused.refusals,
                    refused.data,
                    refused.preflight,
                    started.elapsed().as_secs_f64(),
                ),
                Ok(prepared) => {
                    drop(_phase);
                    let _phase = ctx.progress.phase("benchmark");
                    let borrowed = benchmark::Prepared {
                        plan: &prepared.start_plan,
                        population: &prepared.population,
                        policy: &policy,
                        digests,
                        data: prepared.data.clone(),
                        preflight: prepared.preflight.clone(),
                        preparation_seconds: started.elapsed().as_secs_f64(),
                        available_parallelism: available,
                        unusable_reason: prepared.unusable_reason.clone(),
                    };
                    benchmark::run(&request, &borrowed)
                }
            }
        }
    };
    ctx.write_json(&report, output)?;
    if output.is_some() {
        // The report is in the file; stdout carries the table. Without `--output` stdout carries
        // the report itself and nothing else.
        ctx.frontend.stdout(&benchmark::render_table(&report));
    }
    if report.refusals.is_empty() {
        let failed = report
            .arms
            .iter()
            .filter(|arm| arm.status != benchmark::ArmStatus::Completed)
            .count();
        if failed > 0 {
            ctx.progress.failures("failed_benchmark_arms", failed);
        }
    }
    Ok(if report.usable() {
        Exit::Success
    } else {
        Exit::Failure
    })
}
