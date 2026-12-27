//! Runs one population reduction (issue #446, `docs/nlme-model-reduction.md`): traces the parent's
//! first-order law on the discovery templates, compiles and calibrates each declared limit, and
//! only then reads the held-out templates against each frozen child. A research driver of the
//! library call, run by `validation/scripts/nlme_model_reduction.py`; not a command.
//!
//! `cargo run -p mantra-qsp --example population_reduction -- JOB.json OUTPUT.json`

use std::collections::BTreeMap;
use std::error::Error;
use std::path::PathBuf;

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_qsp::reduction::population::{
    gate_population, population_laws, reduce_population, trace_population, PopulationGateReport,
    PopulationGates, PopulationLimit, PopulationReduction, PopulationReductionRequest,
    PopulationTrace, TemplateLaw, TemplateWeight,
};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    model: PathBuf,
    discovery: PathBuf,
    #[serde(default)]
    validation: Option<PathBuf>,
    request: PopulationReductionRequest,
    #[serde(default)]
    limits: BTreeMap<String, PopulationLimit>,
    #[serde(default)]
    gates: Option<PopulationGates>,
    threads: usize,
    /// The solver's relative and absolute tolerances.
    solver: [f64; 2],
}

#[derive(Serialize)]
struct LimitOutput {
    reduction: PopulationReduction,
    gates: Option<PopulationGateReport>,
    /// The frozen child's laws on the held-out templates, for a check outside this program.
    laws: Option<Vec<TemplateLaw>>,
}

#[derive(Serialize)]
struct Output {
    trace: PopulationTrace,
    discovery_laws: Vec<TemplateLaw>,
    validation_laws: Option<Vec<TemplateLaw>>,
    limits: BTreeMap<String, LimitOutput>,
}

fn events(path: &PathBuf) -> Result<SegmentedPopulation, Box<dyn Error>> {
    let loaded = load_event_document(&std::fs::read(path)?)?;
    Ok(compile_events(&loaded.document.records)?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let (Some(job), Some(output)) = (arguments.next(), arguments.next()) else {
        return Err("usage: population_reduction JOB.json OUTPUT.json".into());
    };
    let job: Job = serde_json::from_slice(&std::fs::read(job)?)?;
    let package = load_model_package(&std::fs::read(&job.model)?)?.package;
    let discovery = events(&job.discovery)?;
    let mut policy = RuntimePolicy {
        num_threads: Some(job.threads),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = job.solver[0];
    policy.generic_ode_solver.tolerances.atol = job.solver[1];
    let trace = trace_population(&package, &discovery, &job.request, &policy)?;
    // Every child is frozen before the held-out templates are opened.
    let reductions: BTreeMap<String, PopulationReduction> = job
        .limits
        .iter()
        .map(|(name, limit)| {
            let reduction =
                reduce_population(&package, &discovery, &job.request, &trace, limit, &policy)?;
            Ok((name.clone(), reduction))
        })
        .collect::<Result<_, mantra_types::MantraError>>()?;
    let validation = job.validation.as_ref().map(events).transpose()?;
    let held_out: Vec<TemplateWeight> = validation
        .iter()
        .flat_map(|population| &population.subjects)
        .map(|subject| TemplateWeight {
            subject: subject.subject.0.clone(),
            weight: 1.0,
        })
        .collect();
    let mut limits = BTreeMap::new();
    for (name, reduction) in reductions {
        let (mut gates, mut laws) = (None, None);
        if let (Some(child), Some(validation)) = (&reduction.child, &validation) {
            laws = Some(population_laws(
                child,
                None,
                &reduction.child_real_scales,
                validation,
                &held_out,
                &policy,
            )?);
            if let Some(declared) = &job.gates {
                gates = Some(gate_population(
                    &package, child, validation, declared, &policy,
                )?);
            }
        }
        limits.insert(
            name,
            LimitOutput {
                reduction,
                gates,
                laws,
            },
        );
    }
    let laws = |population: &SegmentedPopulation, templates: &[TemplateWeight]| {
        population_laws(
            &package,
            job.request.held.as_ref(),
            &job.request.real_scales,
            population,
            templates,
            &policy,
        )
    };
    let report = Output {
        discovery_laws: laws(&discovery, &job.request.discovery)?,
        validation_laws: validation
            .as_ref()
            .map(|population| laws(population, &held_out))
            .transpose()?,
        trace,
        limits,
    };
    std::fs::write(output, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
