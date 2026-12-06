//! `mantra aggregate` (issue #207, `docs/aggregate-integration.md`; research): an arm's reported
//! means scored through the individual model, integrated over a declared population law of
//! covariates and the model's random effects. `check` resolves the inputs, `moments` reports
//! each arm's integrated moments, `evaluate` the objective and its gradient, `fit` estimates,
//! and `simulate` writes the summaries the arms would have reported.

use super::{read_json, Ctx, RuntimePolicyArgs};
use anyhow::{bail, Result};
use clap::{Args, Subcommand};
use mantra_api::aggregation::{
    self, fit, objective::Problem, population, report, request::AggregationRequest,
    request::PopulationDescription, simulate,
};
use mantra_api::model;
use schemars::JsonSchema;
use serde::Serialize;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;

pub const CHECK_REPORT_SCHEMA: &str = "mantra.aggregation-check/v1alpha1";

/// What every leaf reads.
#[derive(Debug, Args)]
pub struct Inputs {
    #[command(flatten)]
    runtime: RuntimePolicyArgs,
    /// The individual-level model package.
    model: PathBuf,
    /// The events: each arm a subject with `aggregate_observation` records and a declared sample
    /// size, each individual a subject with ordinary observations.
    events: PathBuf,
    /// The `mantra.population-description/v1alpha1`: each arm's covariate law.
    #[arg(long)]
    population: PathBuf,
    /// The `mantra.aggregation-request/v1alpha1`: the method, its budget and the rules.
    #[arg(long)]
    request: PathBuf,
    #[arg(long)]
    output: Option<PathBuf>,
}

// Each leaf carries the runtime-policy flags; clap builds the command once per process.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Subcommand)]
pub enum AggregateCommand {
    /// Resolve the model, events, population description and request against each other and
    /// report what an evaluation would integrate: arms, individuals, coordinates and the
    /// individuals each arm's rule evaluates. Every refusal is by name.
    Check {
        #[command(flatten)]
        inputs: Inputs,
    },
    /// Each arm's integrated moments at the package's values
    /// (`mantra.aggregation-moments/v1alpha1`): the mean and covariance of one of its
    /// individuals' records, by the request's method, with the audit's integration errors
    /// where the request asks for them. Under a group tier they are conditional on the shared
    /// effects at zero.
    Moments {
        #[command(flatten)]
        inputs: Inputs,
    },
    /// `AggregateMomentGaussianNestedQuadrature` and its gradient at the package's values
    /// (`mantra.aggregation-evaluation/v1alpha1`). An approximate marginal likelihood: a
    /// central-limit law of each arm's means and quadrature over shared and individual effects.
    Evaluate {
        #[command(flatten)]
        inputs: Inputs,
    },
    /// Minimize the objective from the package's values
    /// (`mantra.aggregation-fit/v1alpha1`). The covariance is the inverse observed Hessian of
    /// this named objective, never qualified.
    Fit {
        #[command(flatten)]
        inputs: Inputs,
    },
    /// Write the events with every arm's means and every individual's observations simulated
    /// at the package's values: each arm's individuals drawn from its law, observed with
    /// residual error and averaged.
    Simulate {
        #[command(flatten)]
        inputs: Inputs,
        #[arg(long, default_value_t = 0)]
        replicate: usize,
    },
}

impl AggregateCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Check { .. } => "aggregate-check",
            Self::Moments { .. } => "aggregate-moments",
            Self::Evaluate { .. } => "aggregate-evaluate",
            Self::Fit { .. } => "aggregate-fit",
            Self::Simulate { .. } => "aggregate-simulate",
        }
    }
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct CheckedArm {
    pub subject: String,
    pub n: f64,
    pub records: usize,
    /// The components of its law: cells, mixture components or empirical rows.
    pub components: usize,
    /// Covariates the law varies continuously.
    pub continuous_covariates: Vec<String>,
    /// Individuals the method evaluates for it. Never a sample size.
    pub particles: usize,
    /// Its group labels, by tier.
    pub path: Vec<String>,
}

#[derive(Debug, Serialize, JsonSchema)]
pub struct CheckReport {
    pub schema_version: String,
    pub objective: String,
    pub method: String,
    pub coordinates: Vec<String>,
    pub tiers: Vec<String>,
    pub arms: Vec<CheckedArm>,
    pub individuals: Vec<String>,
}

struct Resolved {
    plan: model::ExecutableModelPlan,
    data: population::Data,
    request: AggregationRequest,
    policy: model::RuntimePolicy,
}

fn resolve(
    ctx: &Ctx<'_>,
    inputs: &Inputs,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<Resolved> {
    let policy = inputs.runtime.policy(
        generic_ode_solver,
        model::DEFAULT_MAX_QUADRATURE_POINTS_PER_SUBJECT,
    )?;
    let request: AggregationRequest = read_json(&inputs.request)?;
    let description: PopulationDescription = read_json(&inputs.population)?;
    let (package, events) = ctx.load(&inputs.model, &inputs.events)?;
    let plan = ctx.compile_checked(&package, &events)?;
    let data = population::resolve(&plan, &events, &description, &request)
        .map_err(anyhow::Error::msg)?;
    Ok(Resolved {
        plan,
        data,
        request,
        policy,
    })
}

pub(crate) fn run(
    ctx: &Ctx<'_>,
    action: AggregateCommand,
    generic_ode_solver: model::GenericOdeSolverPolicy,
) -> Result<super::Exit> {
    let (inputs, replicate) = match &action {
        AggregateCommand::Check { inputs }
        | AggregateCommand::Moments { inputs }
        | AggregateCommand::Evaluate { inputs }
        | AggregateCommand::Fit { inputs } => (inputs, 0),
        AggregateCommand::Simulate { inputs, replicate } => (inputs, *replicate),
    };
    let resolved = resolve(ctx, inputs, generic_ode_solver)?;
    let output = inputs.output.as_deref();
    if let AggregateCommand::Simulate { .. } = &action {
        let simulated = {
            let _phase = ctx.progress.phase("simulate summaries");
            simulate::simulate(
                &resolved.plan,
                &resolved.data,
                &resolved.policy,
                resolved.request.seed,
                replicate,
            )
            .map_err(anyhow::Error::msg)?
        };
        let mut document: Value = serde_json::from_slice(&fs::read(&inputs.events)?)?;
        let Some(records) = document.get_mut("records").and_then(Value::as_array_mut) else {
            bail!("{} has no records", inputs.events.display());
        };
        for value in &simulated {
            let record = records.iter_mut().find(|record| {
                record["subject"] == value.subject.as_str()
                    && record["source_row"] == value.source_row
            });
            let Some(record) = record else {
                bail!(
                    "no record of subject '{}' at source row {}",
                    value.subject,
                    value.source_row
                );
            };
            record["value"] = serde_json::json!(value.value);
        }
        ctx.write_json(&document, output)?;
        return Ok(super::Exit::Success);
    }
    let problem = Problem::new(
        &resolved.plan,
        &resolved.data,
        &resolved.request,
        &resolved.policy,
        0,
        1,
    )
    .map_err(anyhow::Error::msg)?;
    let start = problem.start().map_err(anyhow::Error::msg)?;
    match action {
        AggregateCommand::Check { .. } => {
            let report = CheckReport {
                schema_version: CHECK_REPORT_SCHEMA.into(),
                objective: aggregation::OBJECTIVE_NAME.into(),
                method: resolved.request.method.name().into(),
                coordinates: problem.layout.names.clone(),
                tiers: resolved
                    .plan
                    .group_chain
                    .iter()
                    .map(|tier| tier.covariate.0.clone())
                    .collect(),
                arms: resolved
                    .data
                    .arms
                    .iter()
                    .zip(&problem.rules.arms)
                    .map(|(arm, rule)| CheckedArm {
                        subject: arm.subject.clone(),
                        n: arm.n,
                        records: arm.records.len(),
                        components: arm.components.len(),
                        continuous_covariates: arm
                            .continuous()
                            .into_iter()
                            .map(|id| id.0)
                            .collect(),
                        particles: rule.iter().map(Vec::len).sum(),
                        path: arm.path.clone(),
                    })
                    .collect(),
                individuals: resolved
                    .data
                    .individuals
                    .iter()
                    .map(|individual| individual.subject.subject.0.clone())
                    .collect(),
            };
            ctx.write_json(&report, output)?;
        }
        AggregateCommand::Moments { .. } => {
            let _phase = ctx.progress.phase("integrated moments");
            let report = report::moments_report(&problem, &start).map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output)?;
        }
        AggregateCommand::Evaluate { .. } => {
            let _phase = ctx.progress.phase("aggregate objective");
            let report = report::evaluation_report(&problem, &start).map_err(anyhow::Error::msg)?;
            ctx.write_json(&report, output)?;
        }
        AggregateCommand::Fit { .. } => {
            let outcome = {
                let _phase = ctx.progress.phase("aggregate fit");
                fit::fit(&problem, &start).map_err(anyhow::Error::msg)?
            };
            if !outcome.report.converged {
                ctx.frontend.warning(&format!(
                    "mantra aggregate fit: not converged ({})",
                    outcome.report.stop
                ));
            }
            ctx.write_json(&outcome.report, output)?;
        }
        AggregateCommand::Simulate { .. } => unreachable!("handled above"),
    }
    Ok(super::Exit::Success)
}
