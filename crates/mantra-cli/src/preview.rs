//! `mantra job submit --dry-run` (issue #189): the request as it would be submitted, resolved
//! without running it, and no job directory.
//!
//! Nothing here resolves a fit a second time. The preview runs the `fit` arm itself with a
//! [`Sink`] in its context; the arm reads, compiles, resolves and checks exactly as it does
//! before a fit, and at the point where it would start fitting it hands what it resolved to the
//! sink and returns. What the arm refuses on the way is the preview's refusal, in the arm's own
//! words. Every other command is previewed from its parsed arguments, inputs and destination.

use crate::jobs_cli::PreparedSubmission;
use crate::{Cli, Frontend};
use anyhow::Result;
use clap::parser::ValueSource;
use clap::{CommandFactory, FromArgMatches};
use mantra_api::jobs::{
    FitPreview, JobResult, PreviewInput, PreviewSetting, PreviewStatus, RequestPreview,
    REQUEST_PREVIEW_SCHEMA,
};
use mantra_api::{bundle, data, fit, model};
use std::cell::RefCell;
use std::path::Path;

/// Where a command arm leaves what it resolved when it is previewed instead of run.
#[derive(Default)]
pub(crate) struct Sink {
    fit: RefCell<Option<FitPreview>>,
}

/// What the `fit` arm has resolved at the point it would start fitting.
pub(crate) struct ResolvedFit<'a, H: serde::Serialize> {
    pub structure: mantra_api::engine::LatentStructure,
    pub optimizer: fit::OptimizerKind,
    pub config: &'a fit::FitConfig,
    pub latent_settings: &'a fit::LatentStructureSettings,
    pub held: Option<&'a H>,
    pub uncertainty: String,
}

impl Sink {
    pub(crate) fn fit<H: serde::Serialize>(&self, resolved: ResolvedFit<'_, H>) -> Result<()> {
        let config = resolved.config;
        let objective = config.population_objective.declared_name(config);
        *self.fit.borrow_mut() = Some(FitPreview {
            latent_structure: resolved.structure.name().to_string(),
            objective,
            optimizer: resolved.optimizer.name().to_string(),
            max_iterations: config.max_iterations as u64,
            held: resolved.held.map(serde_json::to_value).transpose()?,
            population_prior: config
                .population_prior
                .as_ref()
                .map(serde_json::to_value)
                .transpose()?,
            uncertainty: resolved.uncertainty,
            configuration: serde_json::to_value(config)?,
            latent_settings: serde_json::to_value(resolved.latent_settings)?,
        });
        Ok(())
    }
}

/// A frontend that keeps what a previewed command says, and prints nothing.
#[derive(Default)]
struct Notices(RefCell<Vec<String>>);

struct Quiet<'a> {
    inner: &'a dyn Frontend,
    notices: &'a Notices,
}

impl Frontend for Quiet<'_> {
    fn stdout(&self, _: &str) {}
    fn warning(&self, message: &str) {
        self.notices.0.borrow_mut().push(message.to_string());
    }
    fn environment(&self) -> bundle::BundleEnvironment {
        self.inner.environment()
    }
}

fn one_line(error: &anyhow::Error) -> String {
    format!("{error:#}")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn input(role: &str, path: &Path) -> PreviewInput {
    let bytes = std::fs::read(path).ok();
    let (identity, detail) = match (role, &bytes) {
        ("model", Some(bytes)) => match model::load_model_package(bytes) {
            Ok(loaded) => (
                loaded.package.semantic_hash().ok(),
                Some(format!("model {}", loaded.package.scientific_model.id.0)),
            ),
            Err(_) => (None, None),
        },
        ("events", Some(bytes)) => match data::load_event_document(bytes) {
            Ok(loaded) => {
                let population = data::compile_event_document(&loaded.document).ok();
                (
                    population
                        .as_ref()
                        .and_then(|p| data::scenario_fingerprint(p).ok()),
                    Some(format!(
                        "{} records{}",
                        loaded.document.records.len(),
                        population
                            .map(|p| format!(", {} subjects", p.subjects.len()))
                            .unwrap_or_default()
                    )),
                )
            }
            Err(_) => (None, None),
        },
        _ => (None, None),
    };
    PreviewInput {
        role: role.to_string(),
        path: path.display().to_string(),
        sha256: bytes.as_deref().map(bundle::compute_sha256),
        identity,
        detail,
    }
}

/// What a `mantra fit` given as words would fit, and under which policy. Nothing is fitted.
#[cfg(feature = "model-text")]
pub(crate) fn of_fit(
    words: &[String],
    frontend: &dyn Frontend,
) -> Result<(FitPreview, Option<model::RuntimePolicy>)> {
    let cli = <Cli as clap::Parser>::try_parse_from(words)
        .map_err(|error| anyhow::anyhow!("{}", error.to_string().trim_end()))?;
    let policy = crate::runtime_policy_of(&cli)?;
    let notices = Notices::default();
    let quiet = Quiet {
        inner: frontend,
        notices: &notices,
    };
    let sink = Sink::default();
    crate::run(cli, &quiet, &crate::progress::Reporter::off(), Some(&sink))?;
    let fit = sink.fit.into_inner();
    let fit = fit.ok_or_else(|| anyhow::anyhow!("the command fits nothing"))?;
    Ok((fit, policy))
}

/// The preview of a submission that passed the submitter's own checks.
pub fn request_preview(
    prepared: &PreparedSubmission,
    jobs_root: &Path,
    cwd: &Path,
    frontend: &dyn Frontend,
) -> Result<RequestPreview> {
    let matches = Cli::command()
        .try_get_matches_from(&prepared.argv)
        .map_err(|error| anyhow::anyhow!("{}", error.to_string().trim_end()))?;
    let (name, sub) = matches
        .subcommand()
        .ok_or_else(|| anyhow::anyhow!("a job needs a mantra subcommand to run"))?;
    // Built, so that each command has the global flags too (the solvers, the tolerances, the device).
    let mut root = Cli::command();
    root.build();
    let command = root
        .find_subcommand(name)
        .ok_or_else(|| anyhow::anyhow!("`{name}` is not a mantra subcommand"))?;
    let mut settings = Vec::new();
    let mut inputs = Vec::new();
    for argument in command.get_arguments() {
        let id = argument.get_id().as_str();
        if argument.is_hide_set() || matches!(id, "help" | "version") {
            continue;
        }
        let value: Vec<String> = sub
            .try_get_raw(id)
            .ok()
            .flatten()
            .map(|values| {
                values
                    .map(|v| v.to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let given = sub.value_source(id) == Some(ValueSource::CommandLine);
        let flag = match argument.get_long() {
            Some(long) => format!("--{long}"),
            None => format!("<{}>", id.to_uppercase()),
        };
        // An existing file a given argument names is an input, by digest; the result is not.
        if given && !matches!(id, "bundle" | "output") {
            for value in &value {
                let path = Path::new(value);
                if path.is_file() {
                    inputs.push(input(
                        if argument.get_long().is_some() {
                            &flag
                        } else {
                            id
                        },
                        path,
                    ));
                }
            }
        }
        settings.push(PreviewSetting {
            flag,
            value,
            default: !given,
        });
    }
    let mut refusals = Vec::new();
    let cli = Cli::from_arg_matches(&matches)
        .map_err(|error| anyhow::anyhow!("{}", error.to_string().trim_end()))?;
    let runtime_policy = match crate::runtime_policy_of(&cli) {
        Ok(policy) => policy.map(|p| serde_json::to_value(&p)).transpose()?,
        Err(error) => {
            refusals.push(one_line(&error));
            None
        }
    };
    let result_path = prepared.result.path();
    let result_exists = Path::new(&result_path).exists();
    let overwrite = sub
        .try_get_one::<bool>("overwrite")
        .ok()
        .flatten()
        .copied()
        .unwrap_or(false);
    if result_exists && !overwrite {
        refusals.push(format!(
            "{result_path} exists: the result is not written over it{}",
            if matches!(prepared.result, JobResult::Bundle { .. }) {
                " without --overwrite"
            } else {
                ""
            }
        ));
    }
    let notices = Notices::default();
    // The command makes the result's missing directories itself; an existing file in their
    // place is what it cannot get past.
    if let Some(parent) = Path::new(&result_path).parent() {
        match parent.ancestors().find(|a| a.exists()) {
            Some(existing) if !existing.is_dir() => refusals.push(format!(
                "{} is a file, not a directory: the result at {result_path} cannot be written",
                existing.display()
            )),
            Some(existing) if existing != parent => notices.0.borrow_mut().push(format!(
                "{} does not exist yet; the command makes it",
                parent.display()
            )),
            _ => {}
        }
    }
    let mut fit = None;
    let checked = if name == "fit" {
        let sink = Sink::default();
        let quiet = Quiet {
            inner: frontend,
            notices: &notices,
        };
        let reporter = crate::progress::Reporter::off();
        if let Err(error) = crate::run(cli, &quiet, &reporter, Some(&sink)) {
            refusals.push(one_line(&error));
        }
        fit = sink.fit.into_inner();
        "everything the fit reads, compiles, resolves and checks before its first evaluation"
    } else {
        "the arguments, the inputs and the destination; what the command itself refuses is found when it runs"
    };
    Ok(RequestPreview {
        schema_version: REQUEST_PREVIEW_SCHEMA.to_string(),
        command: name.to_string(),
        argv: prepared.argv.clone(),
        cwd: cwd.display().to_string(),
        status: if refusals.is_empty() {
            PreviewStatus::Ready
        } else {
            PreviewStatus::Refused
        },
        refusals,
        checked: checked.to_string(),
        inputs,
        settings,
        runtime_policy,
        fit,
        expected_artifact: match &prepared.result {
            JobResult::Bundle { .. } => format!(
                "a run bundle ({}), written atomically and hash-verified",
                bundle::RUN_BUNDLE_SCHEMA
            ),
            JobResult::Output { .. } => format!("the `{name}` result as one JSON file"),
            JobResult::RunRecord { .. } => "a run record in the project's store".to_string(),
        },
        result: prepared.result.clone(),
        result_exists,
        jobs_root: jobs_root.display().to_string(),
        notices: notices.0.into_inner(),
    })
}
