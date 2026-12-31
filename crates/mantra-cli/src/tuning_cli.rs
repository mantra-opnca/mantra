//! `mantra project tune` (issue #176, `docs/tuning.md`): the command layer of a tuning sweep.
//! The library (`mantra-tuning`) plans, freezes, scores and selects; this module supplies what
//! only the command layer knows (how a command resolves its runtime policy and fit
//! configuration from its flags: `CliResolver`), runs the sweep's trials as project jobs and
//! records its report.

use super::{Cli, FitFlags};
use anyhow::{Context, Result};
use clap::{CommandFactory, Parser};
use mantra_api::fit;
use mantra_api::project::steps::{StepAnalysis, STEP_ANALYSIS_SCHEMA};
use mantra_api::tuning::AnalysisResolver;
use std::collections::BTreeSet;
use std::path::PathBuf;

/// The engine a sweep's analyses are resolved under: the one every submission records.
pub(crate) const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// The command layer's answers to what a sweep's plan asks, through the CLI's own parser.
pub(crate) struct CliResolver;

/// `mantra fit model.json events.json <arguments>`.
fn fit_argv(arguments: &[String]) -> Vec<String> {
    let mut argv = vec![
        "mantra".to_string(),
        "fit".into(),
        "model.json".into(),
        "events.json".into(),
    ];
    argv.extend(arguments.iter().cloned());
    argv
}

/// The ids of `mantra fit`'s arguments a stage request replaces: every flag `FitFlags` reads,
/// read from the parser's own groups so the list cannot drift from it. The quadrature guard
/// (`--max-quadrature-points`) is runtime policy and stays.
fn fit_flag_ids() -> BTreeSet<String> {
    use clap::Args;
    let mut ids: BTreeSet<String> = [
        "max_iterations",
        "optimizer",
        "population_objective",
        "first_order_information",
        "prior_moment_nodes",
        "fixed_effect_metric",
        "latent_coordinates",
        "inner_treatment",
        "inexact_inner_max_iterations",
        "occasion_metric",
        "logdet_finite_difference_step",
        "occasion_logdet",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    for group in [
        super::StoppingArgs::augment_args(clap::Command::new("stopping")),
        super::ConditionalHessianAuditArgs::augment_args(clap::Command::new("audit")),
        super::SaddleAuditArgs::augment_args(clap::Command::new("saddle")),
        super::MarginalApproximationArgs::augment_args(clap::Command::new("marginal")),
    ] {
        ids.extend(
            group
                .get_arguments()
                .map(|arg| arg.get_id().to_string())
                .filter(|id| id != "max_quadrature_points"),
        );
    }
    ids
}

impl AnalysisResolver for CliResolver {
    fn runtime_policy(
        &self,
        command: &str,
        arguments: &[String],
        roles: &[String],
    ) -> std::result::Result<Vec<u8>, String> {
        let analysis = StepAnalysis {
            schema_version: STEP_ANALYSIS_SCHEMA.into(),
            command: command.into(),
            arguments: arguments.to_vec(),
            requests: roles
                .iter()
                .map(|role| (role.clone(), format!("{role}.json")))
                .collect(),
        };
        super::project_cli::resolve_policy(&analysis, &|role| {
            Some(PathBuf::from(format!("{role}.json")))
        })
        .map_err(|e| format!("{e:#}"))
    }

    fn fit_stage_request(
        &self,
        arguments: &[String],
    ) -> std::result::Result<fit::pipeline::StageFitRequest, String> {
        let cli = Cli::try_parse_from(fit_argv(arguments)).map_err(|e| {
            format!(
                "the base analysis does not parse as `mantra fit`: {}",
                e.render()
            )
        })?;
        let flags = FitFlags::of(&cli.command).expect("parsed as fit");
        let (config, optimizer, latent_structure) =
            flags.resolve().map_err(|e| format!("{e:#}"))?;
        Ok(fit::pipeline::StageFitRequest {
            schema_version: fit::pipeline::FIT_STAGE_REQUEST_SCHEMA.into(),
            stage_id: "fit".into(),
            optimizer,
            config,
            latent_structure,
        })
    }

    fn without_fit_flags(&self, arguments: &[String]) -> std::result::Result<Vec<String>, String> {
        let ids = fit_flag_ids();
        let root = Cli::command();
        let fit = root
            .find_subcommand("fit")
            .expect("mantra has a fit subcommand");
        let replaced: Vec<&clap::Arg> = fit
            .get_arguments()
            .filter(|arg| ids.contains(arg.get_id().as_str()))
            .collect();
        let mut kept = Vec::new();
        let mut index = 0;
        while index < arguments.len() {
            let argument = &arguments[index];
            let (name, inline) = match argument.split_once('=') {
                Some((name, _)) => (name, true),
                None => (argument.as_str(), false),
            };
            let matched = name
                .strip_prefix("--")
                .and_then(|long| replaced.iter().find(|arg| arg.get_long() == Some(long)));
            match matched {
                Some(arg) => {
                    let takes_value = arg.get_action().takes_values();
                    index += if takes_value && !inline { 2 } else { 1 };
                }
                None => {
                    kept.push(argument.clone());
                    index += 1;
                }
            }
        }
        // What is left must still parse as a fit whose configuration flags are all defaults.
        let cli = Cli::try_parse_from(fit_argv(&kept)).map_err(|e| {
            format!(
                "the base analysis does not parse as `mantra fit`: {}",
                e.render()
            )
        })?;
        let default = FitFlags::of(&cli.command)
            .expect("parsed as fit")
            .is_default()
            .map_err(|e| format!("{e:#}"))?;
        if !default {
            return Err("a fit-configuration flag of the base analysis was not removed".into());
        }
        Ok(kept)
    }
}

/// `project tune --dry-run`: the plan, with nothing recorded and nothing run.
pub(crate) fn dry_run(
    store: &mantra_api::project::Store,
    request: &std::path::Path,
) -> Result<mantra_api::tuning::TuningPlan> {
    let loaded = mantra_api::tuning::load_request(request).map_err(anyhow::Error::msg)?;
    let context = mantra_api::tuning::BaseContext::read(store, &loaded, ENGINE_VERSION)
        .map_err(anyhow::Error::msg)?;
    mantra_api::tuning::plan(&loaded, &context, &CliResolver)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("plan the sweep {}", request.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    /// What `FitFlags` reads of a `fit` command line with `flag` added, `None` where it does not
    /// parse.
    fn read_with(flag: &[String]) -> Option<String> {
        let cli = Cli::try_parse_from(fit_argv(flag)).ok()?;
        Some(format!("{:?}", FitFlags::of(&cli.command)?))
    }

    /// Every flag of `mantra fit` is given alone, and those `FitFlags` reads differently for it are
    /// the ones a stage request replaces: a flag added to the one and not the other fails here.
    #[test]
    fn the_replaced_flags_are_exactly_those_the_fit_flags_read() {
        let plain = read_with(&[]).unwrap();
        let ids = fit_flag_ids();
        let root = Cli::command();
        let fit = root.find_subcommand("fit").unwrap();
        let mut read = BTreeSet::new();
        let mut tried = 0;
        for argument in fit.get_arguments() {
            let Some(long) = argument.get_long() else {
                continue;
            };
            let named: Vec<String> = argument
                .get_possible_values()
                .iter()
                .map(|value| value.get_name().to_string())
                .collect();
            let guesses = ["7", "0.25", "1e-3", "word"].map(String::from);
            let values = if named.is_empty() {
                &guesses[..]
            } else {
                &named[..]
            };
            let changed = values.iter().filter_map(|value| {
                let flag = if argument.get_action().takes_values() {
                    format!("--{long}={value}")
                } else {
                    format!("--{long}")
                };
                read_with(&[flag])
            });
            let changed: Vec<bool> = changed.map(|text| text != plain).collect();
            tried += usize::from(!changed.is_empty());
            if changed.contains(&true) {
                read.insert(argument.get_id().to_string());
            }
        }
        assert!(tried > 60, "only {tried} flags parse alone");
        // Runtime policy, kept beside a stage request.
        assert!(read.remove("max_quadrature_points"));
        let unread: Vec<_> = ids.difference(&read).collect();
        let missed: Vec<_> = read.difference(&ids).collect();
        assert!(missed.is_empty(), "read and not replaced: {missed:?}");
        assert!(unread.is_empty(), "replaced and not read alone: {unread:?}");
    }

    #[test]
    fn the_fit_flags_a_stage_request_replaces_leave_and_the_rest_stay() {
        let kept = CliResolver
            .without_fit_flags(&strings(&[
                "--max-iterations",
                "7",
                "--threads",
                "2",
                "--agq-nodes=3",
                "--max-quadrature-points",
                "50",
                "--capture-failures",
                "--optimizer",
                "bfgs",
            ]))
            .unwrap();
        assert_eq!(
            kept,
            strings(&[
                "--threads",
                "2",
                "--max-quadrature-points",
                "50",
                "--capture-failures"
            ])
        );
        let stage = CliResolver
            .fit_stage_request(&strings(&["--max-iterations", "7", "--optimizer", "bfgs"]))
            .unwrap();
        assert_eq!(stage.config.max_iterations, 7);
        assert_eq!(stage.optimizer, fit::OptimizerKind::Bfgs);
        assert_eq!(stage.stage_id, "fit");
        let policy = CliResolver
            .runtime_policy("fit", &strings(&["--numerical-mode", "relaxed"]), &[])
            .unwrap();
        let policy: serde_json::Value = serde_json::from_slice(&policy).unwrap();
        assert_eq!(policy["execution"]["numerical_mode"], "relaxed");
    }
}

// ---- the sweep: freeze, drive, resume, rerun -------------------------------------------------

use super::project_cli::{submit, SubmitLinks, Submitted};
use super::Ctx;
use mantra_api::jobs::{self, ProjectActivity};
use mantra_api::project::steps::{create_step, NewStep};
use mantra_api::project::tuning::{
    StopCondition, StopRecord, TuningInventory, TuningReport, TUNING_ACTIVITY,
};
use mantra_api::project::{self, Store};
use mantra_api::tuning::report::{self as tuning_report, Execution, ReportInputs};
use mantra_api::tuning::selection::{self, LedgerEntry};
use mantra_api::tuning::{LoadedRequest, PlannedCandidate, TuningPlan};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// What `project tune` prints when it does not wait: the frozen inventory and its driver job.
#[derive(Debug, serde::Serialize)]
pub(crate) struct TuneStarted {
    pub inventory: String,
    pub driver_job: String,
    pub job_dir: String,
}

fn recorder(ctx: &Ctx<'_>) -> project::Recorder {
    super::project_cli::recorder(ctx.frontend)
}

/// `project tune`: plans the sweep, freezes its inventory (nothing has run), and starts the
/// driver job that runs it.
pub(crate) fn tune(
    ctx: &Ctx<'_>,
    store: &Store,
    request: &Path,
    jobs_root: Option<&Path>,
) -> Result<(TuningInventory, TuneStarted)> {
    let loaded = mantra_api::tuning::load_request(request).map_err(anyhow::Error::msg)?;
    let context = mantra_api::tuning::BaseContext::read(store, &loaded, ENGINE_VERSION)
        .map_err(anyhow::Error::msg)?;
    let plan =
        mantra_api::tuning::plan(&loaded, &context, &CliResolver).map_err(anyhow::Error::msg)?;
    let inventory = mantra_api::tuning::freeze(store, &loaded, &context, &plan, &recorder(ctx))
        .map_err(anyhow::Error::msg)?;
    let started = start_driver(store, &inventory, jobs_root, None, None)?;
    Ok((inventory, started))
}

/// Starts `project drive-tuning` on a frozen inventory as a detached job.
pub(crate) fn start_driver(
    store: &Store,
    inventory: &TuningInventory,
    jobs_root: Option<&Path>,
    concurrency: Option<usize>,
    supersedes: Option<&str>,
) -> Result<TuneStarted> {
    let root = jobs::jobs_root(jobs_root, Some(store.root()), &jobs::root::process_env);
    let (job_id, job_dir) = jobs::create_job_directory(&root.path, "project-drive-tuning")
        .with_context(|| format!("create a job directory under {}", root.path.display()))?;
    let output = job_dir.join("tuning-report.json");
    let mut argv = vec![
        "mantra".to_string(),
        "project".into(),
        "drive-tuning".into(),
        "--project".into(),
        store.root().display().to_string(),
        "--inventory".into(),
        inventory.inventory_id.clone(),
        "--output".into(),
        output.display().to_string(),
        "--jobs-root".into(),
        root.path.display().to_string(),
    ];
    if let Some(n) = concurrency {
        argv.extend(["--concurrency".into(), n.to_string()]);
    }
    if let Some(earlier) = supersedes {
        argv.extend(["--supersedes".into(), earlier.to_string()]);
    }
    let request = jobs::JobRequest {
        schema_version: jobs::JOB_REQUEST_SCHEMA.into(),
        job_id: job_id.clone(),
        created_at: mantra_api::interop::bundle::format_utc_rfc3339(std::time::SystemTime::now()),
        argv,
        cwd: store.root().display().to_string(),
        result: jobs::JobResult::Output {
            path: output.display().to_string(),
        },
        submitted_by: jobs::Submitter {
            frontend: "mantra".into(),
            pid: std::process::id(),
            hostname: jobs::state::local_hostname(),
        },
        project: None,
        external: None,
    };
    jobs::write_json_atomically(&job_dir.join(jobs::record::REQUEST_FILE), &request)?;
    super::jobs_cli::spawn_supervisor(&job_dir)?;
    Ok(TuneStarted {
        inventory: inventory.inventory_id.clone(),
        driver_job: job_id.as_str().to_string(),
        job_dir: job_dir.display().to_string(),
    })
}

/// Waits for a driver job and reads the report it wrote.
pub(crate) fn wait_for_report(started: &TuneStarted) -> Result<TuningReport> {
    let job_dir = Path::new(&started.job_dir);
    let state = super::jobs_cli::wait_for_end(job_dir, None, &|_| {});
    let output = job_dir.join("tuning-report.json");
    match fs::read(&output) {
        Ok(bytes) => serde_json::from_slice(&bytes).context("parse the tuning report"),
        Err(_) => {
            let stderr = job_dir.join(jobs::record::STDERR_FILE);
            let tail: Vec<String> = fs::read_to_string(&stderr)
                .unwrap_or_default()
                .lines()
                .rev()
                .take(5)
                .map(String::from)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            anyhow::bail!(
                "the tuning driver {} ended {} without writing its report ({}): {}",
                started.driver_job,
                state.word(),
                stderr.display(),
                tail.join(" | ")
            )
        }
    }
}

/// What a resume checks before it starts a driver, so a refusal is said at once: the inventory
/// resolves to its frozen candidates under this engine with every input available, and no trial
/// of it is still running.
pub(crate) fn check_resumable(
    store: &Store,
    inventory: &TuningInventory,
    jobs_root: Option<&Path>,
) -> Result<()> {
    replan(store, inventory)?;
    refuse_running_trials(store, inventory, jobs_root)
}

/// The exclusive lease one driver holds on an inventory: a second driver or resume of the same
/// sweep is refused by name while it is held.
struct Lease {
    _file: fs::File,
}

impl Lease {
    fn take(store: &Store, inventory: &str) -> Result<Self> {
        let dir = store.root().join(project::layout::INDEX_DIR);
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{}.lock", inventory.replace(':', "-")));
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .with_context(|| format!("open {}", path.display()))?;
        match file.try_lock() {
            Ok(()) => Ok(Self { _file: file }),
            Err(fs::TryLockError::WouldBlock) => anyhow::bail!(
                "another driver holds tuning inventory {inventory} ({}); one sweep runs once at a time",
                path.display()
            ),
            Err(fs::TryLockError::Error(e)) => Err(e.into()),
        }
    }
}

/// Where a candidate's chain of trials stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Full,
    Train(u32),
    Score(u32),
}

impl Phase {
    fn role(self) -> (&'static str, Option<u32>) {
        match self {
            Self::Full => ("full", None),
            Self::Train(k) => ("train", Some(k)),
            Self::Score(k) => ("score", Some(k)),
        }
    }
}

#[derive(Debug)]
enum ChainState {
    Waiting,
    Running { phase: Phase, job_dir: PathBuf },
    Done,
    NotRunStopped,
    NotRunBudget,
    PastStopPoint,
}

/// The scoring evaluation's flags for a held-out protocol's law.
fn scoring_flags(scoring: mantra_api::model::MarginalApproximation) -> Vec<String> {
    use mantra_api::model::MarginalApproximation as M;
    match scoring {
        M::LaplaceContinuous => Vec::new(),
        M::AdaptiveGaussHermiteContinuous {
            nodes_per_dimension,
            grid_factor,
            anchor,
        } => {
            let mut flags = vec!["--agq-nodes".to_string(), nodes_per_dimension.to_string()];
            if !grid_factor.is_default() {
                flags.extend([
                    "--agq-grid-factor".into(),
                    "inverse-transpose-cholesky".into(),
                ]);
            }
            if !anchor.is_default() {
                flags.extend(["--agq-anchor".into(), anchor.name().replace('_', "-")]);
            }
            flags
        }
        M::LaplaceExpectedCurvatureContinuous => vec!["--expected-curvature".into()],
    }
}

/// The trials of one sweep, run by a driver.
struct Driver<'a> {
    ctx: &'a Ctx<'a>,
    store: &'a Store,
    loaded: LoadedRequest,
    inventory: TuningInventory,
    plan: TuningPlan,
    jobs_root: Option<&'a Path>,
    ledger: Option<PathBuf>,
    linked: BTreeMap<String, Vec<project::Attempt>>,
    steps: usize,
}

impl Driver<'_> {
    fn planned(&self, index: usize) -> &PlannedCandidate {
        &self.plan.candidates[index]
    }

    /// The attempt of a phase already recorded with a result or a failure (not one that was
    /// cancelled or lost, which a resume runs again), so a resume never runs it twice.
    fn recorded(&self, index: usize, phase: Phase) -> Option<project::Attempt> {
        let (role, fold) = phase.role();
        let key = &self.inventory.candidates[index].key;
        let attempts = self.linked.get(key)?;
        mantra_api::tuning::scoring::evidence(attempts, role, fold)
            .filter(|a| {
                matches!(
                    a.execution.state,
                    jobs::JobState::Completed | jobs::JobState::Partial | jobs::JobState::Failed
                )
            })
            .cloned()
    }

    /// The phase after one that ended: `None` ends the chain.
    fn next(
        &self,
        index: usize,
        phase: Phase,
        attempt: &project::Attempt,
    ) -> Result<Option<Phase>> {
        if !matches!(
            attempt.execution.state,
            jobs::JobState::Completed | jobs::JobState::Partial
        ) {
            return Ok(None);
        }
        let folds = self.inventory.held_out.as_ref().map_or(0, |h| h.folds);
        let held = self.loaded.request.evaluation.held_out.as_ref();
        Ok(match phase {
            Phase::Full if folds > 0 => Some(Phase::Train(0)),
            Phase::Full => None,
            Phase::Train(k) => {
                let (converged, _) =
                    project::transfer::fit_standing_of(self.store, &attempt.attempt_id)
                        .unwrap_or((false, false));
                let _ = index;
                (converged || held.is_some_and(|h| h.allow_unconverged_training))
                    .then_some(Phase::Score(k))
            }
            Phase::Score(k) if k + 1 < folds => Some(Phase::Train(k + 1)),
            Phase::Score(_) => None,
        })
    }

    /// Creates the step of a phase and submits it without waiting; a rerun names the attempt it
    /// repeats in its activity.
    fn launch(
        &mut self,
        index: usize,
        phase: Phase,
        rerun_of: Option<String>,
    ) -> Result<ChainState> {
        let candidate = self.inventory.candidates[index].clone();
        let planned = self.planned(index).clone();
        let inputs = &planned.inputs;
        let held = self.inventory.held_out.clone();
        let fold_views = |k: u32| {
            held.as_ref()
                .map(|h| h.views[k as usize].clone())
                .expect("a fold phase has fold views")
        };
        let (revision_id, view_id, analysis, request_bytes, policy) = match phase {
            Phase::Full => (
                candidate.revision_id.clone(),
                self.inventory.base.view_id.clone(),
                ("fit", inputs.arguments.clone()),
                inputs.requests.clone(),
                inputs.runtime_policy.clone(),
            ),
            Phase::Train(k) => (
                candidate.revision_id.clone(),
                fold_views(k).training_view,
                ("fit", inputs.fold_arguments.clone()),
                inputs.requests.clone(),
                inputs.fold_policy.clone(),
            ),
            Phase::Score(k) => {
                let train = self
                    .recorded(index, Phase::Train(k))
                    .context("a scoring phase follows its training fit")?;
                let protocol = self
                    .loaded
                    .request
                    .evaluation
                    .held_out
                    .as_ref()
                    .expect("a scoring phase has a held-out protocol");
                let revision = project::transfer_parameters(
                    self.store,
                    &train.attempt_id,
                    &candidate.revision_id,
                    &project::TransferRequest {
                        mappings: BTreeMap::new(),
                        only: None,
                        unmatched: project::transfer::Unmatched::KeepDeclared,
                        allow_unconverged: protocol.allow_unconverged_training,
                    },
                    Some(format!(
                        "tuning {} candidate {} fold {k}: trained estimates scored on the held-out subjects",
                        self.inventory.inventory_id, candidate.label
                    )),
                    &recorder(self.ctx),
                )
                .map_err(anyhow::Error::msg)?;
                let arguments = scoring_flags(protocol.scoring);
                let mut requests = BTreeMap::new();
                if let Some(held) = inputs.requests.get("held_request") {
                    requests.insert("held_request".to_string(), held.clone());
                }
                let roles: Vec<String> = requests.keys().cloned().collect();
                let policy = CliResolver
                    .runtime_policy("evaluate-population", &arguments, &roles)
                    .map_err(anyhow::Error::msg)?;
                (
                    revision.revision_id,
                    fold_views(k).held_out_view,
                    ("evaluate-population", arguments),
                    requests,
                    policy,
                )
            }
        };
        let revision = self
            .store
            .revision(&revision_id)
            .map_err(anyhow::Error::msg)?;
        let view = self.store.view(&view_id).map_err(anyhow::Error::msg)?;
        let (command, arguments) = analysis;
        let (role, fold) = phase.role();
        self.steps += 1;
        // A step directory is created once: a resumed or rerun trial gets a step of its own.
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default();
        let name = format!(
            "tune-{}-{}-{}{}-{:x}{}",
            &self.inventory.inventory_id[5..17],
            candidate.label,
            role,
            fold.map(|k| k.to_string()).unwrap_or_default(),
            nonce,
            self.steps
        );
        let dir = create_step(
            self.store,
            &NewStep {
                name,
                revision: &revision,
                view: &view,
                analysis: StepAnalysis {
                    schema_version: STEP_ANALYSIS_SCHEMA.into(),
                    command: command.into(),
                    arguments,
                    requests: request_bytes
                        .keys()
                        .map(|role| (role.clone(), format!("{role}.json")))
                        .collect(),
                },
                request_bytes,
                runtime_policy: policy,
                external: None,
                parent: None,
                resolver: None,
            },
        )
        .map_err(anyhow::Error::msg)?;
        let links = SubmitLinks {
            activity: Some(ProjectActivity {
                kind: TUNING_ACTIVITY.into(),
                record: self.inventory.inventory_id.clone(),
                member: candidate.key.clone(),
                role: role.into(),
                fold,
                rerun_of,
            }),
            ledger: self.ledger.as_deref(),
        };
        match submit(self.ctx, &dir, None, self.jobs_root, false, None, &links)? {
            Submitted::Receipt(receipt) => Ok(ChainState::Running {
                phase,
                job_dir: PathBuf::from(&receipt.job_dir),
            }),
            _ => anyhow::bail!("a trial submission returned no receipt"),
        }
    }

    /// The first phase of a candidate's chain not yet recorded, or `None` where every phase is.
    fn first_open(&self, index: usize) -> Result<Option<Phase>> {
        let mut phase = Phase::Full;
        loop {
            match self.recorded(index, phase) {
                None => return Ok(Some(phase)),
                Some(attempt) => match self.next(index, phase, &attempt)? {
                    Some(next) => phase = next,
                    None => return Ok(None),
                },
            }
        }
    }

    /// The attempt a job left, once it has ended.
    fn attempt_of(&self, job_dir: &Path) -> Result<project::Attempt> {
        project::attempt_of_ended_job(
            self.store,
            job_dir,
            project::JobsRootKind::Project,
            self.ctx.frontend.environment(),
        )
        .map_err(anyhow::Error::msg)
    }

    fn refresh(&mut self) -> Result<()> {
        self.linked =
            mantra_api::tuning::scoring::linked_attempts(self.store, &self.inventory.inventory_id)
                .map_err(anyhow::Error::msg)?;
        Ok(())
    }

    /// The ledger entries of candidates `0..n`, every one of which has ended.
    fn prefix_entries(&self, n: usize) -> Result<Vec<LedgerEntry>> {
        let executions = vec![Execution::Ran; self.inventory.candidates.len()];
        let (entries, _) =
            tuning_report::ledger(self.store, &self.loaded, &self.inventory, &executions)
                .map_err(anyhow::Error::msg)?;
        Ok(entries.into_iter().take(n).collect())
    }
}

/// `project drive-tuning`: runs a frozen inventory's trials (resuming from what it finds
/// recorded), then records the report.
pub(crate) fn drive(
    ctx: &Ctx<'_>,
    store: &Store,
    inventory_id: &str,
    jobs_root: Option<&Path>,
    concurrency: Option<usize>,
    supersedes: Option<String>,
) -> Result<TuningReport> {
    let inventory = store
        .tuning_inventory(inventory_id)
        .map_err(anyhow::Error::msg)?;
    let _lease = Lease::take(store, &inventory.inventory_id)?;
    let (loaded, plan) = replan(store, &inventory)?;
    refuse_running_trials(store, &inventory, jobs_root)?;
    let concurrency = concurrency
        .unwrap_or(loaded.request.runtime.concurrency)
        .max(1);
    let budget = loaded
        .request
        .budget
        .max_candidates_run
        .map_or(usize::MAX, |n| n as usize);
    let count = inventory.candidates.len();
    let mut driver = Driver {
        ctx,
        store,
        loaded,
        inventory,
        plan,
        jobs_root,
        ledger: super::project_cli::jobs_dir_of_driver(),
        linked: BTreeMap::new(),
        steps: 0,
    };
    driver.refresh()?;
    let mut chains: Vec<ChainState> = (0..count)
        .map(|i| {
            if i >= budget {
                ChainState::NotRunBudget
            } else {
                ChainState::Waiting
            }
        })
        .collect();
    let mut stop_at: Option<usize> = None;
    loop {
        // Advance every running chain whose job has ended.
        for (index, chain) in chains.iter_mut().enumerate() {
            let ChainState::Running { phase, job_dir, .. } = &*chain else {
                continue;
            };
            let state = jobs::job_state(&jobs::JobFiles::read(job_dir));
            if !(state.is_terminal() || state == jobs::JobState::Unknown) {
                continue;
            }
            let (phase, job_dir) = (*phase, job_dir.clone());
            let attempt = driver.attempt_of(&job_dir)?;
            driver.refresh()?;
            *chain = if stop_at.is_some_and(|s| index >= s) {
                ChainState::PastStopPoint
            } else {
                match driver.next(index, phase, &attempt)? {
                    Some(next) => driver.launch(index, next, None)?,
                    None => ChainState::Done,
                }
            };
        }
        // The stopping rule, on the completed prefix in canonical order.
        if stop_at.is_none() {
            if let Some(rule) = driver.loaded.request.stopping {
                let done = chains
                    .iter()
                    .take_while(|c| matches!(c, ChainState::Done))
                    .count();
                if done > 0 {
                    let entries = driver.prefix_entries(done)?;
                    if let Some(considered) =
                        selection::stop_after(&entries, &rule, &driver.loaded.request.selection)
                    {
                        stop_at = Some(considered);
                        for (index, chain) in chains.iter_mut().enumerate().skip(considered) {
                            match chain {
                                ChainState::Waiting => *chain = ChainState::NotRunStopped,
                                ChainState::Running { job_dir, .. } => {
                                    let _ = jobs::request_cancel(job_dir);
                                }
                                ChainState::Done => *chain = ChainState::PastStopPoint,
                                _ => {}
                            }
                            let _ = index;
                        }
                    }
                }
            }
        }
        // Start waiting chains in canonical order while there is room.
        let running = chains
            .iter()
            .filter(|c| matches!(c, ChainState::Running { .. }))
            .count();
        let mut room = concurrency.saturating_sub(running);
        for (index, chain) in chains.iter_mut().enumerate() {
            if room == 0 {
                break;
            }
            if !matches!(chain, ChainState::Waiting) {
                continue;
            }
            *chain = match driver.first_open(index)? {
                None => ChainState::Done,
                Some(phase) => {
                    room -= 1;
                    driver.launch(index, phase, None)?
                }
            };
        }
        let open = chains
            .iter()
            .any(|c| matches!(c, ChainState::Waiting | ChainState::Running { .. }));
        if !open {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    driver.refresh()?;
    let executions: Vec<Execution> = chains
        .iter()
        .map(|c| match c {
            ChainState::Done => Execution::Ran,
            ChainState::NotRunStopped => Execution::NotRunStopped,
            ChainState::NotRunBudget => Execution::NotRunBudget,
            ChainState::PastStopPoint => Execution::PastStopPoint,
            ChainState::Waiting | ChainState::Running { .. } => {
                unreachable!("the loop ends when no chain is open")
            }
        })
        .collect();
    let considered =
        stop_at.unwrap_or_else(|| executions.iter().filter(|e| **e == Execution::Ran).count());
    let stop = if let Some(at) = stop_at {
        StopRecord {
            condition: StopCondition::StoppingRule,
            considered: at as u64,
            detail: format!(
                "the stopping rule fired after the first {at} candidates in canonical order"
            ),
        }
    } else if executions.contains(&Execution::NotRunBudget) {
        StopRecord {
            condition: StopCondition::Budget,
            considered: considered as u64,
            detail: format!("the budget ran {budget} candidates in canonical order"),
        }
    } else {
        StopRecord {
            condition: StopCondition::Completed,
            considered: considered as u64,
            detail: "every candidate ran".into(),
        }
    };
    tuning_report::record_report(ReportInputs {
        store,
        loaded: &driver.loaded,
        inventory: &driver.inventory,
        executions: &executions,
        stop,
        supersedes,
        recorder: &recorder(ctx),
    })
    .map_err(anyhow::Error::msg)
}

/// The request and plan a frozen inventory resolves to now. A resume or rerun runs only what
/// resolves to exactly the frozen candidates: under another engine, or with an input changed or
/// no longer available, it is refused by name and is never a resume.
fn replan(store: &Store, inventory: &TuningInventory) -> Result<(LoadedRequest, TuningPlan)> {
    anyhow::ensure!(
        inventory.engine_version == ENGINE_VERSION,
        "tuning inventory {} was frozen under engine {}; this is engine {}: its analyses are not \
         this engine's, so this is not a resume. Start a new sweep from the same request.",
        inventory.inventory_id,
        inventory.engine_version,
        ENGINE_VERSION
    );
    for candidate in &inventory.candidates {
        let revision = store
            .revision(&candidate.revision_id)
            .map_err(anyhow::Error::msg)?;
        let analysis = store
            .analysis(&candidate.analysis_id)
            .map_err(anyhow::Error::msg)?;
        let mut digests = vec![&revision.model.digest, &analysis.runtime_policy];
        digests.extend(analysis.requests.values().map(|r| &r.digest));
        for digest in digests {
            let state = store.payload_state(digest);
            anyhow::ensure!(
                matches!(
                    state,
                    project::PayloadState::Present | project::PayloadState::Derivable { .. }
                ),
                "candidate {}'s input {digest} is {}: the sweep cannot run it again",
                candidate.label,
                state.word()
            );
        }
    }
    let loaded = mantra_api::tuning::load_frozen(store, inventory).map_err(anyhow::Error::msg)?;
    let context = mantra_api::tuning::BaseContext::read(store, &loaded, ENGINE_VERSION)
        .map_err(anyhow::Error::msg)?;
    let plan =
        mantra_api::tuning::plan(&loaded, &context, &CliResolver).map_err(anyhow::Error::msg)?;
    let frozen: Vec<(&str, &[mantra_api::project::tuning::FoldAnalysis])> = inventory
        .candidates
        .iter()
        .map(|c| (c.key.as_str(), c.folds.as_slice()))
        .collect();
    let now: Vec<&str> = plan.candidates.iter().map(|c| c.key.as_str()).collect();
    anyhow::ensure!(
        frozen.iter().map(|(k, _)| *k).collect::<Vec<_>>() == now
            && plan.candidates.iter().zip(&frozen).all(|(c, (_, folds))| {
                c.fold_fingerprints
                    .iter()
                    .eq(folds.iter().map(|f| &f.fingerprint))
            }),
        "tuning inventory {}'s candidates no longer resolve to the frozen analyses: an input \
         changed, so this is not a resume",
        inventory.inventory_id
    );
    Ok((loaded, plan))
}

/// Refuses to drive an inventory while a trial job linked to it has not ended.
fn refuse_running_trials(
    store: &Store,
    inventory: &TuningInventory,
    jobs_root: Option<&Path>,
) -> Result<()> {
    let root = jobs::jobs_root(jobs_root, Some(store.root()), &jobs::root::process_env);
    for status in jobs::list_jobs(&root.path).unwrap_or_default() {
        let linked = status
            .request
            .as_ref()
            .and_then(|r| r.project.as_ref())
            .and_then(|p| p.activity.as_ref())
            .is_some_and(|a| a.kind == TUNING_ACTIVITY && a.record == inventory.inventory_id);
        anyhow::ensure!(
            !linked || status.state.is_terminal(),
            "trial job {} of tuning inventory {} is {}: wait for it, cancel it or reconcile it \
             before the sweep is driven again",
            status.job_id().map(|id| id.as_str()).unwrap_or("?"),
            inventory.inventory_id,
            status.state.word()
        );
    }
    Ok(())
}

/// `project tune-rerun`: runs a candidate's full-data analysis again from its pinned revision,
/// analysis, view and policy as a new attempt linked to the old one. History is untouched.
pub(crate) fn rerun(
    ctx: &Ctx<'_>,
    store: &Store,
    report: &str,
    candidate_name: &str,
    jobs_root: Option<&Path>,
) -> Result<project::Attempt> {
    let report = store.tuning_report(report).map_err(anyhow::Error::msg)?;
    let inventory = store
        .tuning_inventory(&report.inventory)
        .map_err(anyhow::Error::msg)?;
    let index = inventory
        .candidates
        .iter()
        .position(|c| c.key == candidate_name || c.label == candidate_name)
        .with_context(|| {
            format!(
                "no candidate {candidate_name} in {}",
                inventory.inventory_id
            )
        })?;
    let (loaded, plan) = replan(store, &inventory)?;
    let earlier = report.candidates[index]
        .attempts
        .iter()
        .rev()
        .find(|a| a.role == "full")
        .map(|a| a.attempt_id.clone());
    let mut driver = Driver {
        ctx,
        store,
        loaded,
        inventory,
        plan,
        jobs_root,
        ledger: None,
        linked: BTreeMap::new(),
        steps: 0,
    };
    let ChainState::Running { job_dir, .. } = driver.launch(index, Phase::Full, earlier)? else {
        anyhow::bail!("the rerun was not started");
    };
    super::jobs_cli::wait_for_end(&job_dir, None, &|_| {});
    driver.attempt_of(&job_dir)
}

/// The report of a driver run, printed as it was written.
pub(crate) fn show(store: &Store, id: &str) -> Result<serde_json::Value> {
    let id = store.resolve(id).map_err(anyhow::Error::msg)?;
    let (kind, value) = store.manifest_by_id(&id).map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        matches!(kind, "tuning-inventory" | "tuning-report"),
        "{id} is a {kind}, not a tuning inventory or report"
    );
    Ok(value)
}

/// The schema of the record a selected-run export adds beside the tuning report.
pub(crate) const TUNING_EXPORT_SCHEMA: &str = "mantra.tuning-export/v1alpha1";

/// What a selected-run export says of itself: the bundle it was made from and the sweep records
/// it carries, each by id and by the digest the bundle's manifest checks.
#[derive(Debug, serde::Serialize)]
struct TuningExport<'a> {
    schema_version: &'static str,
    source_bundle: &'a str,
    source_run: &'a str,
    selected_attempt: &'a str,
    tuning_report: &'a str,
    tuning_inventory: &'a str,
}

/// `project tune-export`: a new standalone bundle of a sweep's selected run. Every file of the
/// selected run's bundle is written as it was, and the sweep's report and inventory are added as
/// two more digest-checked artifacts, exactly as the store holds them, under a new bundle id
/// naming the original. The published bundle is not touched, and the export verifies without the
/// project (`mantra verify-bundle`).
pub(crate) fn export(
    store: &Store,
    report_id: &str,
    target: &Path,
) -> Result<mantra_api::interop::bundle::RunBundleManifest> {
    use mantra_api::interop::bundle::RunBundleBuilder;
    let report_id = store.resolve(report_id).map_err(anyhow::Error::msg)?;
    let report = store
        .tuning_report(&report_id)
        .map_err(anyhow::Error::msg)?;
    let mantra_api::project::tuning::TuningOutcome::Selected { attempt_id, .. } = &report.outcome
    else {
        anyhow::bail!(
            "tuning report {report_id} selected nothing ({}): there is no selected run to export",
            report.rationale
        );
    };
    let attempt = store.attempt(attempt_id).map_err(anyhow::Error::msg)?;
    let run_id = attempt
        .run_id
        .clone()
        .with_context(|| format!("the selected attempt {attempt_id} recorded no run"))?;
    let record = store.run(&run_id).map_err(anyhow::Error::msg)?;
    let read = |digest: &project::Digest| store.read_object(digest).map_err(anyhow::Error::msg);
    let manifest_bytes = |dir: &str, id: &str| -> Result<Vec<u8>> {
        let path = store.root().join(project::layout::manifest_path(dir, id));
        fs::read(&path).with_context(|| format!("read {}", path.display()))
    };
    let mut builder = RunBundleBuilder::new(
        format!("{}-tuned-{}", record.bundle_id, &report.report_id[4..16]),
        record.command.clone(),
        record.status,
        record.environment.clone(),
        read(&record.model.digest)?,
        read(&record.events.digest)?,
        read(&record.runtime_policy.digest)?,
    )
    .with_counts(
        record.warnings_count as usize,
        record.failures_count as usize,
    );
    builder.model_relative_path = record.model.path.clone();
    builder.events_relative_path = record.events.path.clone();
    builder.runtime_policy_relative_path = record.runtime_policy.path.clone();
    for artifact in &record.artifacts {
        builder = builder.with_artifact(
            artifact.name.clone(),
            artifact.path.clone(),
            artifact.kind.clone(),
            read(&artifact.digest)?,
        );
    }
    let export = TuningExport {
        schema_version: TUNING_EXPORT_SCHEMA,
        source_bundle: &record.bundle_id,
        source_run: &record.run_id,
        selected_attempt: attempt_id,
        tuning_report: &report.report_id,
        tuning_inventory: &report.inventory,
    };
    builder = builder
        .with_artifact(
            "tuning_report",
            "tuning/tuning-report.json",
            "tuning_report",
            manifest_bytes(project::layout::TUNING_REPORTS_DIR, &report.report_id)?,
        )
        .with_artifact(
            "tuning_inventory",
            "tuning/tuning-inventory.json",
            "tuning_inventory",
            manifest_bytes(project::layout::TUNING_INVENTORIES_DIR, &report.inventory)?,
        )
        .with_artifact(
            "tuning_export",
            "tuning/tuning-export.json",
            "tuning_export",
            serde_json::to_vec_pretty(&export)?,
        );
    builder
        .write_atomically(target, false)
        .map_err(anyhow::Error::msg)
}

/// The latest report recorded for an inventory, which a resume's report supersedes.
pub(crate) fn latest_report(store: &Store, inventory: &str) -> Result<Option<String>> {
    let mut latest: Option<TuningReport> = None;
    for id in store
        .list_ids(project::layout::TUNING_REPORTS_DIR)
        .map_err(anyhow::Error::msg)?
    {
        let report = store.tuning_report(&id).map_err(anyhow::Error::msg)?;
        if report.inventory == inventory
            && latest.as_ref().is_none_or(|l| {
                (l.recorded_at.as_str(), l.report_id.as_str())
                    < (report.recorded_at.as_str(), report.report_id.as_str())
            })
        {
            latest = Some(report);
        }
    }
    Ok(latest.map(|r| r.report_id))
}
