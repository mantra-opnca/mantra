//! `mantra project` (issue #288): the store's command arms, and the submission of a step as a
//! job whose result is a run record. Everything scientific happens in the command the
//! submission runs; this module registers.

use super::{Cli, Ctx, Exit, Frontend};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use mantra_api::bundle;
use mantra_api::jobs::{
    self, write_json_atomically, JobExit, JobFiles, JobId, JobRequest, JobResult,
    JobSupervisorRecord, LastProgress, ProgressTail, ProjectBinding, Submitter, JOB_EXIT_SCHEMA,
    JOB_REQUEST_SCHEMA, JOB_SUPERVISOR_SCHEMA,
};
use mantra_api::project::{
    self as project, Agent, Capture, DataDerivation, DataKind, Derivation, JobsRootKind, NewStep,
    Project, Recorder, RefKind, RefTarget, StepAnalysis, StepInputDisposition, StepReceipt, Store,
    StoreDeclaration, PROJECT_SCHEMA, STEP_ANALYSIS_SCHEMA, STEP_RECEIPT_SCHEMA,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// The arms of `mantra project`. Every one prints a JSON document: the manifest it recorded, a
/// listing, or a verification report.
#[derive(Debug, Subcommand)]
pub enum ProjectCommand {
    /// Creates a project at DIR: `project.json`, an empty `refs.json` and the store layout
    /// (`docs/project-contract.md` section 8).
    Init {
        dir: PathBuf,
        #[arg(long)]
        name: String,
    },
    /// Registers a model package as a revision: the bytes become an object, the revision names
    /// their digest and the two scientific hashes. `--from REV` records a `transformed_from`
    /// that revision (capture `asserted`); without it the revision is a root (`created`).
    AddModel {
        #[arg(long)]
        project: PathBuf,
        model: PathBuf,
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        note: Option<String>,
        /// A name for the revision in `refs.json`, moved here if it exists.
        #[arg(long)]
        name: Option<String>,
    },
    /// Registers a canonical event document as a data artifact and the view that is the whole
    /// of it. With `--source CSV --binding PROFILE --report REPORT` the three are registered
    /// too and the events name them as what they were bound from.
    AddData {
        #[arg(long)]
        project: PathBuf,
        events: PathBuf,
        #[arg(long, requires = "binding", requires = "report")]
        source: Option<PathBuf>,
        #[arg(long)]
        binding: Option<PathBuf>,
        #[arg(long)]
        report: Option<PathBuf>,
        /// A name for the view in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Creates `steps/NAME/source/`, the copyable step directory (section 9): the revision's
    /// model, the analysis request (`--command` and the flags after `--`), its request documents
    /// (`--request ROLE=PATH`, ROLE the flag that passes it, such as `held_request`) and the
    /// runtime policy the command resolves from those flags.
    NewStep {
        #[arg(long)]
        project: PathBuf,
        name: String,
        /// A revision id or ref name.
        #[arg(long)]
        revision: String,
        /// A view id or ref name.
        #[arg(long)]
        view: String,
        /// A bundle-writing subcommand: `fit`, `fit-occasion`, `fit-group`,
        /// `fit-group-occasion`, `simulate`, `design-sampling`, `explore`, `uncertainty`,
        /// `sir` or `classify`.
        #[arg(long)]
        command: String,
        #[arg(long = "request", value_name = "ROLE=PATH")]
        requests: Vec<String>,
        #[arg(
            trailing_var_arg = true,
            allow_hyphen_values = true,
            value_name = "ARGS"
        )]
        args: Vec<String>,
    },
    /// Submits a step: hashes its model (the origin revision is reused, or a transform of
    /// unknown capture is recorded), records the analysis, runs the command as a job under
    /// `<project>/jobs/<job id>/` whose result is a run record, and records the attempt. In
    /// this version the job runs in the foreground and this returns when it has ended; the
    /// detached supervisor is issue #289.
    Submit {
        #[arg(long)]
        step: PathBuf,
        /// Rebinds a copied step to its project when its own locator does not resolve.
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
    },
    /// Records an attempt: `--bundle DIR` ingests a verified standalone bundle (objects, a
    /// revision imported from it, data, view, analysis, run record and a completed attempt);
    /// `--job DIR` is the registrar of section 10, run on a job directory whose command has
    /// ended, and is idempotent.
    RecordAttempt {
        #[arg(long)]
        project: PathBuf,
        #[arg(long, conflicts_with = "job", required_unless_present = "job")]
        bundle: Option<PathBuf>,
        #[arg(long)]
        job: Option<PathBuf>,
        /// A name for the attempt in `refs.json`.
        #[arg(long)]
        name: Option<String>,
    },
    /// Writes a run record back as a standalone bundle at `--bundle DIR`, which the standalone
    /// verifier accepts.
    Materialize {
        #[arg(long)]
        project: PathBuf,
        /// A run id (`run-...`), an attempt id, or a ref name of either.
        run: String,
        #[arg(long)]
        bundle: PathBuf,
    },
    /// Parses and validates every manifest, resolves every payload they name to one of four
    /// states (present, missing, altered, inaccessible, withheld) and every ref. Exits 1 when
    /// anything is not as recorded.
    Verify {
        #[arg(long)]
        project: PathBuf,
    },
    /// Lists the project: its identity, its refs and every manifest by kind.
    Ls {
        #[arg(long)]
        project: PathBuf,
        /// `revisions`, `data`, `views`, `analyses`, `attempts` or `runs`; all when absent.
        #[arg(long)]
        kind: Option<String>,
    },
    /// Prints one manifest by id or ref name. With `--payloads` the state of every payload it
    /// names is added.
    Show {
        #[arg(long)]
        project: PathBuf,
        id: String,
        #[arg(long)]
        payloads: bool,
    },
}

impl ProjectCommand {
    /// The invocation name a run reports: `project-init`, `project-submit`, ...
    pub fn name(&self) -> &'static str {
        match self {
            Self::Init { .. } => "project-init",
            Self::AddModel { .. } => "project-add-model",
            Self::AddData { .. } => "project-add-data",
            Self::NewStep { .. } => "project-new-step",
            Self::Submit { .. } => "project-submit",
            Self::RecordAttempt { .. } => "project-record-attempt",
            Self::Materialize { .. } => "project-materialize",
            Self::Verify { .. } => "project-verify",
            Self::Ls { .. } => "project-ls",
            Self::Show { .. } => "project-show",
        }
    }
}

/// The subcommands a step may run: those that write a run bundle.
pub const BUNDLE_WRITING_COMMANDS: &[&str] = &[
    "fit",
    "fit-occasion",
    "fit-group",
    "fit-group-occasion",
    "simulate",
    "design-sampling",
    "explore",
    "uncertainty",
    "sir",
    "classify",
];

fn now() -> String {
    bundle::format_utc_rfc3339(std::time::SystemTime::now())
}

fn recorder(frontend: &dyn Frontend) -> Recorder {
    Recorder {
        agent: Agent {
            frontend: frontend
                .environment()
                .frontend
                .map(|f| f.name)
                .unwrap_or_else(|| "mantra".to_string()),
            user: std::env::var("USER").ok().filter(|u| !u.is_empty()),
        },
        recorded_at: now(),
    }
}

fn open(project: &Path) -> Result<Store> {
    Store::open(project).map_err(anyhow::Error::msg)
}

fn print<T: serde::Serialize>(ctx: &Ctx<'_>, value: &T) -> Result<()> {
    ctx.frontend.stdout(&serde_json::to_string_pretty(value)?);
    Ok(())
}

fn absolute(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    }
}

pub(super) fn run(ctx: &Ctx<'_>, command: ProjectCommand) -> Result<Exit> {
    match command {
        ProjectCommand::Init { dir, name } => {
            let project = Project {
                schema_version: PROJECT_SCHEMA.into(),
                project_id: JobId::new(
                    "proj",
                    std::time::SystemTime::now(),
                    u64::from(std::process::id()),
                )
                .as_str()
                .to_string(),
                name,
                created_at: now(),
                layout_version: project::layout::LAYOUT_VERSION,
                store: StoreDeclaration::Local,
            };
            fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
            let store = Store::init(&dir, project).map_err(anyhow::Error::msg)?;
            print(ctx, store.project())?;
        }
        ProjectCommand::AddModel {
            project,
            model,
            from,
            note,
            name,
        } => {
            let store = open(&project)?;
            let bytes = fs::read(&model).with_context(|| format!("read {}", model.display()))?;
            let (derivation, capture) = match from {
                Some(source) => (
                    Derivation::TransformedFrom {
                        source: store.resolve(&source).map_err(anyhow::Error::msg)?,
                        operation: None,
                        diff: None,
                    },
                    Capture::Asserted,
                ),
                None => (Derivation::Created, Capture::Recorded),
            };
            let revision = project::register_model(
                &store,
                &bytes,
                derivation,
                capture,
                note,
                &recorder(ctx.frontend),
            )
            .map_err(anyhow::Error::msg)?;
            if let Some(name) = name {
                store
                    .set_ref(
                        &name,
                        RefTarget {
                            kind: RefKind::Revision,
                            id: revision.revision_id.clone(),
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            print(ctx, &revision)?;
        }
        ProjectCommand::AddData {
            project,
            events,
            source,
            binding,
            report,
            name,
        } => {
            let store = open(&project)?;
            let recorder = recorder(ctx.frontend);
            let derived_from = match (source, binding, report) {
                (Some(source), Some(binding), Some(report)) => {
                    let mut ids = Vec::new();
                    for (path, kind) in [
                        (source, DataKind::SourceCsv),
                        (binding, DataKind::BindingProfile),
                        (report, DataKind::BindingReport),
                    ] {
                        let bytes =
                            fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                        let artifact =
                            project::register_data(&store, &bytes, kind, None, &recorder)
                                .map_err(anyhow::Error::msg)?;
                        ids.push(artifact.data_id);
                    }
                    Some(DataDerivation {
                        source: ids[0].clone(),
                        binding: ids[1].clone(),
                        report: ids[2].clone(),
                    })
                }
                _ => None,
            };
            let bytes = fs::read(&events).with_context(|| format!("read {}", events.display()))?;
            let artifact = project::register_data(
                &store,
                &bytes,
                DataKind::CanonicalEvents,
                derived_from,
                &recorder,
            )
            .map_err(anyhow::Error::msg)?;
            let view =
                project::register_whole_view(&store, &artifact).map_err(anyhow::Error::msg)?;
            if let Some(name) = name {
                store
                    .set_ref(
                        &name,
                        RefTarget {
                            kind: RefKind::View,
                            id: view.view_id.clone(),
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            print(ctx, &serde_json::json!({"data": artifact, "view": view}))?;
        }
        ProjectCommand::NewStep {
            project,
            name,
            revision,
            view,
            command,
            requests,
            args,
        } => {
            let store = open(&project)?;
            anyhow::ensure!(
                BUNDLE_WRITING_COMMANDS.contains(&command.as_str()),
                "`{command}` writes no run bundle; a step runs one of {}",
                BUNDLE_WRITING_COMMANDS.join(", ")
            );
            let revision = store
                .revision(&store.resolve(&revision).map_err(anyhow::Error::msg)?)
                .map_err(anyhow::Error::msg)?;
            let view = store
                .view(&store.resolve(&view).map_err(anyhow::Error::msg)?)
                .map_err(anyhow::Error::msg)?;
            let mut request_names = BTreeMap::new();
            let mut request_bytes = BTreeMap::new();
            for entry in &requests {
                let (role, path) = entry
                    .split_once('=')
                    .with_context(|| format!("--request takes ROLE=PATH, got `{entry}`"))?;
                let path = Path::new(path);
                let file = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .with_context(|| format!("--request {role} names no file"))?;
                request_bytes.insert(
                    role.to_string(),
                    fs::read(path).with_context(|| format!("read {}", path.display()))?,
                );
                request_names.insert(role.to_string(), file);
            }
            let analysis = StepAnalysis {
                schema_version: STEP_ANALYSIS_SCHEMA.into(),
                command: command.clone(),
                arguments: args,
                requests: request_names,
            };
            analysis.validate().map_err(anyhow::Error::msg)?;
            // The policy is what the command resolves from these flags, through its own parser;
            // the request documents are passed as the files the step will hold.
            let runtime_policy = resolve_policy(&analysis, &|role| {
                analysis.requests.get(role).map(PathBuf::from)
            })?;
            let dir = project::create_step(
                &store,
                &NewStep {
                    name,
                    revision: &revision,
                    view: &view,
                    analysis,
                    request_bytes,
                    runtime_policy,
                    external: None,
                },
            )
            .map_err(anyhow::Error::msg)?;
            let descriptor: project::StepDescriptor =
                project::register::read_json_file(&dir.join("source/step.json"))
                    .map_err(anyhow::Error::msg)?;
            print(
                ctx,
                &serde_json::json!({"step": dir, "descriptor": descriptor}),
            )?;
        }
        ProjectCommand::Submit {
            step,
            project,
            jobs_root,
        } => {
            let attempt = submit(ctx, &step, project.as_deref(), jobs_root.as_deref())?;
            print(ctx, &attempt)?;
            if !matches!(
                attempt.execution.state,
                jobs::JobState::Completed | jobs::JobState::Partial
            ) {
                return Ok(Exit::Failure);
            }
        }
        ProjectCommand::RecordAttempt {
            project,
            bundle,
            job,
            name,
        } => {
            let store = open(&project)?;
            let attempt = match (bundle, job) {
                (Some(bundle), None) => {
                    let id = JobId::new(
                        "import",
                        std::time::SystemTime::now(),
                        u64::from(std::process::id()),
                    );
                    project::ingest_bundle(&store, &bundle, &id, &recorder(ctx.frontend))
                        .map_err(anyhow::Error::msg)?
                        .attempt
                }
                (None, Some(job)) => {
                    let root = jobs_root_kind(&store, &job);
                    project::record_attempt_from_job(&store, &job, root, ctx.frontend.environment())
                        .map_err(anyhow::Error::msg)?
                }
                _ => anyhow::bail!("record-attempt takes --bundle DIR or --job DIR"),
            };
            if let Some(name) = name {
                store
                    .set_ref(
                        &name,
                        RefTarget {
                            kind: RefKind::Attempt,
                            id: attempt.attempt_id.clone(),
                        },
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            print(ctx, &attempt)?;
        }
        ProjectCommand::Materialize {
            project,
            run,
            bundle,
        } => {
            let store = open(&project)?;
            let id = store.resolve(&run).map_err(anyhow::Error::msg)?;
            let run_id = if id.starts_with("run-") {
                id
            } else {
                store
                    .attempt(&id)
                    .map_err(anyhow::Error::msg)?
                    .run_id
                    .with_context(|| format!("attempt {id} wrote no run record"))?
            };
            let manifest =
                project::materialize_run(&store, &run_id, &bundle).map_err(anyhow::Error::msg)?;
            print(ctx, &manifest)?;
        }
        ProjectCommand::Verify { project } => {
            let store = open(&project)?;
            let report = store.verify().map_err(anyhow::Error::msg)?;
            print(ctx, &report)?;
            if !report.valid {
                return Ok(Exit::Failure);
            }
        }
        ProjectCommand::Ls { project, kind } => {
            let store = open(&project)?;
            let kinds: Vec<(&str, &str)> = [
                ("revisions", project::layout::REVISIONS_DIR),
                ("data", project::layout::DATA_DIR),
                ("views", project::layout::VIEWS_DIR),
                ("analyses", project::layout::ANALYSES_DIR),
                ("attempts", project::layout::ATTEMPTS_DIR),
                ("runs", project::layout::RUNS_DIR),
            ]
            .into_iter()
            .filter(|(name, _)| kind.as_deref().is_none_or(|k| k == *name))
            .collect();
            anyhow::ensure!(
                !kinds.is_empty(),
                "--kind is one of revisions, data, views, analyses, attempts, runs"
            );
            let mut listing = serde_json::Map::new();
            listing.insert("project".into(), serde_json::to_value(store.project())?);
            listing.insert(
                "refs".into(),
                serde_json::to_value(store.refs().map_err(anyhow::Error::msg)?)?,
            );
            for (name, dir) in kinds {
                let mut entries = Vec::new();
                for id in store.list_ids(dir).map_err(anyhow::Error::msg)? {
                    let (_, manifest) = store.manifest_by_id(&id).map_err(anyhow::Error::msg)?;
                    entries.push(manifest);
                }
                listing.insert(name.into(), serde_json::Value::Array(entries));
            }
            print(ctx, &serde_json::Value::Object(listing))?;
        }
        ProjectCommand::Show {
            project,
            id,
            payloads,
        } => {
            let store = open(&project)?;
            let id = store.resolve(&id).map_err(anyhow::Error::msg)?;
            let (kind, manifest) = store.manifest_by_id(&id).map_err(anyhow::Error::msg)?;
            if payloads {
                let digests = collect_digests(&manifest);
                let states: Vec<serde_json::Value> = digests
                    .into_iter()
                    .map(|digest| {
                        let state = store.payload_state(&digest);
                        serde_json::json!({"digest": digest, "state": state})
                    })
                    .collect();
                print(
                    ctx,
                    &serde_json::json!({"kind": kind, "manifest": manifest, "payloads": states}),
                )?;
            } else {
                print(ctx, &manifest)?;
            }
        }
    }
    Ok(Exit::Success)
}

/// Every `Digest`-shaped object in a manifest, in document order.
fn collect_digests(value: &serde_json::Value) -> Vec<project::Digest> {
    let mut out = Vec::new();
    fn walk(value: &serde_json::Value, out: &mut Vec<project::Digest>) {
        match value {
            serde_json::Value::Object(map) => {
                if let Ok(digest) = serde_json::from_value::<project::Digest>(value.clone()) {
                    if digest.validate().is_ok() {
                        out.push(digest);
                        return;
                    }
                }
                for child in map.values() {
                    walk(child, out);
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    walk(item, out);
                }
            }
            _ => {}
        }
    }
    walk(value, &mut out);
    out
}

/// The runtime policy the command resolves from a step's arguments, as the pretty JSON the
/// command records, through the CLI's own parser. `request_path` gives the file each request
/// role is passed as, so the parse sees a path where the command wants one.
fn resolve_policy(
    analysis: &StepAnalysis,
    request_path: &dyn Fn(&str) -> Option<PathBuf>,
) -> Result<Vec<u8>> {
    let argv = analysis_argv(
        analysis,
        Path::new("model.json"),
        Path::new("events.json"),
        request_path,
        Path::new("bundle"),
    );
    let cli = Cli::try_parse_from(&argv).map_err(|error| {
        anyhow::anyhow!(
            "the step's analysis does not parse as `mantra {}`: {}",
            analysis.command,
            error.render()
        )
    })?;
    let policy = super::runtime_policy_of(&cli)?
        .with_context(|| format!("`{}` records no runtime policy", analysis.command))?;
    Ok(serde_json::to_vec_pretty(&policy)?)
}

/// `mantra <command> MODEL EVENTS <flags> --request-role PATH... --bundle BUNDLE`.
fn analysis_argv(
    analysis: &StepAnalysis,
    model: &Path,
    events: &Path,
    request_path: &dyn Fn(&str) -> Option<PathBuf>,
    bundle: &Path,
) -> Vec<String> {
    let mut argv = vec![
        "mantra".to_string(),
        analysis.command.clone(),
        model.display().to_string(),
        events.display().to_string(),
    ];
    argv.extend(analysis.arguments.iter().cloned());
    for role in analysis.requests.keys() {
        if let Some(path) = request_path(role) {
            argv.push(format!("--{}", role.replace('_', "-")));
            argv.push(path.display().to_string());
        }
    }
    argv.push("--bundle".into());
    argv.push(bundle.display().to_string());
    argv
}

/// Where `mantra project submit` finds the `mantra` executable the job runs: `MANTRA_CLI`, then
/// this executable when it is `mantra` itself, then `PATH`. A language binding's process is not
/// `mantra`, which is why the variable comes first.
pub fn locate_mantra() -> Result<PathBuf> {
    locate_mantra_with(
        std::env::var_os("MANTRA_CLI"),
        std::env::current_exe().ok(),
        std::env::var_os("PATH"),
    )
}

/// `locate_mantra` over explicit inputs: the `MANTRA_CLI` value, the running executable and the
/// `PATH` value.
fn locate_mantra_with(
    configured: Option<std::ffi::OsString>,
    current_exe: Option<PathBuf>,
    search_path: Option<std::ffi::OsString>,
) -> Result<PathBuf> {
    let file = if cfg!(windows) {
        "mantra.exe"
    } else {
        "mantra"
    };
    let mut looked = Vec::new();
    if let Some(path) = configured {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Ok(path);
        }
        looked.push(format!("MANTRA_CLI={}", path.display()));
    }
    if let Some(exe) = current_exe {
        if exe.file_name().is_some_and(|n| n == file) {
            return Ok(exe);
        }
        looked.push(exe.display().to_string());
    }
    if let Some(paths) = search_path {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(file);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
        looked.push("PATH".into());
    }
    anyhow::bail!(
        "the mantra executable was not found ({}); set MANTRA_CLI or put `mantra` on PATH",
        looked.join(", ")
    )
}

fn jobs_root_kind(store: &Store, job_dir: &Path) -> JobsRootKind {
    let project_jobs = store.root().join(project::layout::JOBS_DIR);
    let under_project = absolute(job_dir)
        .parent()
        .map(|parent| {
            parent
                .canonicalize()
                .ok()
                .zip(project_jobs.canonicalize().ok())
                .is_some_and(|(a, b)| a == b)
        })
        .unwrap_or(false);
    if under_project {
        JobsRootKind::Project
    } else {
        JobsRootKind::User
    }
}

/// Submits a step (section 9): prepares the submission, writes the job request, runs the
/// command as a child of this process with the live feed and the run-record destination
/// injected, writes the supervisor and exit records as the supervisor contract has them, runs
/// the registrar and writes the receipt.
fn submit(
    ctx: &Ctx<'_>,
    step: &Path,
    rebind: Option<&Path>,
    jobs_root: Option<&Path>,
) -> Result<project::Attempt> {
    let source = if step.join("source").is_dir() {
        step.join("source")
    } else {
        step.to_path_buf()
    };
    let source = absolute(&source);
    let resolved = project::resolve_step(&source, rebind, &jobs::root::process_env)
        .map_err(anyhow::Error::msg)?;
    let store = &resolved.store;
    let recorder = recorder(ctx.frontend);
    let descriptor = &resolved.descriptor;
    let step_analysis: StepAnalysis =
        project::register::read_json_file(&source.join(&descriptor.inputs.analysis))
            .map_err(anyhow::Error::msg)?;
    step_analysis.validate().map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        BUNDLE_WRITING_COMMANDS.contains(&step_analysis.command.as_str()),
        "`{}` writes no run bundle; a step runs one of {}",
        step_analysis.command,
        BUNDLE_WRITING_COMMANDS.join(", ")
    );
    let request_file = |role: &str| step_analysis.requests.get(role).map(|f| source.join(f));
    let resolved_policy = resolve_policy(&step_analysis, &request_file)?;
    let submission = project::prepare_submission(
        &resolved,
        &resolved_policy,
        env!("CARGO_PKG_VERSION"),
        &recorder,
    )
    .map_err(anyhow::Error::msg)?;
    if submission.disposition == StepInputDisposition::NewRevision {
        project::refresh_origin(&resolved, &submission).map_err(anyhow::Error::msg)?;
    }

    // The job directory: its name is the attempt id.
    let root = jobs::jobs_root(jobs_root, Some(store.root()), &jobs::root::process_env);
    fs::create_dir_all(&root.path).with_context(|| format!("create {}", root.path.display()))?;
    let (job_id, job_dir) = {
        let mut salt = u64::from(std::process::id());
        loop {
            let id = JobId::new(&step_analysis.command, std::time::SystemTime::now(), salt);
            let dir = root.path.join(id.as_str());
            match fs::create_dir(&dir) {
                Ok(()) => break (id, dir),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    salt = salt.wrapping_add(0x9E37_79B9);
                }
                Err(error) => {
                    return Err(error).with_context(|| format!("create {}", dir.display()))
                }
            }
        }
    };
    let run_id = format!("run-{job_id}");
    let model_path = store.object_path(&submission.revision.model.digest);
    let events_path = store.object_path(&submission.view.effective.digest);
    let request_object = |role: &str| -> Option<PathBuf> {
        submission
            .analysis
            .requests
            .get(role)
            .map(|r| store.object_path(&r.digest))
    };
    let argv = analysis_argv(
        &step_analysis,
        &model_path,
        &events_path,
        &request_object,
        &job_dir.join("bundle"),
    );
    let request = JobRequest {
        schema_version: JOB_REQUEST_SCHEMA.into(),
        job_id: job_id.clone(),
        created_at: now(),
        argv: argv.clone(),
        cwd: source.display().to_string(),
        result: JobResult::RunRecord {
            project: store.root().display().to_string(),
            run_id: run_id.clone(),
        },
        submitted_by: Submitter {
            frontend: recorder.agent.frontend.clone(),
            pid: std::process::id(),
            hostname: jobs::state::local_hostname(),
        },
        project: Some(ProjectBinding {
            root: store.root().display().to_string(),
            analysis_id: submission.analysis.analysis_id.clone(),
        }),
    };
    write_json_atomically(&job_dir.join(jobs::record::REQUEST_FILE), &request)?;

    // The command, with the feed and the destination injected (docs/job-contract.md section 1).
    let executable = locate_mantra()?;
    let progress_file = job_dir.join(jobs::record::PROGRESS_FILE);
    let stdout = fs::File::create(job_dir.join(jobs::record::STDOUT_FILE))?;
    let stderr = fs::File::create(job_dir.join(jobs::record::STDERR_FILE))?;
    let mut child = std::process::Command::new(&executable);
    child
        .args(&argv[1..])
        .args([
            "--progress",
            "on",
            "--progress-format",
            "jsonl",
            "--progress-file",
        ])
        .arg(&progress_file)
        .args([
            "--progress-interval",
            "500ms",
            "--verbosity",
            "verbose",
            "--record-run",
        ])
        .arg(store.root())
        .args(["--attempt", job_id.as_str()])
        .current_dir(&source)
        .stdin(std::process::Stdio::null())
        .stdout(stdout)
        .stderr(stderr);
    let mut child = child
        .spawn()
        .with_context(|| format!("run {}", executable.display()))?;
    let supervisor = JobSupervisorRecord {
        schema_version: JOB_SUPERVISOR_SCHEMA.into(),
        supervisor_pid: std::process::id(),
        child_pid: child.id(),
        child_pgid: None,
        started_at: now(),
        hostname: jobs::state::local_hostname(),
        mantra_version: env!("CARGO_PKG_VERSION").into(),
    };
    write_json_atomically(&job_dir.join(jobs::record::SUPERVISOR_FILE), &supervisor)?;
    let status = child.wait().context("wait for the job's command")?;
    let mut tail = ProgressTail::new(1);
    let _ = tail.read_from(&progress_file);
    let outcome = match status.code() {
        Some(code) => jobs::ExitOutcome::Exited { code },
        None => {
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                jobs::ExitOutcome::Signaled {
                    signal: status.signal().unwrap_or(0),
                }
            }
            #[cfg(not(unix))]
            {
                jobs::ExitOutcome::Lost {
                    reason: "no exit code".into(),
                }
            }
        }
    };
    let exit = JobExit {
        schema_version: JOB_EXIT_SCHEMA.into(),
        ended_at: now(),
        outcome,
        cancelled: job_dir.join(jobs::record::CANCEL_FILE).exists(),
        result_present: request.result.is_present(),
        last_progress: tail.last_event.as_ref().map(LastProgress::of_event),
    };
    write_json_atomically(&job_dir.join(jobs::record::EXIT_FILE), &exit)?;

    // The registrar, then the receipt outside the copy boundary.
    let files = JobFiles::read(&job_dir);
    debug_assert!(files.exit.is_some());
    let attempt = project::record_attempt_from_job(
        store,
        &job_dir,
        match root.source {
            jobs::JobsRootSource::Project => JobsRootKind::Project,
            _ => JobsRootKind::User,
        },
        ctx.frontend.environment(),
    )
    .map_err(anyhow::Error::msg)?;
    let receipt = StepReceipt {
        schema_version: STEP_RECEIPT_SCHEMA.into(),
        project_id: store.project().project_id.clone(),
        attempt_id: attempt.attempt_id.clone(),
        analysis_id: submission.analysis.analysis_id.clone(),
        revision_id: submission.revision.revision_id.clone(),
        disposition: submission.disposition,
        submitted_at: request.created_at.clone(),
        job_dir: job_dir.display().to_string(),
    };
    project::write_receipt(&resolved, &receipt).map_err(anyhow::Error::msg)?;
    Ok(attempt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mantra_executable_is_found_by_variable_as_this_binary_or_on_path_else_named() {
        let dir = std::env::temp_dir().join(format!("mantra-locate-cli-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let on_path = dir.join("bin");
        fs::create_dir_all(&on_path).unwrap();
        let file = if cfg!(windows) {
            "mantra.exe"
        } else {
            "mantra"
        };
        let configured = dir.join("configured");
        fs::write(&configured, b"").unwrap();
        fs::write(on_path.join(file), b"").unwrap();
        let this = dir.join(file);
        let other = dir.join("not-mantra");
        let path_value = std::env::join_paths([dir.join("empty"), on_path.clone()]).unwrap();
        assert_eq!(
            locate_mantra_with(
                Some(configured.clone().into()),
                Some(this.clone()),
                Some(path_value.clone())
            )
            .unwrap(),
            configured
        );
        assert_eq!(
            locate_mantra_with(
                Some(dir.join("missing").into()),
                Some(this.clone()),
                Some(path_value.clone())
            )
            .unwrap(),
            this,
            "the running executable is taken by its name alone"
        );
        assert_eq!(
            locate_mantra_with(None, Some(other.clone()), Some(path_value)).unwrap(),
            on_path.join(file)
        );
        let error = locate_mantra_with(
            Some(dir.join("missing").into()),
            Some(other.clone()),
            Some(dir.join("empty").into()),
        )
        .unwrap_err()
        .to_string();
        for word in [
            "MANTRA_CLI=",
            "missing",
            "not-mantra",
            "PATH",
            "set MANTRA_CLI",
        ] {
            assert!(error.contains(word), "{error}");
        }
        assert!(locate_mantra_with(None, None, None)
            .unwrap_err()
            .to_string()
            .contains("not found ()"));
        let _ = fs::remove_dir_all(&dir);
    }
}
