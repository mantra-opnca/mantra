//! An analysis request being prepared (issue #189, the 11 November workflow comment, section
//! 4): the command, its inputs, the options given, where the result goes and the jobs root,
//! with the preview `mantra job submit --dry-run` prints for it. The workspace resolves nothing
//! itself: the preview is the CLI's, run in process, and a submission is `mantra job submit`,
//! run in process. Changing a setting changes this request, never the model or the data.

use crate::draft::run_cli;
use mantra_api::jobs::{list_jobs, RequestPreview};
use std::path::{Path, PathBuf};

/// The analysis commands with a palette command of their own, and the ones a project attempt
/// runs (`mantra project submit`).
pub const ANALYSES: [&str; 4] = ["fit", "simulate", "diagnostics", "evaluate-population"];

/// One argument a command requires beyond its model and events, as the catalog declares it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Needed {
    /// `--flag`, or `<NAME>` for a positional.
    pub word: String,
    pub positional: bool,
    /// The document kinds it reads, where the catalog names them.
    pub documents: Vec<String>,
}

/// A command a request can be made for, read from the command catalog
/// (`mantra.command-spec/v1alpha1`, the parser's own listing): no second list is kept here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Analysis {
    pub command: String,
    /// `--bundle` where the command writes one, else `--output`.
    pub destination: &'static str,
    /// What it requires beyond the model and the events, positionals first in their order.
    pub needs: Vec<Needed>,
}

fn catalog() -> &'static serde_json::Value {
    static CATALOG: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    CATALOG.get_or_init(mantra_cli::command_spec)
}

/// The commands a request can be made for: each takes a model and its events first and writes
/// its result with `--bundle` or `--output`, which is what the job contract asks of a command.
pub fn analyses() -> Vec<Analysis> {
    let commands = catalog()["commands"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    commands.iter().filter_map(analysis_of).collect()
}

fn analysis_of(entry: &serde_json::Value) -> Option<Analysis> {
    let name = entry["name"].as_str()?;
    // A leaf of a group (`project init`) and a command that takes over the terminal are not
    // analyses a job runs.
    if name.contains(' ') || entry["interactive"].as_bool() == Some(true) {
        return None;
    }
    let arguments = entry["arguments"].as_array()?;
    let mut positionals: Vec<&serde_json::Value> = arguments
        .iter()
        .filter(|a| a["positional"].as_u64().is_some())
        .collect();
    positionals.sort_by_key(|a| a["positional"].as_u64());
    let ids: Vec<&str> = positionals
        .iter()
        .filter_map(|a| a["id"].as_str())
        .collect();
    if ids.first() != Some(&"model") || ids.get(1) != Some(&"events") {
        return None;
    }
    let has = |long: &str| arguments.iter().any(|a| a["long"].as_str() == Some(long));
    let destination = if has("bundle") {
        "--bundle"
    } else if has("output") {
        "--output"
    } else {
        return None;
    };
    let documents = |a: &serde_json::Value| -> Vec<String> {
        a["documents"]
            .as_array()
            .map(|d| {
                d.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };
    let mut needs: Vec<Needed> = positionals
        .iter()
        .skip(2)
        .filter(|a| a["required"].as_bool() == Some(true))
        .map(|a| Needed {
            word: format!("<{}>", a["value_name"].as_str().unwrap_or("VALUE")),
            positional: true,
            documents: documents(a),
        })
        .collect();
    needs.extend(
        arguments
            .iter()
            .filter(|a| a["positional"].is_null() && a["required"].as_bool() == Some(true))
            .filter_map(|a| {
                Some(Needed {
                    word: format!("--{}", a["long"].as_str()?),
                    positional: false,
                    documents: documents(a),
                })
            })
            .filter(|n| n.word != "--bundle" && n.word != "--output"),
    );
    Some(Analysis {
        command: name.to_string(),
        destination,
        needs,
    })
}

/// The analysis named `command`, or why a request is not made for it.
pub fn analysis(command: &str) -> Result<Analysis, String> {
    let all = analyses();
    if let Some(found) = all.iter().find(|a| a.command == command) {
        return Ok(found.clone());
    }
    let known = catalog()["commands"]
        .as_array()
        .is_some_and(|c| c.iter().any(|e| e["name"].as_str() == Some(command)));
    Err(if known {
        format!(
            "a request is made for a command that reads a model and its events and writes --bundle or --output; `mantra {command}` is not one"
        )
    } else {
        format!(
            "`{command}` is not a mantra command; a request is made for {}",
            all.iter()
                .map(|a| a.command.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    })
}

/// Where a request's result goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Destination {
    /// `--bundle` or `--output`.
    pub flag: String,
    pub path: PathBuf,
    /// Chosen by the workspace rather than set.
    pub chosen: bool,
}

/// Where a request goes: a one-off job, or an attempt of a project's revision on one of its
/// views, recorded by the project (`mantra project new-step` and `project submit`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    OneOff,
    Project {
        project: PathBuf,
        revision: String,
        view: String,
    },
}

/// A submission made from this request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Submitted {
    pub job_id: String,
    pub directory: PathBuf,
    /// The argument vector it was submitted with.
    pub argv: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Request {
    pub command: String,
    /// The command as the catalog declares it: what it requires and where its result goes.
    pub analysis: Analysis,
    pub target: Target,
    /// The model and the events, then the command's further positionals, as paths.
    pub inputs: Vec<PathBuf>,
    /// Each option with its values, in the order set.
    pub options: Vec<(String, Vec<String>)>,
    pub destination: Destination,
    pub jobs_root: PathBuf,
    /// The artifact the request was made from, by name.
    pub source: String,
    pub preview: Result<RequestPreview, String>,
    /// The same command previewed with no option set: what each setting is by default.
    pub baseline: Option<RequestPreview>,
    pub submitted: Vec<Submitted>,
    /// The execution profile of the site the request is submitted to; none runs it here.
    pub profile: Option<PathBuf>,
}

/// `--flag` for `flag` or `--flag`.
pub fn flag_word(word: &str) -> String {
    if word.starts_with("--") {
        word.to_string()
    } else {
        format!("--{word}")
    }
}

impl Request {
    pub fn new(
        command: &str,
        inputs: Vec<PathBuf>,
        jobs_root: PathBuf,
        source: String,
    ) -> Result<Self, String> {
        let analysis = analysis(command)?;
        let stem = inputs
            .first()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().replace(".model", ""))
            .unwrap_or_else(|| "run".into());
        let results = jobs_root
            .parent()
            .map(|p| p.join("results"))
            .unwrap_or_else(|| jobs_root.join("results"));
        let mut request = Self {
            command: command.to_string(),
            target: Target::OneOff,
            inputs,
            options: Vec::new(),
            destination: Destination {
                flag: analysis.destination.into(),
                path: PathBuf::new(),
                chosen: true,
            },
            analysis,
            jobs_root,
            source,
            preview: Err("not previewed yet".into()),
            baseline: None,
            submitted: Vec::new(),
            profile: None,
        };
        request.destination.path = request.free_destination(&results, &stem);
        Ok(request)
    }

    /// What the command requires that the request does not hold yet.
    pub fn missing(&self) -> Vec<&Needed> {
        let positionals = self.inputs.len().saturating_sub(2);
        self.analysis
            .needs
            .iter()
            .filter(|n| n.positional)
            .skip(positionals)
            .chain(
                self.analysis
                    .needs
                    .iter()
                    .filter(|n| !n.positional && !self.options.iter().any(|(f, _)| *f == n.word)),
            )
            .collect()
    }

    /// A request for an attempt of `revision` on `view` in `project`: the model and the data are
    /// the store's own objects, the paths `project submit` names for its command, so the
    /// preview resolves exactly what the attempt will run.
    pub fn for_project(
        command: &str,
        project: &Path,
        revision: &str,
        view: &str,
    ) -> Result<Self, String> {
        use mantra_api::project::Store;
        if !ANALYSES.contains(&command) {
            return Err(format!(
                "a project attempt runs {}; `{command}` is not one (`project LEAF` runs the project's other commands)",
                ANALYSES.join(", ")
            ));
        }
        let store = Store::open(project).map_err(|e| e.to_string())?;
        let revision = store
            .resolve(revision)
            .and_then(|id| store.revision(&id))
            .map_err(|e| format!("revision {revision}: {e}"))?;
        let view = store
            .resolve(view)
            .and_then(|id| store.view(&id))
            .map_err(|e| format!("view {view}: {e}"))?;
        let model = store.object_path(&revision.model.digest);
        let events = store
            .payload_path(&view.effective.digest)
            .map_err(|e| format!("view {}: {e}", view.view_id))?;
        let jobs_root = store.root().join(mantra_api::project::layout::JOBS_DIR);
        let mut request = Self::new(
            command,
            vec![model, events],
            jobs_root.clone(),
            format!(
                "revision {} on view {}",
                short(&revision.revision_id),
                short(&view.view_id)
            ),
        )?;
        request.target = Target::Project {
            project: store.root().to_path_buf(),
            revision: revision.revision_id.clone(),
            view: view.view_id.clone(),
        };
        // The attempt's result is its run record; the command's own `--bundle` is the job's.
        request.destination.path = jobs_root.join("ATTEMPT").join("bundle");
        Ok(request)
    }

    /// `<results>/<command>-<stem>-<n>` for the first `n` where nothing is, nor was submitted.
    fn free_destination(&self, results: &Path, stem: &str) -> PathBuf {
        let extension = if self.destination.flag == "--output" {
            ".json"
        } else {
            ""
        };
        (1..)
            .map(|n| results.join(format!("{}-{stem}-{n}{extension}", self.command)))
            .find(|p| {
                !p.exists()
                    && !self
                        .submitted
                        .iter()
                        .any(|s| s.argv.iter().any(|a| Path::new(a) == p))
            })
            .expect("an unbounded range")
    }

    /// The palette words that make this request: `fit`, or `request vpc` for a command with
    /// no palette command of its own.
    pub fn command_line(&self) -> String {
        if ANALYSES.contains(&self.command.as_str()) {
            self.command.clone()
        } else {
            format!("request {}", self.command)
        }
    }

    /// The command's argument vector, without `mantra`.
    pub fn argv(&self) -> Vec<String> {
        let mut argv = vec![self.command.clone()];
        argv.extend(self.inputs.iter().map(|p| p.display().to_string()));
        for (flag, values) in &self.options {
            argv.push(flag.clone());
            argv.extend(values.iter().cloned());
        }
        argv.push(self.destination.flag.clone());
        argv.push(self.destination.path.display().to_string());
        argv
    }

    /// Runs the CLI's own dry run over the request.
    pub fn refresh(&mut self) {
        let words = vec![
            "job".to_string(),
            "submit".into(),
            "--jobs-root".into(),
            self.jobs_root.display().to_string(),
            "--dry-run".into(),
            "--".into(),
        ];
        let preview = |argv: Vec<String>| {
            let mut words = words.clone();
            words.extend(argv);
            run_cli(&words).and_then(|out| {
                serde_json::from_str::<RequestPreview>(&out)
                    .map_err(|e| format!("the preview did not read: {e}"))
            })
        };
        self.preview = preview(self.argv());
        if self.baseline.is_none() {
            self.baseline = if self.options.is_empty() {
                self.preview.as_ref().ok().cloned()
            } else {
                preview(self.clone_without_options().argv()).ok()
            };
        }
    }

    fn clone_without_options(&self) -> Self {
        Self {
            command: self.command.clone(),
            analysis: self.analysis.clone(),
            target: self.target.clone(),
            inputs: self.inputs.clone(),
            // What the command requires stays: without it there is no baseline to read.
            options: self
                .options
                .iter()
                .filter(|(flag, _)| self.analysis.needs.iter().any(|n| n.word == *flag))
                .cloned()
                .collect(),
            destination: self.destination.clone(),
            jobs_root: self.jobs_root.clone(),
            source: self.source.clone(),
            preview: Err(String::new()),
            baseline: None,
            submitted: Vec::new(),
            profile: None,
        }
    }

    /// What `flag` is when it is not given: its declared default, or the value the command
    /// resolved for it with nothing set.
    pub fn default_of(&self, flag: &str) -> Option<String> {
        let baseline = self.baseline.as_ref()?;
        if let Some(setting) = baseline.settings.iter().find(|s| s.flag == flag) {
            if !setting.value.is_empty() {
                return Some(setting.value.join(" "));
            }
        }
        let fit = baseline.fit.as_ref()?;
        match flag {
            "--max-iterations" => Some(fit.max_iterations.to_string()),
            "--optimizer" => Some(fit.optimizer.clone()),
            _ => None,
        }
    }

    /// Sets an option (or the destination) to `values`, replacing what it was.
    pub fn set(&mut self, flag: &str, values: Vec<String>) -> Result<String, String> {
        let flag = flag_word(flag);
        if matches!(flag.as_str(), "--bundle" | "--output") && self.target != Target::OneOff {
            return Err(format!(
                "set {flag}: a project attempt's result is its run record in the project"
            ));
        }
        if matches!(flag.as_str(), "--bundle" | "--output") {
            let [path] = values.as_slice() else {
                return Err(format!("set {flag}: one path is needed"));
            };
            self.destination = Destination {
                flag,
                path: PathBuf::from(path),
                chosen: false,
            };
            return Ok(format!(
                "the result goes to {} ({})",
                path, self.destination.flag
            ));
        }
        if matches!(
            flag.as_str(),
            "--progress" | "--progress-file" | "--progress-format" | "--progress-interval"
        ) {
            return Err(format!(
                "set {flag}: a job's status flags are the supervisor's, never the request's"
            ));
        }
        let shown = if values.is_empty() {
            flag.clone()
        } else {
            format!("{flag} {}", values.join(" "))
        };
        match self.options.iter_mut().find(|(f, _)| *f == flag) {
            Some((_, old)) => *old = values,
            None => self.options.push((flag, values)),
        }
        Ok(format!("set {shown}"))
    }

    pub fn unset(&mut self, flag: &str) -> Result<String, String> {
        let flag = flag_word(flag);
        let before = self.options.len();
        self.options.retain(|(f, _)| *f != flag);
        if self.options.len() == before {
            return Err(format!("unset: {flag} is not set (a default is not unset)"));
        }
        Ok(format!("{flag} is back to its default"))
    }

    /// The submission of exactly this argument vector, where one was made.
    pub fn submitted_as_is(&self, argv: &[String]) -> Option<&Submitted> {
        self.submitted.iter().find(|s| s.argv == argv)
    }

    /// A fresh destination for another attempt, where the workspace chose the last one.
    pub fn next_destination(&mut self) -> Result<String, String> {
        if !self.destination.chosen {
            return Err(format!(
                "the result path {} is the earlier attempt's; `set {} PATH` names another",
                self.destination.path.display(),
                self.destination.flag
            ));
        }
        let results = self
            .destination
            .path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        let name = self
            .destination
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let stem = name
            .strip_prefix(&format!("{}-", self.command))
            .and_then(|rest| rest.rsplit_once('-').map(|(stem, _)| stem.to_string()))
            .unwrap_or(name);
        self.destination.path = self.free_destination(&results, &stem);
        Ok(format!(
            "this attempt's result goes to {}",
            self.destination.path.display()
        ))
    }

    /// Submits the request with `mantra job submit`, run by `mantra` (the executable the job's
    /// supervisor will be). Where the acknowledgement fails the jobs root is searched for a job
    /// holding this exact request before anything is said about it, and such a job is reported,
    /// never submitted again.
    pub fn submit(
        &mut self,
        mantra: &Path,
        argv: Vec<String>,
    ) -> Result<(Submitted, Option<String>), String> {
        if let Target::Project {
            project,
            revision,
            view,
        } = self.target.clone()
        {
            return self.submit_to_project(mantra, argv, &project, &revision, &view);
        }
        let mut words = vec![
            "job".to_string(),
            "submit".into(),
            "--jobs-root".into(),
            self.jobs_root.display().to_string(),
        ];
        if let Some(profile) = &self.profile {
            words.push("--profile".into());
            words.push(profile.display().to_string());
        }
        words.push("--".into());
        words.extend(self.argv());
        let known: Vec<String> = self.submitted.iter().map(|s| s.job_id.clone()).collect();
        let acknowledged = std::process::Command::new(mantra)
            .args(&words)
            .stdin(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("{} did not start: {e}", mantra.display()))
            .and_then(|output| {
                let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
                if output.status.success() {
                    Ok(stdout)
                } else {
                    Err(String::from_utf8_lossy(&output.stderr)
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .trim_start_matches("Error: ")
                        .to_string())
                }
            })
            .and_then(|out| {
                let status: mantra_api::jobs::JobStatus = serde_json::from_str(&out)
                    .map_err(|e| format!("the job status did not read: {e}"))?;
                let request = status
                    .request
                    .ok_or_else(|| "the job status has no request".to_string())?;
                Ok((
                    request.job_id.as_str().to_string(),
                    PathBuf::from(status.directory),
                ))
            });
        let (outcome, note) = match acknowledged {
            Ok((job_id, directory)) => (
                Submitted {
                    job_id,
                    directory,
                    argv,
                },
                None,
            ),
            Err(error) => {
                let found = list_jobs(&self.jobs_root).ok().and_then(|jobs| {
                    jobs.into_iter().find(|job| {
                        job.request.as_ref().is_some_and(|r| {
                            r.argv.get(1..) == Some(&argv[..])
                                && !known.contains(&r.job_id.as_str().to_string())
                        })
                    })
                });
                match found {
                    Some(job) => {
                        let request = job.request.expect("found by its request");
                        (
                            Submitted {
                                job_id: request.job_id.as_str().to_string(),
                                directory: PathBuf::from(job.directory),
                                argv,
                            },
                            Some(format!(
                                "the acknowledgement failed ({error}), but this request is in the jobs root; nothing was submitted again"
                            )),
                        )
                    }
                    None => return Err(error),
                }
            }
        };
        self.submitted.push(outcome.clone());
        Ok((outcome, note))
    }

    /// `mantra project new-step` (in process: it writes the step's directory) then `mantra
    /// project submit --step` (run by `mantra`, whose supervisor runs the attempt). The step's
    /// receipt is the project's own acknowledgement: where the submission's output is lost,
    /// a receipt in the step says the attempt was made, and nothing is submitted again.
    fn submit_to_project(
        &mut self,
        mantra: &Path,
        argv: Vec<String>,
        project: &Path,
        revision: &str,
        view: &str,
    ) -> Result<(Submitted, Option<String>), String> {
        let steps = project.join(mantra_api::project::layout::STEPS_DIR);
        let name = (1..)
            .map(|n| format!("ui-{}-{n}", self.command))
            .find(|name| !steps.join(name).exists())
            .expect("an unbounded range");
        let mut words = vec![
            "project".to_string(),
            "new-step".into(),
            "--project".into(),
            project.display().to_string(),
            name.clone(),
            "--revision".into(),
            revision.to_string(),
            "--view".into(),
            view.to_string(),
            "--command".into(),
            self.command.clone(),
            "--".into(),
        ];
        for (flag, values) in &self.options {
            words.push(flag.clone());
            words.extend(values.iter().cloned());
        }
        let created = run_cli(&words).map_err(|e| format!("project new-step: {e}"))?;
        let step = serde_json::from_str::<serde_json::Value>(&created)
            .ok()
            .and_then(|v| v["step"].as_str().map(PathBuf::from))
            .ok_or_else(|| format!("project new-step printed no step: {created}"))?;
        let output = std::process::Command::new(mantra)
            .args(["project", "submit", "--step"])
            .arg(&step)
            .stdin(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("{} did not start: {e}", mantra.display()));
        let receipt_of = |text: &str| {
            serde_json::from_str::<mantra_api::project::StepReceipt>(text)
                .map_err(|e| format!("the step receipt did not read: {e}"))
        };
        let acknowledged = output.and_then(|output| {
            if output.status.success() {
                receipt_of(&String::from_utf8_lossy(&output.stdout))
            } else {
                Err(String::from_utf8_lossy(&output.stderr)
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .trim_start_matches("Error: ")
                    .to_string())
            }
        });
        let (receipt, note) = match acknowledged {
            Ok(receipt) => (receipt, None),
            Err(error) => {
                let written = std::fs::read_dir(step.join("output"))
                    .ok()
                    .and_then(|entries| {
                        entries
                            .flatten()
                            .find(|e| e.file_name().to_string_lossy().starts_with("receipt-"))
                    })
                    .and_then(|entry| std::fs::read_to_string(entry.path()).ok())
                    .and_then(|text| receipt_of(&text).ok());
                match written {
                    Some(receipt) => (
                        receipt,
                        Some(format!(
                            "the acknowledgement failed ({error}), but the step's receipt records the attempt; nothing was submitted again"
                        )),
                    ),
                    None => return Err(error),
                }
            }
        };
        let submitted = Submitted {
            job_id: receipt.attempt_id.clone(),
            directory: PathBuf::from(&receipt.job_dir),
            argv,
        };
        self.submitted.push(submitted.clone());
        let mut note = note.unwrap_or_default();
        if receipt.revision_id != revision {
            note = format!(
                "{note}{}the step's model differed from revision {revision}: the project recorded {}",
                if note.is_empty() { "" } else { "; " },
                receipt.revision_id
            );
        }
        Ok((submitted, (!note.is_empty()).then_some(note)))
    }

    /// The request page.
    pub fn text(&self, glyphs: bool) -> String {
        let dot = if glyphs { "·" } else { "-" };
        let mut out = Vec::new();
        let mut push = |line: String| out.push(line);
        push(format!(
            "REQUEST {dot} {} {dot} from {}",
            self.command, self.source
        ));
        let preview = match &self.preview {
            Ok(preview) => preview,
            Err(error) => {
                push(String::new());
                push(format!("the preview failed: {error}"));
                // What the command requires and the request does not hold, as the catalog
                // declares it: the way from here to a preview.
                let missing = self.missing();
                if !missing.is_empty() {
                    push(String::new());
                    push(format!("`mantra {}` NEEDS", self.command));
                    for need in missing {
                        let reads = if need.documents.is_empty() {
                            String::new()
                        } else {
                            format!("   (a {} document)", need.documents.join(" or "))
                        };
                        push(if need.positional {
                            format!(
                                "  {}{reads}: `{} PATH` again with it after the command",
                                need.word,
                                self.command_line()
                            )
                        } else {
                            format!("  {} PATH{reads}: `set {} PATH`", need.word, need.word)
                        });
                    }
                }
                return out.join("\n");
            }
        };
        let status = match preview.status {
            mantra_api::jobs::PreviewStatus::Ready => "ready: `submit` submits it",
            mantra_api::jobs::PreviewStatus::Refused => "refused: it cannot be submitted",
        };
        push(format!("status       {status}"));
        push(format!("checked      {}", preview.checked));
        let mut command = preview.argv[1..].join(" ");
        if self.target != Target::OneOff {
            // The attempt's bundle is written in its own job directory, named when it is made.
            command = command.replace(
                &self.destination.path.display().to_string(),
                "<the attempt's job directory>/bundle",
            );
        }
        push(format!("command      mantra {command}"));
        // What this request changes, first: everything else is the command's default.
        let project = self.target != Target::OneOff;
        push(String::new());
        if self.options.is_empty() {
            push("CHANGED FROM THE DEFAULTS: nothing (`set --FLAG VALUE` changes one)".into());
        } else {
            push("CHANGED FROM THE DEFAULTS".into());
            for (flag, values) in &self.options {
                push(format!(
                    "  {flag} {}{}",
                    values.join(" "),
                    match self.default_of(flag) {
                        _ if self.analysis.needs.iter().any(|n| n.word == *flag) =>
                            "   (required by the command)".into(),
                        Some(default) => format!("   (default {default})"),
                        None => "   (not given by default)".into(),
                    }
                ));
            }
        }
        if !project {
            push(format!(
                "  {} {}{}",
                self.destination.flag,
                self.destination.path.display(),
                if self.destination.chosen {
                    "   (the result's path, chosen by the workspace)"
                } else {
                    "   (the result's path)"
                }
            ));
        }
        if !preview.refusals.is_empty() {
            push(String::new());
            push("REFUSED".into());
            for refusal in &preview.refusals {
                push(format!("  {refusal}"));
            }
        }
        push(String::new());
        push("INPUTS".into());
        for input in &preview.inputs {
            push(format!("  {:<10} {}", input.role, input.path));
            let mut facts = Vec::new();
            if let Some(sha) = &input.sha256 {
                facts.push(format!("sha256 {}", &sha[..12.min(sha.len())]));
            }
            if let Some(identity) = &input.identity {
                facts.push(format!("identity {}", &identity[..12.min(identity.len())]));
            }
            if let Some(detail) = &input.detail {
                facts.push(detail.clone());
            }
            if !facts.is_empty() {
                push(format!("  {:<10} {}", "", facts.join(&format!(" {dot} "))));
            }
        }
        if let Some(fit) = &preview.fit {
            push(String::new());
            push("FIT, AS IT RESOLVED".into());
            let base = self.baseline.as_ref().and_then(|b| b.fit.as_ref());
            // `(default)` where the value is the one the command resolves with nothing set.
            let mark = |value: String, default: Option<String>| match default {
                Some(default) if default == value => format!("{value} (default)"),
                Some(default) => format!("{value} (changed here; default {default})"),
                None => value,
            };
            push(format!(
                "  objective        {}",
                mark(fit.objective.clone(), base.map(|b| b.objective.clone()))
            ));
            push(format!(
                "  optimizer        {}",
                mark(fit.optimizer.clone(), base.map(|b| b.optimizer.clone()))
            ));
            push(format!(
                "  latent structure {} (the model's)",
                fit.latent_structure
            ));
            push(format!(
                "  max iterations   {}",
                mark(
                    fit.max_iterations.to_string(),
                    base.map(|b| b.max_iterations.to_string())
                )
            ));
            push(
                "                   a budget, not a measure of progress: a fit that reaches it without meeting its convergence test is reported not converged"
                    .into(),
            );
            push(format!(
                "  held             {}",
                if fit.held.is_some() {
                    "a held-parameter request"
                } else {
                    "nothing held"
                }
            ));
            push(format!(
                "  prior            {}",
                if fit.population_prior.is_some() {
                    "a population prior (a MAP estimate)"
                } else {
                    "none"
                }
            ));
            // A penalized fit (issue #368); the row is absent for every other fit.
            if let Some(penalty) = fit
                .configuration
                .get("group_lasso")
                .filter(|request| !request.is_null())
            {
                push(format!(
                    "  penalty          group LASSO, lambda {} over {} groups (a penalized \
                     estimate, not a marginal fit)",
                    penalty.get("lambda").cloned().unwrap_or_default(),
                    penalty
                        .get("groups")
                        .and_then(|groups| groups.as_array())
                        .map_or(0, Vec::len)
                ));
            }
            push(format!("  uncertainty      {}", fit.uncertainty));
            if let Some(stopping) = fit.configuration.get("stopping") {
                push(format!("  stopping         {stopping}"));
            }
            for key in ["covariance_pivot_floor", "conditional_hessian_flag_below"] {
                match fit.configuration.get(key) {
                    Some(serde_json::Value::Null) | None => {
                        push(format!("  {:<31} default", key.replace('_', " ")))
                    }
                    Some(value) => push(format!("  {:<31} {value}", key.replace('_', " "))),
                }
            }
            // Shown only where it was declared (issue #502): the default is the refusal.
            if fit
                .configuration
                .get("allow_fewer_subjects_than_omega_coordinates")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
            {
                push("  fewer subjects than Omega coordinates  declared".into());
            }
        }
        push(String::new());
        push("RESULT".into());
        match &self.target {
            Target::OneOff => {
                push(format!(
                    "  {} {}{}",
                    self.destination.flag,
                    self.destination.path.display(),
                    if self.destination.chosen {
                        " (chosen by the workspace; `set --bundle PATH` names another)"
                    } else {
                        ""
                    }
                ));
                push(format!("  expected   {}", preview.expected_artifact));
            }
            Target::Project {
                project,
                revision,
                view,
            } => {
                push(format!(
                    "  an attempt in the project {}, recorded as a run record",
                    project.display()
                ));
                push(format!("  revision   {revision}"));
                push(format!("  view       {view}"));
                push("  submitted  `project new-step`, then `project submit --step`".into());
            }
        }
        push(format!("  jobs root  {}", preview.jobs_root));
        if let Some(profile) = &self.profile {
            push(format!(
                "  runs at    the site {} describes (`sync` brings it back, `retrieve` its result)",
                profile.display()
            ));
        }
        if let Some(policy) = &preview.runtime_policy {
            push(String::new());
            push("RUNTIME POLICY (not the model, not the request's science)".into());
            let threads = policy
                .get("num_threads")
                .filter(|v| !v.is_null())
                .map(|v| v.to_string())
                .unwrap_or_else(|| "default".into());
            push(format!("  threads    {threads}"));
            let mode = policy
                .get("execution")
                .and_then(|e| e.get("numerical_mode"))
                .map(|m| m.to_string())
                .unwrap_or_else(|| "strict (default)".into());
            push(format!("  numerical  {mode}"));
        }
        let defaults: Vec<_> = preview.settings.iter().filter(|s| s.default).collect();
        push(String::new());
        push(format!("AT THEIR DEFAULTS ({})", defaults.len()));
        for setting in &defaults {
            push(format!(
                "  {:<34} {}",
                setting.flag,
                if setting.value.is_empty() {
                    "(not given: the command resolves it; the fit's resolved values are above)"
                        .to_string()
                } else {
                    setting.value.join(" ")
                }
            ));
        }
        let notices: Vec<&String> = preview
            .notices
            .iter()
            .filter(|n| !(project && n.contains("does not exist yet")))
            .collect();
        if !notices.is_empty() {
            push(String::new());
            push("NOTICES".into());
            for notice in notices {
                push(format!("  {notice}"));
            }
        }
        if !self.submitted.is_empty() {
            push(String::new());
            push("SUBMITTED FROM THIS REQUEST".into());
            for submitted in &self.submitted {
                push(format!(
                    "  {}  {}",
                    submitted.job_id,
                    submitted.directory.display()
                ));
            }
        }
        push(String::new());
        push(format!(
            "set FLAG [VALUE...] {dot} unset FLAG {dot} submit {dot} submit again (a new attempt) {dot} request (this page)"
        ));
        out.join("\n")
    }
}

/// An id without its kind, cut to twelve characters.
fn short(id: &str) -> String {
    let bare = id.split_once(':').map_or(id, |(_, rest)| rest);
    bare.chars().take(12).collect()
}
