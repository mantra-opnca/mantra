//! Bindings, analysis requests and submissions.

use super::*;

impl App {
    /// `bind SOURCE PROFILE [DEFINITIONS]` previews a binding in memory; `bind save EVENTS
    /// [REPORT]` writes what the preview shows, through the CLI's own `bind-data`.
    pub(super) fn bind_command(&mut self, argument: &str) -> Result<String, String> {
        let words = crate::command::split_arguments(argument).map_err(|e| format!("bind: {e}"))?;
        if words.first().map(String::as_str) == Some("save") {
            let Some(binding) = self.selected_entry().and_then(|e| e.binding()) else {
                return Err("bind save: the selected artifact is not a data binding".into());
            };
            if !binding.bound() {
                return Err(
                    "bind save: the binding failed, so there are no events to write".into(),
                );
            }
            let Some(events) = words.get(1).map(|w| expand_home(w)) else {
                return Err("bind save: the events file to write is needed".into());
            };
            let report = words.get(2).map(|w| expand_home(w));
            if let Some(extra) = words.get(3) {
                return Err(format!("bind save: {extra} is one path too many"));
            }
            for path in std::iter::once(&events).chain(report.iter()) {
                if path.exists() {
                    return Err(format!(
                        "bind save: {} exists and is not overwritten; name a path where nothing is",
                        path.display()
                    ));
                }
            }
            let mut argv = vec![
                "bind-data".to_string(),
                binding.source_path.display().to_string(),
                "--binding".into(),
                binding.profile_path.display().to_string(),
                "--output".into(),
                events.display().to_string(),
            ];
            if let Some(report) = &report {
                argv.extend(["--report-output".into(), report.display().to_string()]);
            }
            if let Some(definitions) = &binding.definitions_path {
                argv.extend([
                    "--unit-definitions".into(),
                    definitions.display().to_string(),
                ]);
            }
            let records = binding.report.canonical_record_count;
            crate::draft::run_cli(&argv).map_err(|e| format!("bind save: {e}"))?;
            return Ok(format!(
                "bind save: wrote {records} canonical records to {}{}",
                events.display(),
                match &report {
                    Some(report) => format!(" and the binding report to {}", report.display()),
                    None => String::new(),
                }
            ));
        }
        let paths: Vec<PathBuf> = words.iter().map(|w| expand_home(w)).collect();
        let (Some(source), Some(profile)) = (paths.first(), paths.get(1)) else {
            return Err(
                "bind: a source CSV and its binding profile are needed (bind SOURCE.csv PROFILE)"
                    .into(),
            );
        };
        if let Some(missing) = paths.iter().find(|p| !p.exists()) {
            return Err(format!("bind: {} does not exist", missing.display()));
        }
        if !source
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("csv"))
        {
            return Err(format!(
                "bind: {} is not a .csv source; the source comes first, then its profile",
                source.display()
            ));
        }
        if !crate::open::is_schema(profile, "mantra.data-binding/") {
            return Err(format!(
                "bind: {} is not a mantra.data-binding profile",
                profile.display()
            ));
        }
        match paths.get(2) {
            Some(definitions)
                if !crate::open::is_schema(definitions, "mantra.unit-definitions/") =>
            {
                return Err(format!(
                    "bind: {} is not a mantra.unit-definitions document",
                    definitions.display()
                ));
            }
            _ => {}
        }
        if let Some(extra) = paths.get(3) {
            return Err(format!("bind: {} is one path too many", extra.display()));
        }
        let before = self.opened.len();
        let kept = self.kept();
        self.opened.extend(open_paths(&paths));
        self.paths.extend(paths);
        self.stamp_files(false);
        self.selected = before.min(self.opened.len().saturating_sub(1));
        let notes = self.after_selection(Some(kept), true);
        let status = match self.selected_entry().and_then(|e| e.binding()) {
            Some(b) if b.bound() => format!(
                "bind: {} source rows became {} canonical records ({}); a preview, `bind save EVENTS` writes it",
                b.report.source_record_count,
                b.report.canonical_record_count,
                b.report
                    .state_counts
                    .iter()
                    .map(|(state, count)| format!("{count} {state}"))
                    .collect::<Vec<_>>()
                    .join(", "),
            ),
            Some(b) => {
                return Err(format!(
                    "bind: refused, no events: {}",
                    b.report
                        .diagnostics
                        .first()
                        .map(|d| d.message.as_str())
                        .unwrap_or("unknown binding failure")
                ))
            }
            None => return Err("bind: the source did not open".into()),
        };
        Ok(with_notes(status, &notes))
    }

    /// The selected job's directory, where it runs at another site.
    pub fn selected_remote_job(&self) -> Option<PathBuf> {
        let (dir, files) = self.selected_entry()?.job()?;
        files.remote.as_ref().map(|_| dir.to_path_buf())
    }

    pub(super) fn reread_selected_job(&mut self) {
        if let Some(progress) = self
            .opened
            .get_mut(self.selected)
            .and_then(|e| e.progress_mut())
        {
            progress.poll();
            progress.reread_job();
        }
    }

    /// Runs `mantra ARGS` (the executable a submission runs): what it printed on stdout and
    /// its warnings, or its refusal.
    pub(super) fn run_mantra(&self, args: &[&str]) -> Result<(String, String), String> {
        let mantra = self.mantra.clone()?;
        let output = std::process::Command::new(&mantra)
            .args(args)
            .stdin(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("{} did not start: {e}", mantra.display()))?;
        let stderr = String::from_utf8_lossy(&output.stderr)
            .lines()
            .map(|l| {
                l.trim_start_matches("warning: ")
                    .trim_start_matches("Error: ")
            })
            .collect::<Vec<_>>()
            .join("\n");
        if output.status.success() {
            Ok((String::from_utf8_lossy(&output.stdout).into_owned(), stderr))
        } else {
            Err(format!(
                "{}: {}",
                args[..2].join(" "),
                stderr.replace('\n', "; ")
            ))
        }
    }

    /// The model and events files the selected artifact names, for a request.
    pub(super) fn request_inputs(&self) -> Result<(Vec<PathBuf>, String), String> {
        let entry = self
            .selected_entry()
            .ok_or_else(|| "nothing is opened: open a model and its events first".to_string())?;
        let absolute = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
        match entry {
            Opened::ModelEvents(m) => Ok((
                vec![absolute(&m.model_path), absolute(&m.events_path)],
                entry.name(),
            )),
            Opened::Bundle(b) if b.origin == crate::open::BundleOrigin::Directory => Ok((
                vec![
                    absolute(&b.path.join(&b.manifest.model.path)),
                    absolute(&b.path.join(&b.manifest.events.path)),
                ],
                entry.name(),
            )),
            Opened::Bundle(_) => Err(
                "a project run's analysis is submitted to its project: `fit revision` (from the run) records it as a project attempt".into(),
            ),
            Opened::Binding(_) => Err(
                "a job reads files: `bind save EVENTS` writes the bound events, then open the model with them".into(),
            ),
            // A job of an analysis names its model and events in its request.
            Opened::Progress(p) => {
                let argv = p
                    .job
                    .as_ref()
                    .and_then(|(_, files)| files.request.as_ref())
                    .map(|request| request.argv.clone())
                    .unwrap_or_default();
                match argv.get(1..4) {
                    Some([command, model, events])
                        if crate::request::analysis(command).is_ok() =>
                    {
                        Ok((vec![PathBuf::from(model), PathBuf::from(events)], entry.name()))
                    }
                    _ => Err(format!(
                        "the selected {} names no model and events of an analysis",
                        entry.kind_word()
                    )),
                }
            }
            Opened::Model(_) => Err(
                "a model on its own has no events: open it with its events (open MODEL EVENTS)".into(),
            ),
            other => Err(format!(
                "the selected artifact ({}) is not a model with its events",
                other.kind_word()
            )),
        }
    }

    pub(super) fn show_request(&mut self, said: &str) -> Result<String, String> {
        let Some(request) = &self.request else {
            return Err("request: none is being prepared; `fit` prepares one, and `request COMMAND` one for another analysis (vpc, sir, fit-pipeline, identifiability, ...)".into());
        };
        self.view = MainView::Request;
        self.model_scroll = (0, 0);
        self.focus = Focus::Plot;
        Ok(match &request.preview {
            Ok(p) if p.status == mantra_api::jobs::PreviewStatus::Ready => {
                format!("{said}; the request is ready: `submit` submits it")
            }
            Ok(p) => format!(
                "{said}; the request would be refused: {}",
                p.refusals.first().cloned().unwrap_or_default()
            ),
            // What the catalog says the command still requires is shorter than the parser's
            // usage block, which the page shows whole.
            Err(_) if !request.missing().is_empty() => format!(
                "{said}; `mantra {}` still needs {}",
                request.command,
                request
                    .missing()
                    .iter()
                    .map(|n| n.word.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Err(error) => format!("{said}; the preview failed: {error}"),
        })
    }

    /// The fit result file of the selected artifact, where it is a bundle on disk that holds
    /// one or a fit result opened on its own: what `--fit-result` reads.
    fn selected_fit_result(&self) -> Option<PathBuf> {
        let absolute = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
        match self.selected_entry()? {
            Opened::Bundle(b) if b.origin == crate::open::BundleOrigin::Directory => {
                mantra_api::bundle::the_fit_artifact(
                    &b.manifest.artifacts,
                    |a| &a.kind,
                    |a| &a.path,
                )
                .ok()
                .map(|artifact| absolute(&b.path.join(&artifact.path)))
            }
            Opened::FitOutput(f) => Some(absolute(&f.path)),
            _ => None,
        }
    }

    /// `request COMMAND [INPUT...] [--FLAG VALUE...]`: a request for any command the catalog
    /// lists as reading a model and its events and writing `--bundle` or `--output`.
    pub(super) fn request_named(&mut self, argument: &str) -> Result<String, String> {
        let (command, rest) = match argument.trim().split_once(char::is_whitespace) {
            Some((command, rest)) => (command, rest.trim()),
            None => (argument.trim(), ""),
        };
        crate::request::analysis(command).map_err(|e| format!("request: {e}"))?;
        self.request_command(command, rest)
    }

    /// `fit [--FLAG VALUE...]` (or another analysis): a request over the selected model and
    /// events, previewed by the CLI's own dry run.
    pub(super) fn request_command(
        &mut self,
        command: &str,
        argument: &str,
    ) -> Result<String, String> {
        let mut words =
            crate::command::split_arguments(argument).map_err(|e| format!("{command}: {e}"))?;
        let mut request = if words.first().map(String::as_str) == Some("revision") {
            // `fit revision [REVISION VIEW]`: an attempt in the project.
            words.remove(0);
            let explicit: Vec<String> = words
                .iter()
                .take_while(|w| !w.starts_with("--"))
                .cloned()
                .collect();
            words.drain(..explicit.len());
            let selected = self.selected_revision();
            let (project, revision, view) = match explicit.as_slice() {
                [revision, view] => {
                    let project = selected
                        .as_ref()
                        .map(|(p, _, _)| p.clone())
                        .or_else(|| self.committed.as_ref().map(|(p, _, _)| p.clone()))
                        .or_else(|| self.project.clone())
                        .ok_or_else(|| format!("{command} revision: no project is open"))?;
                    (project, revision.clone(), view.clone())
                }
                [] => match (&self.committed, &selected) {
                    // The revision just committed, on the view of the run it came from.
                    (Some((project, revision, view)), _) if !view.is_empty() => {
                        (project.clone(), revision.clone(), view.clone())
                    }
                    (_, Some((project, revision, view))) => {
                        (project.clone(), revision.clone(), view.clone())
                    }
                    _ => {
                        return Err(format!(
                            "{command} revision: select a project run, `model commit` a revision, or name REVISION VIEW"
                        ))
                    }
                },
                _ => {
                    return Err(format!(
                        "{command} revision: REVISION and VIEW together, or neither"
                    ))
                }
            };
            crate::request::Request::for_project(command, &project, &revision, &view)
                .map_err(|e| format!("{command} revision: {e}"))?
        } else {
            let (inputs, source) = self
                .request_inputs()
                .map_err(|e| format!("{command}: {e}"))?;
            let jobs_root = jobs::jobs_root(
                self.jobs_root.as_deref(),
                self.project.as_deref(),
                &jobs::root::process_env,
            )
            .path;
            crate::request::Request::new(command, inputs, jobs_root, source)
                .map_err(|e| format!("{command}: {e}"))?
        };
        // The words before the first option are the command's further positionals (a request
        // document): as many as it declares, each a file that is there.
        let further: Vec<String> = words
            .iter()
            .take_while(|w| !w.starts_with("--"))
            .cloned()
            .collect();
        words.drain(..further.len());
        let declared = request
            .analysis
            .needs
            .iter()
            .filter(|n| n.positional)
            .count();
        if further.len() > declared {
            return Err(if declared == 0 {
                format!(
                    "{command}: {} is not an option; the model and events are the selected artifact's",
                    further[0]
                )
            } else {
                format!(
                    "{command}: {} is one path too many: after the model and events `mantra {command}` takes {}",
                    further[declared],
                    request
                        .analysis
                        .needs
                        .iter()
                        .filter(|n| n.positional)
                        .map(|n| n.word.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                )
            });
        }
        for word in &further {
            let path = expand_home(word);
            if !path.is_file() {
                return Err(format!("{command}: {} is not a file", path.display()));
            }
            request
                .inputs
                .push(std::path::absolute(&path).unwrap_or(path));
        }
        // A command that reads a fit result reads the selected one, said on the status line
        // and shown on the page as an option set; `--fit-result PATH` names another.
        let mut noted = String::new();
        if request
            .analysis
            .needs
            .iter()
            .any(|n| n.word == "--fit-result")
            && !words.iter().any(|w| w == "--fit-result")
        {
            if let Some(fit) = self.selected_fit_result() {
                request
                    .set("--fit-result", vec![fit.display().to_string()])
                    .map_err(|e| format!("{command}: {e}"))?;
                noted = " with the selected artifact's fit result".into();
            }
        }
        // `--a 1 2 --b`: each flag with the words after it.
        let mut current: Option<(String, Vec<String>)> = None;
        for word in words {
            if word.starts_with("--") {
                if let Some((flag, values)) = current.take() {
                    request
                        .set(&flag, values)
                        .map_err(|e| format!("{command}: {e}"))?;
                }
                current = Some((word, Vec::new()));
            } else {
                match &mut current {
                    Some((_, values)) => values.push(word),
                    None => {
                        return Err(format!(
                            "{command}: {word} is not an option; the model and events are the selected artifact's"
                        ))
                    }
                }
            }
        }
        if let Some((flag, values)) = current {
            request
                .set(&flag, values)
                .map_err(|e| format!("{command}: {e}"))?;
        }
        request.refresh();
        self.request = Some(request);
        self.show_request(&format!("{command}: previewed{noted}"))
    }

    /// `submit [again]`: once per request as it stands, after a preview that is ready.
    pub(super) fn submit_command(&mut self, argument: &str) -> Result<String, String> {
        let words =
            crate::command::split_arguments(argument).map_err(|e| format!("submit: {e}"))?;
        let mut again = false;
        let mut profile = None;
        let mut rest = words.iter();
        while let Some(word) = rest.next() {
            match word.as_str() {
                "again" => again = true,
                "--profile" => {
                    profile = Some(expand_home(
                        rest.next()
                            .ok_or("submit --profile: the execution profile's path is needed")?,
                    ))
                }
                other => {
                    return Err(format!(
                        "submit: `{other}` is neither `again` nor --profile PATH"
                    ))
                }
            }
        }
        if let Some(profile) = &profile {
            let request = self
                .request
                .as_mut()
                .expect("available only with a request");
            if request.target != crate::request::Target::OneOff {
                return Err("submit --profile: a project attempt is recorded by the project on this machine; run the analysis at the site as a one-off job".into());
            }
            if !profile.is_file() {
                return Err(format!(
                    "submit --profile: {} does not exist",
                    profile.display()
                ));
            }
            request.profile = Some(profile.clone());
        }
        let draft_edits = {
            let request = self
                .request
                .as_ref()
                .expect("available only with a request");
            request
                .inputs
                .first()
                .and_then(|model| {
                    self.drafts.iter().find(|(path, draft)| {
                        !draft.steps.is_empty()
                            && std::path::absolute(path).ok().as_deref() == Some(model.as_path())
                    })
                })
                .map(|(_, draft)| draft.steps.len())
        };
        if let Some(edits) = draft_edits {
            return Err(format!(
                "submit: the model has {edits} unsaved draft edit(s); the job would read the file as saved. `model save` first, or `model revert`"
            ));
        }
        let request = self
            .request
            .as_mut()
            .expect("available only with a request");
        let argv = request.argv();
        if let Some(earlier) = request.submitted_as_is(&argv) {
            if !again {
                return Err(format!(
                    "submit: this request was submitted as {}; `submit again` makes a new attempt",
                    earlier.job_id
                ));
            }
        }
        let mut said = Vec::new();
        if again
            && request.submitted_as_is(&argv).is_some()
            && request.target == crate::request::Target::OneOff
        {
            said.push(
                request
                    .next_destination()
                    .map_err(|e| format!("submit again: {e}"))?,
            );
            request.refresh();
        }
        match &request.preview {
            Ok(p) if p.status == mantra_api::jobs::PreviewStatus::Ready => {}
            Ok(p) => {
                return Err(format!(
                    "submit: refused, nothing was submitted: {}",
                    p.refusals.first().cloned().unwrap_or_default()
                ))
            }
            Err(error) => {
                return Err(format!(
                    "submit: no preview, nothing was submitted: {error}"
                ))
            }
        }
        let mantra = self
            .mantra
            .clone()
            .map_err(|e| format!("submit: nothing was submitted: {e}"))?;
        let request = self
            .request
            .as_mut()
            .expect("available only with a request");
        let argv = request.argv();
        let (submitted, note) = request
            .submit(&mantra, argv)
            .map_err(|e| format!("submit: {e}"))?;
        if let Some(note) = note {
            said.push(note);
        }
        // The job opens on its monitor.
        let kept = self.kept();
        let before = self.opened.len();
        let directory = submitted.directory.clone();
        self.opened
            .extend(open_paths(std::slice::from_ref(&directory)));
        self.paths.push(directory);
        self.selected = before.min(self.opened.len().saturating_sub(1));
        let notes = self.after_selection(Some(kept), true);
        self.view = MainView::Monitor;
        said.insert(
            0,
            format!(
                "submitted {}; its monitor is open (a job outlives the workspace; `request` returns to the request)",
                submitted.job_id
            ),
        );
        Ok(with_notes(said.join("; "), &notes))
    }
}
