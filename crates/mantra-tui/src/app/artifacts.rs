//! Opening, selecting and re-reading artifacts, and `project` leaves.

use super::*;

impl App {
    /// The `open` command.
    pub(super) fn cmd_open(&mut self, argument: &str) -> Result<String, String> {
        if argument.is_empty() {
            return Err("open: a path is needed".into());
        }
        // A path typed or pasted as it is on disk, spaces and all, is one path; anything
        // else is read as words, with quotes and backslashes.
        let words = if std::path::Path::new(argument).exists() {
            vec![argument.to_string()]
        } else {
            crate::command::split_arguments(argument).map_err(|e| format!("open: {e}"))?
        };
        let paths: Vec<PathBuf> = words.iter().map(|w| expand_home(w)).collect();
        if let Some(missing) = paths.iter().find(|p| !p.exists()) {
            // A job's result that is not written yet is said to be one.
            let job = self.opened.iter().find_map(|e| {
                let (dir, files) = e.job()?;
                let request = files.request.as_ref()?;
                (Path::new(&request.result.path()) == missing.as_path())
                    .then(|| (dir.to_path_buf(), jobs::job_state(files)))
            });
            if let Some((dir, state)) = job {
                let name = dir
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                return Err(if state.is_terminal() {
                    format!(
                        "open: {} is the result job {name} was to write; it ended {} without writing it",
                        missing.display(),
                        state.word()
                    )
                } else {
                    format!(
                        "open: {} will be the result of job {name}, which is {} and has not written it yet; `result` opens it once the job has ended",
                        missing.display(),
                        state.word()
                    )
                });
            }
            return Err(format!(
                "open: {} does not exist (a path with spaces takes quotes or a backslash before each space)",
                missing.display()
            ));
        }
        let before = self.opened.len();
        let kept = self.kept();
        self.opened.extend(open_paths(&paths));
        self.paths.extend(paths);
        self.stamp_files(false);
        self.selected = before.min(self.opened.len().saturating_sub(1));
        let notes = self.after_selection(Some(kept), true);
        Ok(with_notes(
            format!("opened {} more", self.opened.len() - before),
            &notes,
        ))
    }

    /// The `project` command.
    pub(super) fn cmd_project(&mut self, argument: &str) -> Result<String, String> {
        let words =
            crate::command::split_arguments(argument).map_err(|e| format!("project: {e}"))?;
        let leaf = words.first().cloned().unwrap_or_default();
        if matches!(
            leaf.as_str(),
            "submit" | "tune" | "tune-resume" | "run-pipeline"
        ) {
            return Err(format!(
                "project {leaf}: a submission is made from a request (`fit revision`, then `submit`), which previews it first"
            ));
        }
        let mut argv = vec!["project".to_string()];
        argv.extend(words.iter().cloned());
        let printed = crate::draft::run_cli(&argv).map_err(|e| format!("project {leaf}: {e}"))?;
        self.model_output = serde_json::from_str::<serde_json::Value>(&printed)
            .ok()
            .and_then(|v| serde_json::to_string_pretty(&v).ok())
            .unwrap_or(printed);
        // A project the leaf names is the one `fit revision` and `jobs` use.
        if let Some(at) = words.iter().position(|w| w == "--project") {
            if let Some(root) = words.get(at + 1) {
                self.project = Some(expand_home(root));
            }
        }
        self.view = MainView::Model(ModelView::Output);
        self.focus = Focus::Plot;
        self.model_scroll = (0, 0);
        Ok(format!(
            "project {leaf}: what `mantra project {leaf}` printed is shown; `refresh` re-reads an opened project"
        ))
    }

    /// The `select` command.
    pub(super) fn cmd_select(&mut self, argument: &str) -> Result<String, String> {
        let wanted = crate::command::split_arguments(argument)
            .map_err(|e| format!("select: {e}"))?
            .join(" ");
        if wanted.is_empty() {
            return Err("select: an artifact's name or its number is needed".into());
        }
        let lower = wanted.to_lowercase();
        let exact: Vec<usize> = (0..self.opened.len())
            .filter(|&i| self.opened[i].name() == wanted)
            .collect();
        let index = match wanted.parse::<usize>() {
            Ok(number) if exact.is_empty() => {
                if number == 0 || number > self.opened.len() {
                    return Err(format!(
                        "select: there is no artifact {number}; the run list has {}",
                        self.opened.len()
                    ));
                }
                number - 1
            }
            _ => {
                let matches: Vec<usize> = if exact.is_empty() {
                    (0..self.opened.len())
                        .filter(|&i| self.opened[i].name().to_lowercase().contains(&lower))
                        .collect()
                } else {
                    exact
                };
                match matches.as_slice() {
                    [] => return Err(format!("select: nothing opened is named {wanted}")),
                    [one] => *one,
                    several => {
                        return Err(format!(
                            "select: {wanted} names {} artifacts ({}); type more of the name or its number",
                            several.len(),
                            several
                                .iter()
                                .take(4)
                                .map(|&i| format!("{:03} {}", i + 1, self.opened[i].name()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                    }
                }
            }
        };
        // A filter that hides the artifact would hide the selection.
        if !self.visible_runs().contains(&index) {
            self.runs_filter.clear();
        }
        let kept = self.kept();
        let moved = index != self.selected;
        self.selected = index;
        let notes = self.after_selection(Some(kept), moved);
        let entry = &self.opened[index];
        Ok(with_notes(
            format!(
                "selected {:03} {} ({}, {}); nothing was run",
                index + 1,
                entry.name(),
                entry.kind_word(),
                entry.status_word()
            ),
            &notes,
        ))
    }

    /// The `refresh` command.
    pub(super) fn cmd_refresh(&mut self) -> Result<String, String> {
        // The selection is an artifact, not a row number: it is found again by its path
        // and name, and what the views showed of it is put back where it still exists.
        let selected = self.selected;
        let identity = self
            .selected_entry()
            .map(|e| (e.path().to_path_buf(), e.name()));
        let kept = self.kept();
        self.opened = open_paths(&self.paths);
        self.stamp_files(true);
        let found = identity.as_ref().and_then(|(path, name)| {
            self.opened
                .iter()
                .position(|e| e.path() == path && &e.name() == name)
        });
        let mut notes = Vec::new();
        self.selected = match found {
            Some(index) => index,
            None => {
                let fallback = selected.min(self.opened.len().saturating_sub(1));
                if let Some((_, name)) = &identity {
                    notes.push(match self.opened.get(fallback) {
                        Some(entry) => {
                            format!("{name} is no longer there: {} selected", entry.name())
                        }
                        None => format!("{name} is no longer there"),
                    });
                }
                fallback
            }
        };
        notes.extend(self.after_selection(Some(kept), found.is_none()));
        for draft in self.drafts.values() {
            if draft.changed_on_disk() {
                notes.push(format!(
                    "{} changed on disk under its draft: `model reload` takes the file's, `model save PATH` keeps the draft",
                    draft.path.display()
                ));
                self.fell_back = true;
            }
        }
        Ok(with_notes(
            format!("re-read {} paths", self.paths.len()),
            &notes,
        ))
    }

    /// The `search` command.
    pub(super) fn cmd_search(&mut self, argument: &str) -> Result<String, String> {
        self.runs_filter = argument.to_string();
        let mut notes = Vec::new();
        if let Some(&first) = self.visible_runs().first() {
            if !self.visible_runs().contains(&self.selected) {
                let kept = self.kept();
                self.selected = first;
                notes = self.after_selection(Some(kept), true);
            }
        }
        self.focus = Focus::Runs;
        Ok(with_notes(
            format!("{} runs match", self.visible_runs().len()),
            &notes,
        ))
    }
}
