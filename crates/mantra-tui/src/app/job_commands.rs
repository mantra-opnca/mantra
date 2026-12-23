//! Jobs: the roots, a job's result, its site and its controls.

use super::*;

impl App {
    /// The `jobs` command.
    pub(super) fn cmd_jobs(&mut self, argument: &str) -> Result<String, String> {
        let explicit = if argument.is_empty() {
            self.jobs_root.clone()
        } else {
            Some(expand_home(argument.trim()))
        };
        let root = jobs::jobs_root(
            explicit.as_deref(),
            self.project.as_deref(),
            &jobs::root::process_env,
        )
        .path;
        if !root.is_dir() {
            return Err(format!("jobs: {} does not exist yet", root.display()));
        }
        let before = self.opened.len();
        if self.paths.iter().any(|p| p == &root) {
            return Err(format!("jobs: {} is already opened", root.display()));
        }
        self.opened.extend(open_paths(std::slice::from_ref(&root)));
        self.paths.push(root.clone());
        let kept = self.kept();
        self.selected = before.min(self.opened.len().saturating_sub(1));
        let notes = self.after_selection(Some(kept), true);
        Ok(with_notes(
            format!(
                "jobs: {} ({} entries)",
                root.display(),
                self.opened.len() - before
            ),
            &notes,
        ))
    }

    /// The `result` command.
    pub(super) fn cmd_result(&mut self) -> Result<String, String> {
        let Some((dir, files)) = self.selected_entry().and_then(|e| e.job()) else {
            return Err("result: the selected artifact is not a job".into());
        };
        let state = jobs::job_state(files);
        let Some(request) = files.request.clone() else {
            return Err("result: the job's request does not read".into());
        };
        let path = request.result.path();
        if !Path::new(&path).exists() {
            let job = dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            return Err(if state.is_terminal() {
                format!(
                    "result: job {job} ended {} without writing {path}; its exit record and log say why (`open` the job)",
                    state.word()
                )
            } else {
                format!(
                    "result: job {job} is still {}; its result will be at {path} when it ends, and the monitor shows when",
                    state.word()
                )
            });
        }
        let target = match &request.result {
            jobs::JobResult::RunRecord { project, .. } => project.clone(),
            _ => path.clone(),
        };
        self.run_command("open", &crate::command::escape_word(&target))
            .map(|opened| format!("result: {opened} ({target})"))
    }

    /// The `sync` command.
    pub(super) fn cmd_sync(&mut self) -> Result<String, String> {
        let dir = self
            .selected_remote_job()
            .ok_or("sync: the selected artifact is not a job at another site")?;
        let (out, notes) = self.run_mantra(&["job", "sync", &dir.display().to_string()])?;
        self.reread_selected_job();
        let report: serde_json::Value = serde_json::from_str(&out)
            .map_err(|e| format!("sync: the report did not read: {e}"))?;
        let observation = &report["observation"];
        Ok(format!(
            "sync: {} records copied back; the site says `{}` ({}); the job is {}{}",
            report["mirrored"].as_array().map_or(0, Vec::len),
            observation["raw"].as_str().unwrap_or("-"),
            observation["state"].as_str().unwrap_or("not asked"),
            report["state"].as_str().unwrap_or("unknown"),
            if notes.is_empty() {
                String::new()
            } else {
                format!("; {}", notes.replace('\n', "; "))
            }
        ))
    }

    /// The `retrieve` command.
    pub(super) fn cmd_retrieve(&mut self) -> Result<String, String> {
        let dir = self
            .selected_remote_job()
            .ok_or("retrieve: the selected artifact is not a job at another site")?;
        let (out, _) = self.run_mantra(&["job", "retrieve", &dir.display().to_string()])?;
        let report: serde_json::Value = serde_json::from_str(&out)
            .map_err(|e| format!("retrieve: the report did not read: {e}"))?;
        let path = report["path"].as_str().unwrap_or_default().to_string();
        let opened = self.run_command("open", &crate::command::escape_word(&path))?;
        Ok(format!(
            "retrieve: {} files verified into {path}; {opened}",
            report["files"]
        ))
    }

    /// The `cancel` command.
    pub(super) fn cmd_cancel(&mut self) -> Result<String, String> {
        let Some(entry) = self.opened.get_mut(self.selected) else {
            return Err("cancel: nothing is selected".into());
        };
        let Some(progress) = entry.progress_mut() else {
            return Err("cancel: the selected artifact is not a job".into());
        };
        let Some((dir, _)) = &progress.job else {
            return Err("cancel: a progress file, not a job".into());
        };
        let dir = dir.clone();
        jobs::request_cancel(&dir).map_err(|e| format!("cancel: {}: {e}", dir.display()))?;
        progress.reread_job();
        Ok(format!(
            "cancel requested for {}; the supervisor ends the command",
            dir.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        ))
    }

    /// The `detach` command.
    pub(super) fn cmd_detach(&mut self) -> Result<String, String> {
        if self.opened.is_empty() {
            return Err("detach: nothing is opened".into());
        }
        let entry = self.opened.remove(self.selected);
        let name = entry.name();
        let was_job = entry.job().is_some();
        // The path is dropped from the workspace too, so `refresh` does not bring it back;
        // a jobs root stays, since one entry of it was closed, not the root.
        let opened_as: Vec<PathBuf> = [
            Some(entry.path().to_path_buf()),
            entry.job().map(|(dir, _)| dir.to_path_buf()),
        ]
        .into_iter()
        .flatten()
        .collect();
        self.paths.retain(|p| !opened_as.contains(p));
        for file in entry.watched_files() {
            self.stamps.remove(&file);
            self.changed_on_disk.remove(&file);
        }
        self.selected = self.selected.min(self.opened.len().saturating_sub(1));
        self.after_selection(None, true);
        Ok(if was_job {
            format!("detached from {name}; the job keeps running")
        } else {
            format!("closed {name}")
        })
    }
}
