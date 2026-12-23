//! The model view and a draft's commands.

use super::*;

impl App {
    /// The draft of the selected artifact's model file, where one is being edited.
    pub fn draft(&self) -> Option<&Draft> {
        let path = self.draft_key()?;
        self.drafts.get(&path)
    }

    /// The selected project run's project, revision and view.
    pub fn selected_revision(&self) -> Option<(PathBuf, String, String)> {
        match self.selected_entry()? {
            Opened::Bundle(b) => match (&b.origin, &b.data_cut) {
                (crate::open::BundleOrigin::ProjectRun { project, .. }, Some(cut)) => Some((
                    project.clone(),
                    cut.revision_id.clone(),
                    cut.view_id.clone(),
                )),
                _ => None,
            },
            _ => None,
        }
    }

    /// The key of the selected artifact's draft: its model file, or a project run's revision
    /// draft.
    pub(super) fn draft_key(&self) -> Option<PathBuf> {
        match self.selected_entry()?.model_file() {
            Some(path) => Some(path.to_path_buf()),
            None => {
                let (project, revision, _) = self.selected_revision()?;
                self.revision_drafts.get(&(project, revision)).cloned()
            }
        }
    }

    /// The model package the model view shows: the draft where one is being edited, else the
    /// selected artifact's own.
    pub fn shown_model(&self) -> Option<&mantra_api::model::ModelPackage> {
        match self.draft() {
            Some(draft) => Some(&draft.entry.model),
            None => self.selected_entry().and_then(|e| e.model()),
        }
    }

    /// The draft's state in a word, for the model view's corner; `None` where nothing is edited.
    pub fn draft_word(&self) -> Option<String> {
        self.draft().map(|draft| draft.word())
    }

    /// The draft page of the model view.
    pub fn draft_text(&self) -> String {
        match self.draft() {
            Some(draft) => draft.text(),
            None => "no draft: an edit starts one (`model set-parameter ID --value X`, or any `mantra model` leaf; `model kinds` and `model templates` list what there is)".into(),
        }
    }

    /// The model file the selected artifact's edits are saved to, or why it has none.
    pub(super) fn editable_model(&self) -> Result<PathBuf, String> {
        if let Some(key) = self.draft_key() {
            return Ok(key);
        }
        if self.selected_revision().is_some() {
            return Err("model: a project run's model is a recorded revision: `model revise` starts a draft of it, which `model commit` records as a new revision".into());
        }
        match self.selected_entry() {
            Some(entry) => entry.model_file().map(Path::to_path_buf).ok_or_else(|| {
                if entry.model().is_some() {
                    format!(
                        "model: the model of a {} is a run's record and is not edited; open the model file itself",
                        entry.kind_word()
                    )
                } else {
                    format!(
                        "model: the selected artifact ({}) carries no model package",
                        entry.kind_word()
                    )
                }
            }),
            None => Err("model: nothing is opened; `model new PATH` starts a model".into()),
        }
    }

    /// `model ...`: the selected model as text, or an edit of its draft. A word that is not
    /// the workspace's own is a `mantra model` leaf, run by the CLI's own command.
    pub(super) fn model_command(&mut self, argument: &str) -> Result<String, String> {
        let words = crate::command::split_arguments(argument).map_err(|e| format!("model: {e}"))?;
        let first = words.first().map(String::as_str).unwrap_or("");
        match first {
            "" | "listing" | "show" => self.show_model(ModelView::Listing),
            "map" => self.show_model(ModelView::Map),
            "output" => {
                self.view = MainView::Model(ModelView::Output);
                self.model_scroll = (0, 0);
                Ok("model output: what the last `mantra model` leaf printed".into())
            }
            "draft" | "diff" => {
                self.editable_model()?;
                self.show_model(ModelView::Draft)
            }
            "revise" => {
                let (project, revision, _) = self.selected_revision().ok_or(
                    "model revise: the selected artifact is not a project run; a model file is edited as it is (`model LEAF ...`)",
                )?;
                if !self
                    .revision_drafts
                    .contains_key(&(project.clone(), revision.clone()))
                {
                    let store = mantra_api::project::Store::open(&project)
                        .map_err(|e| format!("model revise: {e}"))?;
                    let bytes = store
                        .revision(&revision)
                        .and_then(|r| mantra_api::project::revision_bytes(&store, &r))
                        .map_err(|e| format!("model revise: {e}"))?;
                    let draft = Draft::from_revision(&project, &revision, &bytes)
                        .map_err(|e| format!("model revise: {e}"))?;
                    let key = draft.path.clone();
                    self.drafts.insert(key.clone(), draft);
                    self.revision_drafts
                        .insert((project, revision.clone()), key);
                }
                self.show_model(ModelView::Draft)?;
                Ok(format!(
                    "model revise: a draft of revision {revision}; edit it with `model LEAF ...`, then `model commit` records it (the run itself is never edited)"
                ))
            }
            "commit" => {
                let path = self.editable_model()?;
                let mut note = None;
                let mut name = None;
                let mut rest = words.iter().skip(1);
                while let Some(word) = rest.next() {
                    match word.as_str() {
                        "--note" => note = rest.next().cloned(),
                        "--name" => name = rest.next().cloned(),
                        other => {
                            return Err(format!(
                                "model commit: `{other}` is neither --note TEXT nor --name NAME"
                            ))
                        }
                    }
                }
                let draft = self
                    .drafts
                    .get(&path)
                    .ok_or("model commit: no draft: `model revise` on a project run first")?;
                let Some((project, source)) = draft.revision.clone() else {
                    return Err("model commit: a model file's draft is saved (`model save`); a project run's revision draft (`model revise`) is committed".into());
                };
                if draft.steps.is_empty() {
                    return Err("model commit: the draft has no edits: nothing to record".into());
                }
                let operations = draft
                    .operations()
                    .map_err(|e| format!("model commit: {e}"))?;
                let count = operations.len();
                let store = mantra_api::project::Store::open(&project)
                    .map_err(|e| format!("model commit: {e}"))?;
                let revision = mantra_api::project::transform_model(
                    &store,
                    &source,
                    operations,
                    note,
                    &self.recorder(),
                )
                .map_err(|e| format!("model commit: refused, nothing recorded: {e}"))?;
                if let Some(name) = &name {
                    store
                        .set_ref(
                            name,
                            mantra_api::project::RefTarget {
                                kind: mantra_api::project::RefKind::Revision,
                                id: revision.revision_id.clone(),
                            },
                        )
                        .map_err(|e| {
                            format!(
                                "model commit: recorded {}, but naming it {name} failed: {e}",
                                revision.revision_id
                            )
                        })?;
                }
                let view = self
                    .selected_revision()
                    .map(|(_, _, view)| view)
                    .unwrap_or_default();
                self.drafts.remove(&path);
                self.revision_drafts.retain(|_, key| key != &path);
                self.committed = Some((project, revision.revision_id.clone(), view));
                self.view = MainView::Model(ModelView::Listing);
                Ok(format!(
                    "model commit: recorded revision {}{} (transformed from {source} by {count} operations, through the compile gate); `fit revision` fits it on the run's data view",
                    revision.revision_id,
                    name.map(|n| format!(" as {n}")).unwrap_or_default()
                ))
            }
            // The draft's status and intent review (issue #336): the CLI's own leaves, read on
            // the draft where there is one, as text unless a format is asked for.
            "status" | "review" => {
                let path = self.editable_model()?;
                let mut rest: Vec<String> = words.iter().skip(1).cloned().collect();
                if !rest.iter().any(|w| w.starts_with("--format")) {
                    rest.extend(["--format".to_string(), "text".to_string()]);
                }
                let on_draft = self.drafts.contains_key(&path);
                let printed = match self.drafts.get(&path) {
                    Some(draft) => draft.read(first, &rest),
                    None => {
                        let mut argv = vec![first.to_string(), path.display().to_string()];
                        argv.extend(rest);
                        crate::draft::run_model_leaf(&argv)
                    }
                }
                .map_err(|e| format!("model {first}: {e}"))?;
                self.model_output = printed;
                self.view = MainView::Model(ModelView::Output);
                self.focus = Focus::Plot;
                self.model_scroll = (0, 0);
                Ok(format!(
                    "model {first}: what `mantra model {first}` says of {}",
                    if on_draft { "the draft" } else { "the file" }
                ))
            }
            "kinds" | "templates" | "explain" => {
                let mut words = words.clone();
                // `explain` reads as text here unless a format is asked for.
                if first == "explain" && !words.iter().any(|w| w.starts_with("--format")) {
                    words.extend(["--format".to_string(), "text".to_string()]);
                }
                self.model_output = crate::draft::run_model_leaf(&words)
                    .map_err(|e| format!("model {first}: {e}"))?;
                self.view = MainView::Model(ModelView::Output);
                self.focus = Focus::Plot;
                self.model_scroll = (0, 0);
                Ok(format!("model {first}: what `mantra model {first}` prints"))
            }
            "new" => {
                let printed =
                    crate::draft::run_model_leaf(&words).map_err(|e| format!("model new: {e}"))?;
                let path = words
                    .iter()
                    .skip(1)
                    .find(|w| !w.starts_with("--"))
                    .cloned()
                    .unwrap_or_default();
                self.model_output = printed;
                self.run_command("open", &crate::command::escape_word(&path))?;
                Ok(format!("model new: wrote and opened {path}"))
            }
            "check" => {
                let path = self.editable_model()?;
                // The draft is what is checked, where there is one.
                let report = match self.drafts.get_mut(&path) {
                    Some(draft) => draft
                        .apply(&words, argument)
                        .map(|(report, _)| report.to_string()),
                    None => crate::draft::run_model_leaf(&[
                        "check".to_string(),
                        path.display().to_string(),
                    ]),
                }
                .map_err(|e| format!("model check: {e}"))?;
                let value = serde_json::from_str::<serde_json::Value>(&report).ok();
                let said = match &value {
                    Some(v) if v["compiles"] == true => {
                        let notices = v["notices"].as_array().map_or(0, Vec::len);
                        format!(
                            "model check: {} compiles{}",
                            if self.drafts.contains_key(&path) {
                                "the draft"
                            } else {
                                "the file"
                            },
                            if notices == 0 {
                                ", no notices".to_string()
                            } else {
                                format!(", {notices} notice(s) on the output page (`model output`)")
                            }
                        )
                    }
                    Some(v) => format!(
                        "model check: {} does not compile: {}",
                        if self.drafts.contains_key(&path) {
                            "the draft"
                        } else {
                            "the file"
                        },
                        v["compile_error"].as_str().unwrap_or("see the output page")
                    ),
                    None => "model check: its report is on the output page".to_string(),
                };
                self.model_output = value
                    .and_then(|v| serde_json::to_string_pretty(&v).ok())
                    .unwrap_or(report);
                // The draft page stays where there is one; the full report is a page away.
                if !self.drafts.contains_key(&path) {
                    self.view = MainView::Model(ModelView::Output);
                    self.model_scroll = (0, 0);
                }
                Ok(said)
            }
            "undo" => {
                let path = self.editable_model()?;
                let draft = self
                    .drafts
                    .get_mut(&path)
                    .ok_or("model undo: no draft: nothing was edited")?;
                let typed = draft.undo().map_err(|e| format!("model undo: {e}"))?;
                let left = draft.steps.len();
                self.view = MainView::Model(ModelView::Draft);
                Ok(format!(
                    "undid the last edit, `model {typed}`; {left} {} left in the draft",
                    if left == 1 { "edit" } else { "edits" }
                ))
            }
            "revert" => {
                let path = self.editable_model()?;
                let draft = self
                    .drafts
                    .get_mut(&path)
                    .ok_or("model revert: no draft: nothing was edited")?;
                let count = draft.revert().map_err(|e| format!("model revert: {e}"))?;
                self.view = MainView::Model(ModelView::Draft);
                Ok(format!(
                    "reverted {count} edits: the draft is the file as read"
                ))
            }
            "save" => {
                let path = self.editable_model()?;
                let to = match words.len() {
                    1 => None,
                    2 => Some(expand_home(&words[1])),
                    _ => return Err("model save: at most one PATH".into()),
                };
                let draft = self
                    .drafts
                    .get_mut(&path)
                    .ok_or("model save: no draft: the file is as it was read")?;
                let edits = draft.steps.len();
                let hash = draft.entry.model_semantic_hash.clone().unwrap_or_default();
                let compiles = draft.entry.compile_error.is_none();
                let written = draft
                    .save(to.as_deref())
                    .map_err(|e| format!("model save: {e}"))?;
                let state = if compiles {
                    format!("compiles, semantic hash {}", views::short_hash(&hash))
                } else {
                    "does not compile yet".to_string()
                };
                if written == path {
                    // The draft is the file now: the artifact is read again from it.
                    self.drafts.remove(&path);
                    self.run_command("refresh", "")?;
                    Ok(format!(
                        "saved {edits} {} to {} ({state}); written as `mantra model` writes a package, so the file's layout may differ from before while its content is the draft's",
                        if edits == 1 { "edit" } else { "edits" },
                        written.display()
                    ))
                } else {
                    Ok(format!(
                        "wrote the draft to {} ({state}); {} keeps its {edits} unsaved edits",
                        written.display(),
                        path.display()
                    ))
                }
            }
            "reload" => {
                let path = self.editable_model()?;
                let dropped = self.drafts.remove(&path).map_or(0, |d| d.steps.len());
                self.run_command("refresh", "")?;
                Ok(format!(
                    "re-read {}; {dropped} draft edits dropped",
                    path.display()
                ))
            }
            _ => {
                // An editing leaf of `mantra model`, on the draft.
                let path = self.editable_model()?;
                if !self.drafts.contains_key(&path) {
                    let draft = Draft::start(&path).map_err(|e| format!("model {first}: {e}"))?;
                    self.drafts.insert(path.clone(), draft);
                }
                let draft = self.drafts.get_mut(&path).expect("inserted above");
                let outcome = draft.apply(&words, argument);
                let edits = draft.steps.len();
                let (report, applied) = match outcome {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        // A draft that was started for a refused edit is no draft.
                        if edits == 0 {
                            self.drafts.remove(&path);
                        }
                        self.place_cursor_at_error(&error, &words);
                        return Err(format!("model {first}: {error}"));
                    }
                };
                self.view = MainView::Model(ModelView::Draft);
                self.focus = Focus::Plot;
                self.model_scroll = (0, 0);
                let operations = report["operations"].as_array().map_or(0, Vec::len);
                let changes = report["diff"]["changes"].as_array().map_or(0, Vec::len);
                let state = match report["compile_error"].as_str() {
                    None => format!(
                        "the draft compiles (semantic hash {})",
                        views::short_hash(report["semantic_hash"].as_str().unwrap_or_default())
                    ),
                    Some(reason) => format!("the draft does not compile yet: {reason}"),
                };
                Ok(if applied {
                    format!(
                        "{first}: {operations} operations, {changes} changes; {state}; {edits} edits not saved (`model save`)"
                    )
                } else {
                    format!("{first} --dry-run: {operations} operations, {changes} changes; {state}; the draft is unchanged")
                })
            }
        }
    }

    /// Where an edit's refusal names a column of an expression, the palette's cursor goes to
    /// that column of the expression as it is typed.
    pub(super) fn place_cursor_at_error(&mut self, error: &str, words: &[String]) {
        let Some(column) = error
            .split("column ")
            .nth(1)
            .and_then(|rest| {
                rest.split(|c: char| !c.is_ascii_digit())
                    .next()
                    .and_then(|digits| digits.parse::<usize>().ok())
            })
            .filter(|column| *column >= 1)
        else {
            return;
        };
        let expression = words
            .iter()
            .position(|w| w == "--expression")
            .and_then(|i| words.get(i + 1));
        let Some(start) = expression.and_then(|e| self.palette.input.find(e.as_str())) else {
            return;
        };
        let offset: usize = self.palette.input[start..]
            .chars()
            .take(column - 1)
            .map(char::len_utf8)
            .sum();
        self.palette.cursor = (start + offset).min(self.palette.input.len());
    }

    /// Shows a page of the model view. The map is projected here once so a model that does
    /// not compile is refused in the status line as well as in the panel.
    pub(super) fn show_model(&mut self, view: ModelView) -> Result<String, String> {
        self.view_available(MainView::Model(view))?;
        self.view = MainView::Model(view);
        self.focus = Focus::Plot;
        self.model_scroll = (0, 0);
        if view == ModelView::Map {
            let model = self.shown_model().ok_or("model: no model package")?;
            let map = mantra_api::authoring::model_map::project(model)
                .map_err(|e| format!("model map: {e}"))?;
            return Ok(format!(
                "model map: {} nodes, {} relations, {} not drawn; row source -> column target",
                map.nodes.len(),
                map.relations.len(),
                map.omissions.len()
            ));
        }
        Ok(format!(
            "{}: {}",
            MainView::Model(view).word(),
            self.selected_entry().map(|e| e.name()).unwrap_or_default()
        ))
    }
}
