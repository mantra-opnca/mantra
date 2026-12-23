//! Marks and the comparison of the marked runs.

use super::*;

impl App {
    /// The mark of an opened entry: `A` for the reference, `B`, `C`, ... for the candidates.
    pub fn mark_letter(&self, index: usize) -> Option<char> {
        let (project, attempt) = self.opened.get(index)?.project_run()?;
        let position = self
            .marks
            .iter()
            .position(|(p, a)| p == project && a == attempt)?;
        char::from_u32('A' as u32 + position as u32)
    }

    /// The role beside a mark in the run list: the reference, the candidate the comparison
    /// shows, or a candidate.
    pub fn mark_role(&self, index: usize) -> &'static str {
        let Some((project, attempt)) = self.opened.get(index).and_then(|e| e.project_run()) else {
            return "";
        };
        if self
            .marks
            .first()
            .is_some_and(|(p, a)| p == project && a == attempt)
        {
            return "ref";
        }
        let shown = self.comparison.as_ref().is_some_and(|state| {
            state.project == project
                && state
                    .candidate_result()
                    .is_some_and(|c| c.attempt_id == attempt)
        });
        if shown {
            "shown"
        } else {
            "cand"
        }
    }

    /// Builds the comparison of the marked runs and shows it.
    pub(super) fn build_comparison(&mut self) -> Result<String, String> {
        let (project_dir, attempts) = self.marked_runs()?;
        let store = Store::open(&project_dir).map_err(|e| format!("compare: {e}"))?;
        let comparison =
            project::compare(&store, &attempts[0], &attempts[1..], None, &self.recorder())
                .map_err(|e| format!("compare: {e}"))?;
        let status = format!(
            "compared {} with {}: ranking {}, uncertainty {}",
            attempts[1..].join(", "),
            attempts[0],
            views::compare::verdict_word(&comparison.ranking),
            views::compare::uncertainty_word(&comparison.uncertainty),
        );
        // Where `compare clear` goes back to: the run and view this started from, or those
        // an earlier comparison started from.
        let origin = match &self.comparison {
            Some(state) => state.origin,
            None => (
                self.selected,
                if matches!(self.view, MainView::Compare(_)) {
                    self.default_view()
                } else {
                    self.view
                },
                self.focus,
            ),
        };
        self.touch();
        self.comparison = Some(ComparisonState {
            project: project_dir,
            comparison,
            candidate: 1,
            recorded: None,
            decided: None,
            decided_detail: None,
            built_from: self.marks.clone(),
            origin,
            left_at: None,
        });
        self.view = MainView::Compare(CompareView::Estimates);
        self.focus = Focus::Plot;
        self.plot_cursor = 0;
        self.events_cursor = 0;
        self.details_scroll = 0;
        Ok(status)
    }

    /// Back to the comparison as it was left: the same candidate, view and cursors.
    pub(super) fn return_to_comparison(&mut self) -> Result<String, String> {
        let Some(state) = &mut self.comparison else {
            return Err("compare: no comparison is shown; `compare` first".into());
        };
        let (view, plot_cursor, events_cursor) =
            state
                .left_at
                .take()
                .unwrap_or((CompareView::Estimates, 0, 0));
        let pair = state.pair();
        self.view = MainView::Compare(view);
        self.focus = Focus::Plot;
        self.plot_cursor = plot_cursor;
        self.events_cursor = events_cursor;
        Ok(format!("back to the comparison: {pair}"))
    }

    /// The marked runs as one project and its attempt ids, the reference first.
    pub(super) fn marked_runs(&self) -> Result<(PathBuf, Vec<String>), String> {
        let Some((project, _)) = self.marks.first() else {
            return Err("compare: mark two project runs first (m, or `mark`)".into());
        };
        if self.marks.len() < 2 {
            return Err("compare: one run is marked; mark a candidate too".into());
        }
        if self.marks.iter().any(|(p, _)| p != project) {
            return Err("compare: the marked runs are in different projects".into());
        }
        Ok((
            project.clone(),
            self.marks.iter().map(|(_, a)| a.clone()).collect(),
        ))
    }

    /// The plot of a comparison view, from the comparison record. The estimates and the
    /// spectra draw every compared candidate beside the reference, each named by its letter;
    /// the subject terms are a difference against the reference, so they draw the candidate
    /// the table shows.
    pub(super) fn comparison_figure(&self, view: CompareView) -> Option<Figure> {
        let state = self.comparison.as_ref()?;
        let view = match view {
            CompareView::Estimates => plot::project_comparison::ComparisonView::Estimates,
            CompareView::Spectrum => plot::project_comparison::ComparisonView::Spectrum,
            CompareView::Subjects => plot::project_comparison::ComparisonView::Subjects,
        };
        plot::project_comparison::comparison_figure(&state.comparison, view, state.candidate).ok()
    }

    /// The `mark` command.
    pub(super) fn cmd_mark(&mut self, argument: &str) -> Result<String, String> {
        if argument == "clear" {
            self.marks.clear();
            return Ok("marks cleared".into());
        }
        let Some((project, attempt)) = self
            .selected_entry()
            .and_then(|e| e.project_run())
            .map(|(p, a)| (p.to_path_buf(), a.to_string()))
        else {
            return Err("mark: the selected artifact is not a project run".into());
        };
        let key = (project, attempt.clone());
        if let Some(position) = self.marks.iter().position(|m| *m == key) {
            self.marks.remove(position);
            return Ok(format!("unmarked {attempt}"));
        }
        self.marks.push(key);
        let letter = char::from_u32('A' as u32 + self.marks.len() as u32 - 1).unwrap_or('?');
        // A run that is not a fit can be named in a comparison and is never compared:
        // said at the mark, not found later as a missing series.
        let not_a_fit = match self.selected_entry() {
            Some(entry) if entry.fit().is_none() => match entry.stage_result() {
                Some(stage) => format!(
                    "; its result is of {}, not a marginal fit, so a comparison lists it indeterminate and never ranks it",
                    stage.header.objective_name
                ),
                None => "; it is not a fit, so a comparison lists it indeterminate".to_string(),
            },
            _ => String::new(),
        };
        Ok(if self.marks.len() == 1 {
            format!("marked {attempt} as A, the reference{not_a_fit}")
        } else {
            format!("marked {attempt} as {letter}, a candidate{not_a_fit}")
        })
    }

    /// The `compare` command.
    pub(super) fn cmd_compare(&mut self, argument: &str) -> Result<String, String> {
        let mut words = argument.split_whitespace();
        match words.next() {
            // `compare` is the comparison of the marks. While they stand it is the
            // one already built, at the candidate and cursor it was left on.
            None | Some("marked") => {
                let stands = self
                    .comparison
                    .as_ref()
                    .is_some_and(|state| state.built_from == self.marks);
                if stands && !matches!(self.view, MainView::Compare(_)) {
                    self.return_to_comparison()
                } else {
                    self.build_comparison()
                }
            }
            // The reference against the selected run, as the one candidate.
            Some("with") => {
                let Some(key) = self
                    .selected_entry()
                    .and_then(|e| e.project_run())
                    .map(|(p, a)| (p.to_path_buf(), a.to_string()))
                else {
                    return Err(
                        "compare with: the selected artifact is not a project run".into()
                    );
                };
                let Some(reference) = self.marks.first().cloned() else {
                    return Err(
                        "compare with: mark the reference first (m on it), then select the candidate"
                            .into(),
                    );
                };
                if reference == key {
                    return Err(format!(
                        "compare with: {} is the reference A; select the candidate",
                        key.1
                    ));
                }
                self.marks = vec![reference, key];
                self.build_comparison()
            }
            Some("show") => {
                let Some(state) = &mut self.comparison else {
                    return Err("compare: no comparison is shown; `compare` first".into());
                };
                let letter = words
                    .next()
                    .and_then(|w| w.chars().next())
                    .ok_or("compare show: name a candidate by its letter (B, C, ...)")?
                    .to_ascii_uppercase();
                let attempt = state
                    .attempt_of(letter)
                    .ok_or_else(|| format!("compare show: no run is marked {letter}"))?
                    .to_string();
                let Some(position) = state
                    .comparison
                    .results
                    .iter()
                    .skip(1)
                    .position(|r| r.attempt_id == attempt)
                else {
                    return Err(format!(
                        "compare show: {attempt} is {}",
                        state.role_of(&attempt)
                    ));
                };
                state.candidate = position + 1;
                let pair = state.pair();
                if !matches!(self.view, MainView::Compare(_)) {
                    self.view = MainView::Compare(CompareView::Estimates);
                }
                self.plot_cursor = 0;
                self.events_cursor = 0;
                Ok(pair)
            }
            // One of the pair's runs on its own; the comparison stands and `compare`
            // (C) returns to it where it was.
            Some("open") => {
                let Some(state) = &self.comparison else {
                    return Err("compare: no comparison is shown; `compare` first".into());
                };
                let letter = match words.next().and_then(|w| w.chars().next()) {
                    Some(letter) => letter.to_ascii_uppercase(),
                    None => state.candidate_letter(),
                };
                let attempt = state
                    .attempt_of(letter)
                    .ok_or_else(|| format!("compare open: no run is marked {letter}"))?
                    .to_string();
                let project_dir = state.project.clone();
                let index = self
                    .opened
                    .iter()
                    .position(|e| {
                        e.project_run()
                            .is_some_and(|(p, a)| p == project_dir && a == attempt)
                    })
                    .ok_or_else(|| {
                        format!("compare open: {attempt} is not opened in the run list")
                    })?;
                let left = match self.view {
                    MainView::Compare(view) => {
                        Some((view, self.plot_cursor, self.events_cursor))
                    }
                    _ => None,
                };
                if let (Some(state), Some(left)) = (&mut self.comparison, left) {
                    state.left_at = Some(left);
                }
                self.selected = index;
                self.view = MainView::Observations;
                self.after_selection(None, true);
                self.focus = Focus::Runs;
                Ok(format!(
                    "opened {letter} {attempt}; the comparison stands: C (`compare`) returns to it"
                ))
            }
            Some("revise") => {
                let letter = words.next().and_then(|w| w.chars().next());
                let argument = match letter {
                    Some(letter) => format!("open {letter}"),
                    None => "open".to_string(),
                };
                let opened = self.run_command("compare", &argument)?;
                let revised = self.model_command("revise")?;
                Ok(format!("{opened}; {revised}"))
            }
            Some("clear") => {
                let origin = self.comparison.take().map(|state| state.origin);
                self.marks.clear();
                if matches!(self.view, MainView::Compare(_)) {
                    self.view = MainView::Observations;
                }
                // Back to the run, view and panel the comparison was started from.
                let Some((selected, view, focus)) = origin else {
                    return Ok("marks cleared".into());
                };
                if selected < self.opened.len() {
                    self.selected = selected;
                }
                self.after_selection(None, true);
                if self.view_available(view).is_ok() {
                    self.view = view;
                }
                self.focus = focus;
                Ok(format!(
                    "comparison and marks cleared; back to {}",
                    self.selected_entry().map(|e| e.name()).unwrap_or_default()
                ))
            }
            Some(word @ ("estimates" | "spectrum" | "subjects")) => {
                if self.comparison.is_none() {
                    return Err("compare: no comparison is shown; `compare` first".into());
                }
                self.view = MainView::Compare(match word {
                    "estimates" => CompareView::Estimates,
                    "spectrum" => CompareView::Spectrum,
                    _ => CompareView::Subjects,
                });
                self.focus = Focus::Plot;
                self.plot_cursor = 0;
                self.events_cursor = 0;
                Ok(format!("compare: {word}"))
            }
            Some(word @ ("next" | "prev" | "previous")) => {
                let Some(state) = &mut self.comparison else {
                    return Err("compare: no comparison is shown; `compare` first".into());
                };
                let candidates = state.comparison.results.len().saturating_sub(1);
                if candidates == 0 {
                    return Err("compare: no compared candidate".into());
                }
                let current = state.candidate.max(1) - 1;
                let next = if word == "next" {
                    (current + 1) % candidates
                } else {
                    (current + candidates - 1) % candidates
                };
                state.candidate = next + 1;
                let id = state.comparison.results[next + 1].attempt_id.clone();
                let letter = state.candidate_letter();
                if !matches!(self.view, MainView::Compare(_)) {
                    self.view = MainView::Compare(CompareView::Estimates);
                }
                self.plot_cursor = 0;
                self.events_cursor = 0;
                Ok(format!(
                    "candidate {letter}: {id} ({} of {candidates} compared)",
                    next + 1
                ))
            }
            Some("save") => {
                let name = words.next().map(str::to_string);
                let Some(state) = &mut self.comparison else {
                    return Err("compare save: no comparison is shown".into());
                };
                let store = Store::open(&state.project)
                    .map_err(|e| format!("compare save: {e}"))?;
                let write = store
                    .record_comparison(&state.comparison)
                    .map_err(|e| format!("compare save: {e}"))?;
                let id = state.comparison.comparison_id.clone();
                if let Some(name) = &name {
                    store
                        .set_ref(
                            name,
                            RefTarget {
                                kind: RefKind::Comparison,
                                id: id.clone(),
                            },
                        )
                        .map_err(|e| format!("compare save: {e}"))?;
                }
                state.recorded = Some(id.clone());
                Ok(format!(
                    "recorded {id}{}{} in {}",
                    match write {
                        project::ManifestWrite::Written => "",
                        project::ManifestWrite::Identical => " (already recorded)",
                    },
                    name.map(|n| format!(" as `{n}`")).unwrap_or_default(),
                    state.project.join("manifests/comparisons").display()
                ))
            }
            Some(other) => Err(format!(
                "compare: `{other}` is not with, estimates, spectrum, subjects, next, prev, show, open, save or clear"
            )),
        }
    }

    /// The `decide` command.
    pub(super) fn cmd_decide(&mut self, argument: &str) -> Result<String, String> {
        let (choice, rationale) = argument
            .split_once(char::is_whitespace)
            .map(|(c, r)| (c, r.trim()))
            .unwrap_or((argument, ""));
        if choice.is_empty() {
            return Err("decide: A, B, an attempt id or indeterminate, then the rationale".into());
        }
        if rationale.is_empty() {
            return Err("decide: a rationale is needed after the choice".into());
        }
        let Some(state) = &mut self.comparison else {
            return Err("decide: no comparison is shown; `compare` first".into());
        };
        // A single letter is a mark: A the reference, B, C, ... the candidates in
        // the order they were named; the store refuses one that was not compared.
        let letter = match choice.chars().collect::<Vec<_>>()[..] {
            [letter] if letter.is_ascii_alphabetic() => Some(letter),
            _ => None,
        };
        let outcome = match (choice, letter) {
            ("indeterminate" | "none", _) => Outcome::Indeterminate,
            (_, Some(letter)) => Outcome::Selected {
                attempt_id: state
                    .attempt_of(letter)
                    .ok_or_else(|| {
                        format!("decide: no run is marked {}", letter.to_ascii_uppercase())
                    })?
                    .to_string(),
            },
            (id, None) => Outcome::Selected {
                attempt_id: id.to_string(),
            },
        };
        let store = Store::open(&state.project).map_err(|e| format!("decide: {e}"))?;
        // A decision rests on a recorded comparison: record it first where it is not.
        let recorded_now = state.recorded.is_none();
        if state.recorded.is_none() {
            store
                .record_comparison(&state.comparison)
                .map_err(|e| format!("decide: {e}"))?;
            state.recorded = Some(state.comparison.comparison_id.clone());
        }
        let recorder = self.fixed_recorder.clone().unwrap_or_else(|| Recorder {
            agent: Agent {
                frontend: "mantra-ui".into(),
                user: std::env::var("USER").ok().filter(|u| !u.is_empty()),
            },
            recorded_at: mantra_api::bundle::format_utc_rfc3339(std::time::SystemTime::now()),
        });
        let decision = project::decide(
            &store,
            DecisionInput {
                comparison: state.comparison.comparison_id.clone(),
                exclusions: Vec::new(),
                criteria: Vec::new(),
                outcome,
                rationale: rationale.to_string(),
                supersedes: None,
            },
            &recorder,
        )
        .map_err(|e| format!("decide: {e}"))?;
        store
            .record_decision(&decision)
            .map_err(|e| format!("decide: {e}"))?;
        state.decided = Some(decision.decision_id.clone());
        state.decided_detail = Some((
            match &decision.outcome {
                Outcome::Selected { attempt_id } => format!(
                    "{} {attempt_id} selected",
                    state
                        .letter_of(attempt_id)
                        .map(String::from)
                        .unwrap_or_default()
                ),
                Outcome::Indeterminate => "indeterminate".into(),
            },
            decision.rationale.clone(),
        ));
        Ok(format!(
            "decision recorded in the project ({}): {}, because: {}; decision {}, over comparison {}{}",
            state.project.join("manifests/decisions").display(),
            match &decision.outcome {
                Outcome::Selected { attempt_id } => format!(
                    "selected {} {attempt_id}",
                    state.letter_of(attempt_id).map(String::from).unwrap_or_default()
                ),
                Outcome::Indeterminate => "indeterminate".into(),
            },
            decision.rationale,
            views::short_hash(&decision.decision_id),
            views::short_hash(&decision.comparison),
            if recorded_now { " (the comparison was recorded with it)" } else { "" }
        ))
    }
}
