//! Every command's dispatch, availability and run.

use super::*;

impl App {
    /// `report [--full] [PATH]`: the diagnostic record of this screen, shown or written.
    pub(super) fn report_command(&mut self, argument: &str) -> Result<String, String> {
        let words =
            crate::command::split_arguments(argument).map_err(|e| format!("report: {e}"))?;
        let full = words.iter().any(|w| w == "--full");
        let rest: Vec<&String> = words.iter().filter(|w| *w != "--full").collect();
        let form = if full {
            "full: paths, subject ids and the replay script are in it"
        } else {
            "paths are file names, subject ids and typed text withheld"
        };
        match rest.as_slice() {
            [] => {
                self.report = Some((crate::diagnostic::text(self, full), full, 0));
                Ok(format!(
                    "this is what `report PATH` writes ({form}); y copies it, f toggles the full form, Esc closes"
                ))
            }
            [path] => {
                let path = expand_home(path);
                let text = crate::diagnostic::text(self, full);
                std::fs::write(&path, &text)
                    .map_err(|e| format!("report: write {}: {e}", path.display()))?;
                Ok(format!(
                    "wrote the diagnostic record to {} ({} commands; {form})",
                    path.display(),
                    self.journal.len()
                ))
            }
            _ => Err("report: [--full] and at most one PATH".into()),
        }
    }

    /// Runs a command for the palette, a key or a contextual action: the status line always
    /// says how it ended, and the journal keeps it. True when it ran.
    pub fn dispatch(&mut self, id: &str, argument: &str, source: &'static str) -> bool {
        self.fell_back = false;
        self.touch();
        let result = self.run_command(id, argument);
        self.touch();
        // Whatever the command opened is watched from now.
        self.stamp_files(false);
        let (ok, message) = match result {
            Ok(message) => (true, message),
            Err(message) => (false, message),
        };
        let kind = match (ok, id) {
            (false, _) => StateKind::Fail,
            (true, "cancel") => StateKind::Warn,
            (true, _) if self.fell_back => StateKind::Warn,
            (true, _) => StateKind::Ok,
        };
        self.set_status(message.clone(), kind);
        if self.journal.len() == JOURNAL_CAPACITY {
            self.journal.pop_front();
        }
        self.journal.push_back(JournalEntry {
            source,
            command: id.to_string(),
            argument: argument.to_string(),
            ok,
            message,
        });
        ok
    }

    /// The selected job's state, where the selected artifact is a job.
    pub fn selected_job_state(&self) -> Option<JobState> {
        self.selected_entry()
            .and_then(|e| e.progress())
            .and_then(|p| p.job_state())
    }

    pub fn availability(&self, id: &str) -> Availability {
        let entry = self.selected_entry();
        let unavailable = |why: &str| Availability::Unavailable(why.to_string());
        match id {
            "subject" | "events" => match entry {
                Some(e)
                    if e.events().is_some()
                        || e.simulation().is_some()
                        || e.diagnostics().is_some()
                        || e.fit().is_some_and(|f| f.population_evaluation.is_some()) =>
                {
                    Availability::Available
                }
                Some(_) => unavailable("the selected artifact has no events"),
                None => unavailable("nothing is opened"),
            },
            "plot" | "log" | "window" => match entry {
                Some(e)
                    if e.events().is_some()
                        || e.fit().is_some()
                        || e.progress().is_some()
                        || e.simulation().is_some()
                        || e.diagnostics().is_some()
                        // A result or a document opened on its own has its page and figure.
                        || e.stage_result().is_some()
                        || e.pipeline().is_some()
                        || e.check().is_some()
                        || e.figure().is_some() =>
                {
                    Availability::Available
                }
                Some(_) => unavailable("the selected artifact has nothing to plot"),
                None => unavailable("nothing is opened"),
            },
            "endpoint" => match entry {
                Some(e) if e.model().is_some_and(|m| m.scientific_model.endpoints.len() > 1) => {
                    Availability::Available
                }
                Some(e) if e.model().is_some() => unavailable("the model declares one endpoint"),
                Some(_) => unavailable("the selected artifact carries no model to name its endpoints"),
                None => unavailable("nothing is opened"),
            },
            "stage" => match entry {
                Some(e) if e.pipeline().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact is not a pipeline's result"),
                None => unavailable("nothing is opened"),
            },
            "panel" => {
                if self.figure_panels().len() > 1 {
                    Availability::Available
                } else {
                    unavailable("the figure shown has one panel")
                }
            }
            "check" => match entry {
                Some(e) if e.check().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact is not a predictive check's summary"),
                None => unavailable("nothing is opened"),
            },
            "replicate" => match entry {
                Some(e) if e.simulation().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact is not a simulation report"),
                None => unavailable("nothing is opened"),
            },
            "curves" => match entry {
                Some(e) if !e.output_traces().is_empty() => Availability::Available,
                Some(_) => unavailable("the selected run holds no output trace"),
                None => unavailable("nothing is opened"),
            },
            "residual" => match entry {
                Some(e) if e.diagnostics().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact has no diagnostics"),
                None => unavailable("nothing is opened"),
            },
            "cancel" => match entry.and_then(|e| e.job()) {
                Some(_) => match self.selected_job_state() {
                    Some(JobState::Submitted | JobState::Running) => Availability::Available,
                    Some(JobState::Cancelling) => {
                        unavailable("a cancellation is already requested")
                    }
                    Some(state) => unavailable(&format!("the job is {}", state.word())),
                    None => unavailable("the job's state is not known"),
                },
                None => match entry {
                    Some(e) if e.progress().is_some() => {
                        unavailable("a progress file, not a job: nothing to cancel")
                    }
                    Some(_) => unavailable("the selected artifact is not a job"),
                    None => unavailable("nothing is opened"),
                },
            },
            "detach" => {
                if entry.is_some() {
                    Availability::Available
                } else {
                    unavailable("nothing is opened")
                }
            }
            "monitor" => match entry {
                Some(e) if e.progress().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact is not a progress stream or a job"),
                None => unavailable("nothing is opened"),
            },
            "details" | "runs" | "refresh" | "search" => {
                if entry.is_some() {
                    Availability::Available
                } else {
                    unavailable("nothing is opened")
                }
            }
            "mark" => match entry {
                Some(e) if e.project_run().is_some() => Availability::Available,
                Some(_) => unavailable("the selected artifact is not a project run"),
                None => unavailable("nothing is opened"),
            },
            "compare" => {
                // One mark is enough for `compare with`; the bare command says what it lacks.
                if self.comparison.is_some() || !self.marks.is_empty() {
                    Availability::Available
                } else {
                    unavailable("mark two project runs first (m)")
                }
            }
            "ask" => match (&self.agent, &self.agent_waiting) {
                (None, _) => unavailable("no agent: start the workspace with --agent CMD (or MANTRA_UI_AGENT); none is configured by default"),
                (Some(_), Some(_)) => unavailable("the agent is still answering; Esc stops it"),
                (Some(_), None) => Availability::Available,
            },
            "accept" | "reject" | "agent" => {
                if self.exchange.is_some() || self.agent_waiting.is_some() {
                    Availability::Available
                } else {
                    unavailable("the agent has not answered anything (`@TEXT` asks it)")
                }
            }
            "sync" | "retrieve" => {
                if self.selected_remote_job().is_some() {
                    Availability::Available
                } else {
                    unavailable("the selected artifact is not a job at another site (`submit --profile PATH`)")
                }
            }
            // `request COMMAND` prepares one, so it is there whenever something is opened.
            "request" if self.request.is_some() || entry.is_some() => Availability::Available,
            "request" | "set" | "unset" | "submit" => {
                if self.request.is_some() {
                    Availability::Available
                } else {
                    unavailable("no request: `fit` (or simulate, diagnostics, evaluate-population, or `request COMMAND`) on a model and its events first")
                }
            }
            "decide" => {
                if self.comparison.is_some() {
                    Availability::Available
                } else {
                    unavailable("no comparison is shown; `compare` first")
                }
            }
            _ => Availability::Available,
        }
    }

    /// Runs a command by id with its argument; the result is the status line.
    pub fn run_command(&mut self, id: &str, argument: &str) -> Result<String, String> {
        if let Availability::Unavailable(reason) = self.availability(id) {
            return Err(format!("{id}: {reason}"));
        }
        match id {
            "quit" => {
                self.quit = true;
                Ok("bye".into())
            }
            "help" => {
                self.help = !self.help;
                self.help_scroll = 0;
                Ok(if self.help {
                    "help shown; Esc closes it".into()
                } else {
                    "help closed".into()
                })
            }
            "open" => self.cmd_open(argument),
            "bind" => self.bind_command(argument),
            "ask" => {
                let question = argument.trim();
                if question.is_empty() {
                    return Err("ask: a question is needed (`@TEXT`)".into());
                }
                let config = self.agent.clone().expect("available only with an agent");
                let screen = crate::diagnostic::typed(self, false);
                let reported = crate::diagnostic::reported(self);
                // Earlier exchanges, the one under review last.
                let history: Vec<crate::agent::Exchange> = self
                    .agent_history
                    .iter()
                    .chain(self.exchange.iter())
                    .cloned()
                    .collect();
                let table: Vec<(&'static str, Availability)> = COMMANDS
                    .iter()
                    .map(|c| (c.id, self.availability(c.id)))
                    .collect();
                let availability = |id: &str| {
                    table
                        .iter()
                        .find(|(c, _)| *c == id)
                        .map(|(_, a)| a.clone())
                        .unwrap_or(Availability::Available)
                };
                let request = crate::agent::request(
                    &self.session_id,
                    question,
                    screen,
                    &history,
                    reported,
                    &availability,
                );
                self.agent_waiting = Some(
                    crate::agent::Waiting::start(&config, &request)
                        .map_err(|e| format!("ask: {e}"))?,
                );
                self.view = MainView::Agent;
                self.model_scroll = (0, 0);
                Ok(format!(
                    "asked {}; its answer arrives on this page (Esc stops it); nothing it proposes runs until accepted",
                    config.name()
                ))
            }
            "agent" => {
                self.view = MainView::Agent;
                self.focus = Focus::Plot;
                self.model_scroll = (0, 0);
                Ok("the agent's last answer".into())
            }
            "accept" | "reject" => self.review_command(id, argument),
            "fit" | "simulate" | "diagnostics" | "evaluate-population" => {
                self.request_command(id, argument)
            }
            "request" if argument.trim().is_empty() => self.show_request("request"),
            "request" => self.request_named(argument),
            "set" | "unset" => {
                let mut words =
                    crate::command::split_arguments(argument).map_err(|e| format!("{id}: {e}"))?;
                if words.is_empty() {
                    return Err(format!("{id}: an option is needed (--FLAG)"));
                }
                let flag = words.remove(0);
                let request = self
                    .request
                    .as_mut()
                    .expect("available only with a request");
                let said = if id == "set" {
                    request.set(&flag, words)
                } else {
                    if !words.is_empty() {
                        return Err("unset: one option at a time".into());
                    }
                    request.unset(&flag)
                }
                .map_err(|e| format!("{id}: {e}"))?;
                request.refresh();
                self.show_request(&said)
            }
            "submit" => self.submit_command(argument),
            "project" => self.cmd_project(argument),
            "select" => self.cmd_select(argument),
            "refresh" => self.cmd_refresh(),
            "runs" => {
                self.focus = Focus::Runs;
                Ok("runs".into())
            }
            "events" => {
                self.focus = Focus::Events;
                if self.view == MainView::Monitor {
                    self.view = MainView::Observations;
                }
                Ok("events".into())
            }
            "details" => {
                self.focus = Focus::Details;
                Ok("details".into())
            }
            "plot" => self.cmd_plot(argument),
            "window" => self.cmd_window(argument),
            "monitor" => {
                self.view = MainView::Monitor;
                self.focus = Focus::Plot;
                Ok("monitor".into())
            }
            "subject" => self.cmd_subject(argument),
            "endpoint" => self.cmd_endpoint(argument),
            "stage" => self.cmd_stage(argument),
            "panel" => self.cmd_panel(argument),
            "check" => self.cmd_check(argument),
            "mouse" => {
                self.mouse = match argument.trim() {
                    "" => !self.mouse,
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("mouse: `{other}` is not on or off")),
                };
                Ok(if self.mouse {
                    "mouse on: click selects, the wheel scrolls; the terminal's own selection needs its modifier (often Shift, Option on macOS)".into()
                } else {
                    "mouse off: the terminal selects text as it does anywhere".into()
                })
            }
            "curves" => self.cmd_curves(argument),
            "labels" => self.cmd_labels(),
            "log" => self.cmd_log(),
            "replicate" => self.cmd_replicate(argument),
            "residual" => self.cmd_residual(argument),
            "jobs" => self.cmd_jobs(argument),
            "cancel" if self.selected_remote_job().is_some() => {
                let dir = self.selected_remote_job().expect("checked");
                let (_, said) = self.run_mantra(&["job", "cancel", &dir.display().to_string()])?;
                self.reread_selected_job();
                Ok(format!("cancel: {}", said.replace('\n', "; ")))
            }
            "result" => self.cmd_result(),
            "sync" => self.cmd_sync(),
            "retrieve" => self.cmd_retrieve(),
            "cancel" => self.cmd_cancel(),
            "detach" => self.cmd_detach(),
            "model" => self.model_command(argument),
            "report" => self.report_command(argument),
            "plotset" => self.plotset_command(argument),
            "figure" => self.figure_command(argument),
            "export" => self.export_command(argument),
            "mark" => self.cmd_mark(argument),
            "compare" => self.cmd_compare(argument),
            "decide" => self.cmd_decide(argument),
            "search" => self.cmd_search(argument),
            other => Err(format!("`{other}` is not a command; `help` lists them")),
        }
    }

    /// `accept N` runs proposal N through the one dispatch, journaled as the agent's; `reject
    /// N|all` sets proposals aside. A proposal runs once.
    pub(super) fn review_command(&mut self, id: &str, argument: &str) -> Result<String, String> {
        let Some(exchange) = &self.exchange else {
            return Err(format!("{id}: the agent has not answered yet"));
        };
        let count = exchange.proposals.len();
        let pending =
            |p: &crate::agent::Proposal| p.status == crate::agent::ProposalStatus::Pending;
        if id == "reject" && argument.trim() == "all" {
            let exchange = self.exchange.as_mut().expect("checked");
            let mut rejected = 0;
            for proposal in exchange.proposals.iter_mut().filter(|p| pending(p)) {
                proposal.status = crate::agent::ProposalStatus::Rejected;
                rejected += 1;
            }
            return Ok(format!("rejected {rejected} proposals; none ran"));
        }
        let index = argument
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=count).contains(n))
            .ok_or_else(|| format!("{id}: a proposal's number, 1 to {count}"))?
            - 1;
        let proposal = exchange.proposals[index].clone();
        if !pending(&proposal) {
            return Err(format!(
                "{id}: proposal {} is not pending ({})",
                index + 1,
                serde_json::to_value(&proposal.status)
                    .ok()
                    .and_then(|v| v["status"].as_str().map(str::to_string))
                    .unwrap_or_default()
            ));
        }
        if id == "reject" {
            self.exchange.as_mut().expect("checked").proposals[index].status =
                crate::agent::ProposalStatus::Rejected;
            return Ok(format!(
                "rejected proposal {}: `{} {}`",
                index + 1,
                proposal.command,
                proposal.argument
            ));
        }
        let ok = self.dispatch(&proposal.command, &proposal.argument, "agent");
        let message = self.status.clone();
        if let Some(exchange) = self.exchange.as_mut() {
            exchange.proposals[index].status = crate::agent::ProposalStatus::Accepted {
                ok,
                message: message.clone(),
            };
        }
        // The command's own outcome is the status line; it is said to be the agent's.
        let line = format!(
            "accepted proposal {} (`{} {}`): {message}",
            index + 1,
            proposal.command,
            proposal.argument
        );
        if ok {
            Ok(line)
        } else {
            Err(line)
        }
    }
}
