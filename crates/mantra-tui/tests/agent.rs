//! An optional coding agent behind the palette (issue #189, Stage 6), held with a deterministic
//! stand-in agent (`tests/fixtures/fake-agent`): `@TEXT` sends the redacted screen and the
//! command registry, the answer is reviewed before anything runs, an accepted proposal runs
//! through the one dispatch journaled as the agent's, a proposal that is not a workspace command
//! is refused, a broken, failing or hung agent is said so, and the workspace without an agent is
//! the same workspace. `on_demand_*` asks a real model (`just on-demand tui-agent`).

// Off unix the tests that use some of these are compiled out (issue #369).
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use mantra_tui::action::Action;
use mantra_tui::agent::{AgentConfig, ProposalStatus};
use mantra_tui::theme::Theme;
use mantra_tui::{App, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fake_agent() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/fake-agent")
        .display()
        .to_string()
}

fn workspace(agent: Option<&str>) -> App {
    let mut app = App::open(
        vec![
            root().join("validation/basic/fixtures/simple_initial.model.json"),
            root().join("validation/basic/fixtures/simple_population.events.json"),
        ],
        Theme::plain(),
    );
    app.agent = agent.map(|a| AgentConfig::parse(a).unwrap());
    app
}

/// `value` holds to the committed, generated schema `schemas/{name}.schema.json` (issue #335).
fn assert_valid(name: &str, value: &serde_json::Value) {
    let path = root().join(format!("schemas/{name}.schema.json"));
    let schema: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let validator = jsonschema::draft202012::new(&schema).unwrap();
    if let Err(error) = validator.validate(value) {
        panic!("{name}: {error}\n{value:#}");
    }
}

fn ask(app: &mut App, question: &str) {
    app.handle(Action::FocusPalette);
    for c in format!("@{question}").chars() {
        app.handle(Action::Char(c));
    }
    app.handle(Action::Enter);
}

fn answered(app: &mut App, limit: Duration) {
    let start = Instant::now();
    while app.agent_waiting.is_some() {
        app.handle(Action::Tick);
        assert!(
            start.elapsed() < limit,
            "the agent did not answer: {}",
            app.status
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn without_an_agent_the_palette_says_so_and_nothing_else_changes() {
    let mut app = workspace(None);
    ask(&mut app, "fit this");
    assert!(app.status.contains("no agent"), "{}", app.status);
    assert!(app.status.contains("none is configured by default"));
    assert!(!app.dispatch("accept", "1", "palette"));
    assert!(app.exchange.is_none());
    assert!(AgentConfig::parse("").is_err());
}

#[test]
// Unix only (issue #369): the stand-in agent `tests/fixtures/fake-agent` is a shell script.
#[cfg(unix)]
fn an_agent_sees_the_redacted_screen_and_the_commands_and_proposes_only_what_is_accepted() {
    let mut app = workspace(Some(&fake_agent()));
    ask(&mut app, "echo what do you see");
    assert_eq!(app.view, MainView::Agent);
    answered(&mut app, Duration::from_secs(30));
    // What the agent was sent: the request, as its answer echoes it back.
    let exchange = app.exchange.clone().unwrap();
    let request: serde_json::Value = serde_json::from_str(&exchange.message).unwrap();
    assert_eq!(
        request["schema_version"],
        "mantra.ui-agent-request/v1alpha2"
    );
    assert_valid("ui-agent-request", &request);
    assert_valid("ui-diagnostic", &request["screen"]);
    assert!(request["history"].as_array().unwrap().is_empty());
    assert_eq!(request["history_dropped"], 0);
    let session = request["session_id"].as_str().unwrap().to_string();
    assert_eq!(session.len(), 16);
    // What each artifact reports: the model and events carry their status, and no fit.
    let reported = request["reported"].as_array().unwrap();
    assert_eq!(
        reported.len(),
        request["screen"]["artifacts"].as_array().unwrap().len()
    );
    assert!(reported.iter().all(|r| r.get("fit").is_none()));
    assert_eq!(request["question"], "echo what do you see");
    assert_eq!(
        request["screen"]["schema_version"],
        "mantra.ui-diagnostic/v1alpha1"
    );
    let commands = request["commands"].as_array().unwrap();
    let fit = commands.iter().find(|c| c["id"] == "fit").unwrap();
    assert_eq!(fit["available"], true);
    let decide = commands.iter().find(|c| c["id"] == "decide").unwrap();
    assert_eq!(decide["available"], false);
    assert!(decide["unavailable_because"].is_string());
    assert!(commands
        .iter()
        .all(|c| c["id"] != "ask" && c["id"] != "quit"));
    // Redacted: no directory reaches the agent.
    let text = request.to_string();
    assert!(
        !text.contains(&root().display().to_string()),
        "a path reached the agent"
    );

    // Proposals: reviewed, never run on their own.
    let journal = app.journal.len();
    ask(&mut app, "propose a fit");
    answered(&mut app, Duration::from_secs(30));
    assert!(
        app.status.contains("3 proposals to review"),
        "{}",
        app.status
    );
    assert!(app.status.contains("2 refused"), "{}", app.status);
    let exchange = app.exchange.clone().unwrap();
    assert_eq!(exchange.agent, "fake-agent");
    assert!(matches!(
        exchange.proposals[3].status,
        ProposalStatus::Refused { .. }
    ));
    assert!(matches!(
        exchange.proposals[4].status,
        ProposalStatus::Refused { .. }
    ));
    assert_eq!(
        app.journal.len(),
        journal + 1,
        "only the question was a command: no proposal ran"
    );
    let page = exchange.text(&|id| app.availability(id));
    assert!(page.contains("1. fit --max-iterations 2"), "{page}");
    assert!(page.contains("it submits a job"), "{page}");
    assert!(
        page.contains("refused: `rm` is not a workspace command"),
        "{page}"
    );
    // Accepting one runs it through the same dispatch, journaled as the agent's.
    assert!(app.dispatch("accept", "1", "palette"), "{}", app.status);
    assert_eq!(app.view, MainView::Request);
    let last = app.journal.iter().rev().nth(1).unwrap();
    assert_eq!(last.source, "agent");
    assert_eq!(last.command, "fit");
    assert!(matches!(
        app.exchange.as_ref().unwrap().proposals[0].status,
        ProposalStatus::Accepted { ok: true, .. }
    ));
    // Once only, and a refused one never runs.
    assert!(!app.dispatch("accept", "1", "palette"));
    assert!(app.status.contains("is not pending"), "{}", app.status);
    assert!(!app.dispatch("accept", "4", "palette"));
    assert!(!app.dispatch("accept", "9", "palette"));
    assert!(app.status.contains("1 to 5"), "{}", app.status);
    assert!(app.dispatch("reject", "all", "palette"));
    assert!(
        app.status.contains("rejected 2 proposals"),
        "{}",
        app.status
    );
    // The diagnostic record names the agent's commands as the agent's.
    let record = mantra_tui::diagnostic::record(&app, false);
    let sources: Vec<&str> = record["commands"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["source"].as_str())
        .collect();
    assert!(sources.contains(&"agent"), "{sources:?}");
}

#[test]
// Unix only (issue #369): the stand-in agent `tests/fixtures/fake-agent` is a shell script.
#[cfg(unix)]
fn a_broken_failing_or_hung_agent_is_said_so_and_leaves_the_workspace_as_it_was() {
    let mut app = workspace(Some(&fake_agent()));
    for (question, said) in [
        ("garbage please", "holds no JSON object"),
        (
            "wrong version",
            "this workspace reads mantra.ui-agent-response/v1alpha1",
        ),
        ("fail now", "agent crashed"),
    ] {
        ask(&mut app, question);
        answered(&mut app, Duration::from_secs(30));
        assert!(app.status.contains(said), "{question}: {}", app.status);
    }
    ask(&mut app, "hang forever");
    assert!(app.agent_waiting.is_some());
    assert!(!app.dispatch("ask", "again", "palette"));
    assert!(app.status.contains("still answering"), "{}", app.status);
    app.handle(Action::Escape);
    assert!(app.agent_waiting.is_none());
    assert!(app.status.contains("stopped fake-agent"), "{}", app.status);
    let mut missing = workspace(Some("/no/such/agent"));
    ask(&mut missing, "anything");
    assert!(
        missing.status.contains("did not start"),
        "{}",
        missing.status
    );
}

fn draw(app: &mut App) -> String {
    let mut terminal = Terminal::new(TestBackend::new(160, 50)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    mantra_tui::screen_lines(terminal.backend().buffer()).join("\n")
}

#[test]
// Unix only (issue #369): the stand-in agent `tests/fixtures/fake-agent` is a shell script.
#[cfg(unix)]
fn the_agent_page_says_what_it_waits_for_and_shows_the_answer_with_each_proposals_effect() {
    // No agent configured: the page says how to configure one.
    let mut none = workspace(None);
    none.view = MainView::Agent;
    let page = draw(&mut none);
    assert!(
        page.contains("no agent: start the workspace with --agent CMD"),
        "{page}"
    );

    // An agent, no question yet: the page says how to ask.
    let mut app = workspace(Some(&fake_agent()));
    app.view = MainView::Agent;
    let page = draw(&mut app);
    assert!(
        page.contains("no question asked: `@TEXT` in the palette asks the agent"),
        "{page}"
    );

    // Waiting: the question, and how to stop it.
    ask(&mut app, "hang forever");
    let page = draw(&mut app);
    assert!(page.contains("asked fake-agent: hang forever"), "{page}");
    assert!(
        page.contains("waiting for its answer; Esc stops it"),
        "{page}"
    );
    app.handle(Action::Escape);
    assert!(app.agent_waiting.is_none());

    // Answered: the message, each proposal with its effect, and the refused ones by name.
    ask(&mut app, "propose a fit");
    answered(&mut app, Duration::from_secs(30));
    app.view = MainView::Agent;
    let page = draw(&mut app);
    assert!(page.contains("5 proposals"), "{page}");
    assert!(page.contains("1. fit --max-iterations 2"), "{page}");
    assert!(page.contains("it submits a job"), "{page}");
    assert!(
        page.contains("refused: `rm` is not a workspace command"),
        "{page}"
    );
}

/// One question to a real model through the hub's `navigator` (the `agents/` submodule, issue
/// #335; `just on-demand tui-agent`): the exchange is written to
/// `validation/tui/reports/agent_session.json`, stamped.
#[test]
#[ignore = "on demand: run with just tui-agent"]
fn on_demand_a_hub_agent_answers_through_the_contract() {
    let navigator = root().join("agents/packages/agents/bin/mantra-agent-navigator.ts");
    assert!(
        navigator.exists(),
        "the agents/ submodule is not checked out (git submodule update --init agents)"
    );
    let mut app = workspace(Some(&format!("bun {}", navigator.display())));
    let question = "Fit this model to these data with at most 5 iterations, then submit it.";
    ask(&mut app, question);
    answered(&mut app, Duration::from_secs(300));
    let exchange = app
        .exchange
        .clone()
        .unwrap_or_else(|| panic!("{}", app.status));
    let mut accepted = Vec::new();
    for index in 0..exchange.proposals.len() {
        let proposal = &exchange.proposals[index];
        if proposal.status == ProposalStatus::Pending && proposal.command != "submit" {
            let ok = app.dispatch("accept", &(index + 1).to_string(), "palette");
            accepted.push(serde_json::json!({
                "proposal": index + 1, "command": proposal.command, "argument": proposal.argument,
                "ran": ok, "status": app.status,
            }));
        }
    }
    let report = serde_json::json!({
        "schema_version": "mantra.validation-report/tui-agent",
        "agent": "agents/ navigator (the mantra-agents hub, its default provider)",
        "question": question,
        "message": exchange.message,
        "proposals": exchange.proposals,
        "accepted_except_submit": accepted,
        "request_page_objective": app.request.as_ref().and_then(|r| r.preview.as_ref().ok()).and_then(|p| p.fit.as_ref()).map(|f| f.objective.clone()),
    });
    let path = root().join("validation/tui/reports/agent_session.json");
    let mut text = serde_json::to_string_pretty(&report).unwrap();
    text.push('\n');
    std::fs::write(&path, text).unwrap();
    let status = std::process::Command::new("python3")
        .args(["-c", "import json,sys; sys.path.insert(0,'validation/scripts'); import evidence_provenance as e; p=sys.argv[1]; r=json.load(open(p)); e.stamp(r,'.'); open(p,'w').write(json.dumps(r,indent=2)+'\\n')", path.to_str().unwrap()])
        .current_dir(root())
        .status()
        .unwrap();
    assert!(status.success());
    assert!(
        exchange
            .proposals
            .iter()
            .all(|p| !matches!(p.status, ProposalStatus::Refused { .. })),
        "every proposal is a workspace command: {:?}",
        exchange.proposals
    );
    assert!(
        exchange.proposals.iter().any(|p| p.command == "fit"),
        "{:?}",
        exchange.proposals
    );
}

#[test]
// Unix only (issue #369): the stand-in agent `tests/fixtures/fake-agent` is a shell script.
#[cfg(unix)]
fn a_later_request_carries_the_sessions_earlier_exchanges_and_what_became_of_them() {
    let mut app = workspace(Some(&fake_agent()));
    ask(&mut app, "propose a fit");
    answered(&mut app, Duration::from_secs(30));
    assert!(app.dispatch("accept", "2", "palette"), "{}", app.status);
    assert!(app.dispatch("reject", "1", "palette"), "{}", app.status);
    ask(&mut app, "echo what happened");
    answered(&mut app, Duration::from_secs(30));
    let first: serde_json::Value =
        serde_json::from_str(&app.exchange.clone().unwrap().message).unwrap();
    assert_valid("ui-agent-request", &first);
    let history = first["history"].as_array().unwrap();
    assert_eq!(history.len(), 1, "{history:?}");
    assert_eq!(history[0]["question"], "propose a fit");
    assert_eq!(history[0]["agent"], "fake-agent");
    let proposals = history[0]["proposals"].as_array().unwrap();
    let statuses: Vec<&str> = proposals
        .iter()
        .map(|p| p["status"].as_str().unwrap())
        .collect();
    assert_eq!(
        statuses,
        ["rejected", "accepted", "pending", "refused", "refused"]
    );
    assert_eq!(proposals[1]["ok"], true);
    assert!(proposals[0].get("ok").is_none());
    // The next request carries both, the echo's own answer last, under one session id.
    ask(&mut app, "echo again");
    answered(&mut app, Duration::from_secs(30));
    let second: serde_json::Value =
        serde_json::from_str(&app.exchange.clone().unwrap().message).unwrap();
    assert_eq!(second["session_id"], first["session_id"]);
    let history = second["history"].as_array().unwrap();
    assert_eq!(history.len(), 2);
    assert_eq!(history[1]["question"], "echo what happened");
    assert_eq!(
        history[1]["truncated"], true,
        "the echoed request is longer than the limit"
    );
    assert_eq!(
        history[1]["message"].as_str().unwrap().chars().count(),
        mantra_cli::ui_contract::HISTORY_TEXT_LIMIT
    );
}

#[test]
// Unix only (issue #369): the stand-in agent `tests/fixtures/fake-agent` is a shell script.
#[cfg(unix)]
fn a_request_reports_a_fits_own_convergence_flag_never_its_run_status() {
    // The golden bundle: a completed run whose fit states its own flag.
    let mut app = App::open(
        vec![root().join("validation/run-bundle/golden_bundle")],
        Theme::plain(),
    );
    app.agent = Some(AgentConfig::parse(&fake_agent()).unwrap());
    ask(&mut app, "echo is it converged");
    answered(&mut app, Duration::from_secs(30));
    let request: serde_json::Value =
        serde_json::from_str(&app.exchange.clone().unwrap().message).unwrap();
    assert_valid("ui-agent-request", &request);
    let reported = &request["reported"][0];
    let fit = &reported["fit"];
    let flag = app.opened[0].fit().unwrap().converged;
    assert_eq!(fit["converged"], flag);
    assert_eq!(
        fit["objective"],
        app.opened[0].fit().unwrap().objective_name()
    );
    assert_eq!(reported["status"], app.opened[0].status_word());
}

#[test]
// Unix only (issue #369): the stand-in agent `tests/fixtures/fake-agent` is a shell script.
#[cfg(unix)]
fn a_scripted_wait_lets_a_headless_run_accept_a_proposal_after_it_arrives() {
    // Waits for the answer, then accepts: the proposal runs as the agent's.
    let mut app = workspace(Some(&fake_agent()));
    ask(&mut app, "propose a fit");
    assert!(app.agent_waiting.is_some());
    app.handle(Action::WaitAgent(Some(30)));
    assert!(app.agent_waiting.is_none(), "{}", app.status);
    assert!(app.exchange.is_some());
    assert!(app.dispatch("accept", "2", "palette"), "{}", app.status);
    assert!(app
        .journal
        .iter()
        .any(|e| e.source == "agent" && e.command == "plot"));
    // A hung agent: the wait ends at its limit and says so, the agent still being asked.
    ask(&mut app, "hang forever");
    assert!(app.agent_waiting.is_some(), "{}", app.status);
    let started = Instant::now();
    app.handle(Action::WaitAgent(Some(1)));
    assert!(started.elapsed() < Duration::from_secs(10));
    assert!(app.agent_waiting.is_some());
    assert!(
        app.status.contains("had not answered within 1 s"),
        "{}",
        app.status
    );
    app.handle(Action::Escape);
    // A failing agent: the wait ends with its failure on the status line.
    ask(&mut app, "fail now");
    app.handle(Action::WaitAgent(None));
    assert!(app.status.contains("agent crashed"), "{}", app.status);
    // No agent asked: said so.
    app.handle(Action::WaitAgent(None));
    assert!(
        app.status.contains("no agent is being asked"),
        "{}",
        app.status
    );
    // The script form reads back.
    for text in ["wait-agent", "wait-agent:30"] {
        let action = Action::parse(text).unwrap();
        assert_eq!(action.script().unwrap(), text);
    }
    assert!(Action::parse("wait-agent:soon").is_none());
}

#[test]
fn an_agents_answer_holds_to_the_published_response_schema() {
    for answer in [
        serde_json::json!({"schema_version": "mantra.ui-agent-response/v1alpha1", "message": "m",
            "proposals": [{"command": "fit", "argument": "", "rationale": "r"}]}),
        serde_json::json!({"message": "m"}),
    ] {
        assert_valid("ui-agent-response", &answer);
        assert!(mantra_tui::agent::parse_response(answer.to_string().as_bytes(), "q", "a").is_ok());
    }
}
