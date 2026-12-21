//! With nothing opened, each command that needs an artifact refuses by name and says what to open
//! first, never acting on a default: the model editor, a project figure or plotset, a remote job's
//! sync and retrieval, a fit, a fit of a revision and a binding's save.

use mantra_tui::App;

#[track_caller]
fn refused(app: &mut App, command: &str, argument: &str) -> String {
    match app.run_command(command, argument) {
        Ok(message) => panic!("`{command} {argument}` ran: {message}"),
        Err(message) => message,
    }
}

#[test]
fn the_model_editor_with_nothing_opened_points_at_model_new() {
    let mut app = App::default();
    for leaf in ["commit", "check", "show", "revert"] {
        assert_eq!(
            refused(&mut app, "model", leaf),
            "model: nothing is opened; `model new PATH` starts a model",
            "model {leaf}"
        );
    }
    assert_eq!(
        refused(&mut app, "model", "revise"),
        "model revise: the selected artifact is not a project run; a model file is edited as it \
         is (`model LEAF ...`)"
    );
}

#[test]
fn a_figure_or_plotset_needs_a_project_and_a_name() {
    let mut app = App::default();
    assert_eq!(
        refused(&mut app, "plotset", ""),
        "plotset: name a plotset (an id or ref name)"
    );
    assert_eq!(
        refused(&mut app, "plotset", "covariates"),
        "figures: open a project run or start with --project"
    );
    assert_eq!(
        refused(&mut app, "figure", ""),
        "figure: give a figure ref, id or short id, or next|prev"
    );
}

#[test]
fn a_remote_command_needs_a_job_at_another_site() {
    let mut app = App::default();
    for command in ["sync", "retrieve"] {
        assert_eq!(
            refused(&mut app, command, ""),
            format!(
                "{command}: the selected artifact is not a job at another site (`submit --profile \
                 PATH`)"
            )
        );
    }
}

#[test]
fn a_fit_or_a_binding_save_needs_what_it_acts_on() {
    let mut app = App::default();
    assert_eq!(
        refused(&mut app, "fit", ""),
        "fit: nothing is opened: open a model and its events first"
    );
    assert_eq!(
        refused(&mut app, "fit", "revision"),
        "fit revision: select a project run, `model commit` a revision, or name REVISION VIEW"
    );
    assert_eq!(
        refused(&mut app, "bind", "save x"),
        "bind save: the selected artifact is not a data binding"
    );
    for command in [
        "plot", "window", "cancel", "endpoint", "curves", "mark", "detach",
    ] {
        assert_eq!(
            refused(&mut app, command, "1"),
            format!("{command}: nothing is opened"),
        );
    }
}

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

#[test]
fn a_model_file_opened_without_a_draft_is_read_by_the_cli_leaf_and_events_have_none() {
    let mut app = App::open(
        vec![fixture("one_compartment_oral.model.json")],
        mantra_tui::theme::Theme::full(),
    );
    app.run_command("model", "status").unwrap();
    assert!(
        app.model_output.contains("compiles"),
        "{}",
        app.model_output
    );
    app.run_command("model", "status --format json").unwrap();
    let status: serde_json::Value = serde_json::from_str(&app.model_output).unwrap();
    assert!(status.is_object(), "{status}");

    let mut events = App::open(
        vec![fixture("one_compartment_oral.events.json")],
        mantra_tui::theme::Theme::plain(),
    );
    let message = refused(&mut events, "model", "status");
    assert!(
        message.starts_with("model: the selected artifact (")
            && message.ends_with(") carries no model package"),
        "{message}"
    );
}

#[test]
fn the_full_theme_has_every_colour_and_glyph() {
    let full = mantra_tui::theme::Theme::full();
    assert_eq!(full.depth, mantra_tui::theme::ColorDepth::Full);
    assert!(full.glyphs);
}

#[test]
fn each_proposal_that_writes_or_starts_says_what_it_does() {
    use mantra_tui::agent::{Proposal, ProposalStatus};
    let consequence = |command: &str, argument: &str| {
        Proposal {
            command: command.into(),
            argument: argument.into(),
            rationale: String::new(),
            status: ProposalStatus::Pending,
        }
        .consequence()
    };
    for (command, argument, said) in [
        ("submit", "", "submits a job"),
        ("cancel", "", "requests a job's cancellation"),
        ("decide", "A because", "records a decision in the project"),
        (
            "project",
            "ls",
            "runs a `mantra project` leaf, which may write the project",
        ),
        ("bind", "save out.json", "writes the bound events"),
        ("model", "save", "writes the model file"),
        ("model", "commit", "records a revision in the project"),
        ("model", "new m.json", "writes a new model file"),
        ("compare", "save", "records the comparison"),
        ("export", "f.svg", "writes a figure's export"),
        ("report", "r.json", "writes the diagnostic record"),
        ("retrieve", "", "copies a job's result here"),
    ] {
        assert_eq!(
            consequence(command, argument),
            Some(said),
            "{command} {argument}"
        );
    }
    assert_eq!(consequence("report", ""), None);
    assert_eq!(consequence("model", "show"), None);
    assert_eq!(consequence("fit", ""), None);
}
