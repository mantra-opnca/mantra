//! Figures beyond a run's own views: the diagnostic figures `mantra plot` builds from a
//! diagnostics report, a figure of several panels shown one at a time, a predictive check's
//! summary and a figure file opened on their own, and `export` of whatever is shown. Each is
//! the CLI's builder or renderer; the counts on the check's page are compared with the
//! document's own.

use mantra_tui::action::Action;
use mantra_tui::app::DiagnosticView;
use mantra_tui::open::Opened;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, Focus, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn theme() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: true,
    }
}

fn draw(app: &mut App) -> String {
    app.handle(Action::Resize(140, 44));
    let mut terminal = Terminal::new(TestBackend::new(140, 44)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-tui-figures-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_diagnostics_report_is_drawn_by_each_of_the_plot_commands_builders_and_refused_by_name() {
    let mut app = App::open(
        vec![root().join("validation/run-bundle/golden_bundle")],
        theme(),
    );
    // Observations against the individual prediction by default, another kind by name.
    assert_eq!(
        app.run_command("plot", "gof").unwrap(),
        "plot: goodness of fit"
    );
    assert_eq!(
        app.view,
        MainView::Diagnostic(DiagnosticView::GoodnessOfFit)
    );
    assert!(draw(&mut app).contains("OBSERVATIONS VS IPRED"));
    assert_eq!(
        app.run_command("plot", "gof pred").unwrap(),
        "plot: goodness of fit against pred"
    );
    assert!(draw(&mut app).contains("OBSERVATIONS VS PRED"));
    // EPRED is a simulation's, never the diagnostics report's: refused, the view unchanged.
    let refusal = app.run_command("plot", "gof epred").unwrap_err();
    assert!(refusal.contains("simulation"), "{refusal}");
    assert!(draw(&mut app).contains("OBSERVATIONS VS PRED"));
    assert!(app.run_command("plot", "gof nope").is_err());

    // The residual's histogram and QQ follow the residual the workspace is on.
    app.run_command("plot", "histogram").unwrap();
    assert!(draw(&mut app).contains("CWRES DISTRIBUTION"));
    app.run_command("plot", "qq").unwrap();
    assert!(draw(&mut app).contains("NORMAL QQ OF CWRES"));

    // The random effects are a panel per effect, shown one at a time: the title says which
    // and of how many, and `panel` and the brace keys step through them.
    app.run_command("plot", "random-effects").unwrap();
    let effects = app.figure_panels().len();
    assert!(effects >= 2, "{effects}");
    let first = draw(&mut app);
    assert!(
        first.contains(&format!("1/{effects} · DISTRIBUTION OF THE ETA ESTIMATES")),
        "{first}"
    );
    let status = app.run_command("panel", "next").unwrap();
    assert!(
        status.starts_with(&format!("panel 2 of {effects}: effect = ")),
        "{status}"
    );
    assert!(draw(&mut app).contains(&format!("2/{effects} · ")));
    app.focus = Focus::Plot;
    app.handle(Action::Char('}'));
    assert_eq!(app.panel, 2 % effects);
    app.handle(Action::Char('{'));
    app.handle(Action::Char('{'));
    assert_eq!(app.panel, 0);
    let refusal = app
        .run_command("panel", &(effects + 1).to_string())
        .unwrap_err();
    assert!(refusal.contains(&format!("1 to {effects}")), "{refusal}");
    // Another view starts at its first panel, and a figure of one panel has no other.
    app.run_command("plot", "qq").unwrap();
    assert_eq!(app.panel, 0);
    assert_eq!(
        app.run_command("panel", "next").unwrap_err(),
        "panel: the figure shown has one panel"
    );
    // `v` reaches the new views in the ring.
    app.run_command("plot", "residuals").unwrap();
    app.run_command("plot", "next").unwrap();
    assert_eq!(
        app.view,
        MainView::Diagnostic(DiagnosticView::GoodnessOfFit)
    );

    // An artifact with no diagnostics has none of them, and says which it lacks.
    let mut bare = App::open(
        vec![
            root().join("validation/basic/fixtures/simple_initial.model.json"),
            root().join("validation/basic/fixtures/simple_population.events.json"),
        ],
        theme(),
    );
    let refusal = bare.run_command("plot", "gof").unwrap_err();
    assert!(refusal.contains("has no diagnostics"), "{refusal}");
}

#[test]
fn a_vpc_summary_opens_on_its_figure_with_the_documents_own_counts_on_its_page() {
    let path = root().join("validation/vpc/reports/summaries/binless_aqr_stratified.json");
    let document: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let mut app = App::open(vec![path], theme());
    let entry = app.selected_entry().unwrap();
    assert_eq!(entry.kind_word(), "VPC summary");
    assert_eq!(entry.status_word(), "opened");
    assert_eq!(app.view, MainView::Document);
    // A stratum is a panel; the figure has the column to itself.
    let strata = document["strata"].as_array().unwrap();
    assert_eq!(app.figure_panels().len(), strata.len());
    let shown = draw(&mut app);
    assert!(
        shown.contains(&format!("1/{} · VPC · DV", strata.len())),
        "{shown}"
    );
    assert!(!shown.contains(" EVENTS "), "{shown}");
    app.run_command("panel", "next").unwrap();
    let name = strata[1]["name"].as_str().unwrap();
    assert!(draw(&mut app).to_lowercase().contains(&name.to_lowercase()));

    // The page: every stratum with the records its bins hold and how many are censored, as
    // the document counts them.
    assert_eq!(app.run_command("plot", "result").unwrap(), "plot: result");
    let page = draw(&mut app);
    assert!(page.contains("replicates             200"), "{page}");
    for stratum in strata {
        let bins = stratum["bins"].as_array().unwrap();
        let sum = |key: &str| bins.iter().map(|b| b[key].as_u64().unwrap()).sum::<u64>();
        let row = page
            .lines()
            .find(|l| l.contains(&format!("│{} ", stratum["name"].as_str().unwrap())))
            .unwrap_or_else(|| panic!("no row for {}:\n{page}", stratum["name"]));
        for count in [bins.len() as u64, sum("records"), sum("observed_censored")] {
            assert!(row.contains(&format!(" {count} ")), "{count} in {row}");
        }
    }
    assert!(
        page.contains("▸ percentiles: VPC · DV (2 panels)"),
        "{page}"
    );
    // The document's notes are its own.
    let note = document["notes"][0].as_str().unwrap();
    assert!(page.contains(&note[..40.min(note.len())]), "{page}");

    // This check censors nothing it can draw a fraction of, or it does: the figures listed
    // are the ones its builder gave, and a name that is not one is refused with them.
    let names: Vec<String> = app
        .selected_entry()
        .unwrap()
        .check()
        .unwrap()
        .figures
        .iter()
        .map(|(name, _)| name.clone())
        .collect();
    assert_eq!(names[0], "percentiles");
    let refusal = app.run_command("check", "nope").unwrap_err();
    assert!(
        refusal.contains("has no figure `nope`") && refusal.contains("percentiles"),
        "{refusal}"
    );
    assert!(app
        .run_command("check", "percentiles")
        .unwrap()
        .starts_with("check: percentiles (1 of "));
    assert_eq!(app.view, MainView::Document);
}

#[test]
fn an_nca_check_opens_on_its_commands_default_statistic_and_steps_through_the_rest() {
    let path = root().join("validation/nca_check/reports/summaries/each_dose_nominal.json");
    let mut app = App::open(vec![path], theme());
    let check = app.selected_entry().unwrap().check().unwrap();
    assert_eq!(check.kind, "NCA check summary");
    // `mantra plot nca-check` draws the median where the request has one.
    assert_eq!(check.figures[check.default].0, "p50");
    assert_eq!(app.shown_check(check), check.default);
    let names: Vec<String> = check.figures.iter().map(|(n, _)| n.clone()).collect();
    assert_eq!(names.last().map(String::as_str), Some("percentiles"));
    let shown = draw(&mut app);
    assert!(
        shown.contains("NCA CHECK · MEDIAN ACROSS PROFILES"),
        "{shown}"
    );
    assert!(shown.contains("figure          p50 (2 of 6;"), "{shown}");
    // A metric is a panel.
    assert_eq!(app.figure_panels().len(), 7);
    app.run_command("panel", "3").unwrap();
    assert_eq!(
        app.run_command("check", "percentiles").unwrap(),
        "check: percentiles (6 of 6)"
    );
    assert_eq!(app.panel, 0, "another figure starts at its first panel");
    assert_eq!(
        app.run_command("check", "next").unwrap(),
        "check: p5 (1 of 6)"
    );
    assert_eq!(
        app.run_command("check", "prev").unwrap(),
        "check: percentiles (6 of 6)"
    );
    // Another artifact is not a check.
    let mut other = App::open(
        vec![root().join("validation/run-bundle/golden_bundle")],
        theme(),
    );
    assert_eq!(
        other.run_command("check", "next").unwrap_err(),
        "check: the selected artifact is not a predictive check's summary"
    );
}

#[test]
fn a_figure_file_opens_as_its_figure_and_export_writes_what_the_cli_renders() {
    let dir = scratch("export");
    let mut app = App::open(
        vec![root().join("validation/observation_profiles/figures/occasion.figure.json")],
        theme(),
    );
    assert_eq!(app.selected_entry().unwrap().kind_word(), "figure");
    assert_eq!(app.view, MainView::Document);
    let shown = draw(&mut app);
    assert!(shown.contains("OBSERVATION–PREDICTION PROFILE"), "{shown}");
    assert!(
        shown.contains("── FIGURE") && shown.contains("layers"),
        "{shown}"
    );
    // The file is rendered from itself by `mantra plot render`.
    let svg = dir.join("profile.svg");
    let status = app
        .run_command("export", &svg.display().to_string())
        .unwrap();
    assert!(status.contains("`mantra plot render`"), "{status}");
    let written = std::fs::read_to_string(&svg).unwrap();
    assert!(
        written.starts_with("<svg") || written.contains("<svg"),
        "{}",
        &written[..80]
    );
    assert!(written.contains("Observation–prediction profile"));
    assert!(app
        .run_command("export", "figure.pdf")
        .unwrap_err()
        .contains(".svg, .png or .html"));

    // A run's own view is exported the same way: the builder's figure, the CLI's renderer,
    // and no temporary file left behind.
    let mut run = App::open(
        vec![root().join("validation/run-bundle/golden_bundle")],
        theme(),
    );
    run.run_command("plot", "qq").unwrap();
    let png = dir.join("qq.png");
    run.run_command("export", &png.display().to_string())
        .unwrap();
    assert_eq!(&std::fs::read(&png).unwrap()[..8], b"\x89PNG\r\n\x1a\n");
    let left: Vec<_> = std::fs::read_dir(std::env::temp_dir())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(&format!("mantra-ui-export-{}-", std::process::id()))
        })
        .collect();
    assert!(left.is_empty(), "{left:?}");
    // A page is no figure.
    run.run_command("model", "").unwrap();
    let refusal = run
        .run_command("export", &png.display().to_string())
        .unwrap_err();
    assert!(refusal.contains("shows no figure"), "{refusal}");

    // A geometry the terminal cannot draw keeps its refusal by name, and is still exported.
    let mut surface = App::open(
        vec![root().join("validation/surfaces/figures/levels.global.figure.json")],
        theme(),
    );
    let shown = draw(&mut surface);
    assert!(shown.contains("is a 3-D surface"), "{shown}");
    let html = dir.join("surface.html");
    surface
        .run_command("export", &html.display().to_string())
        .unwrap();
    assert!(std::fs::metadata(&html).unwrap().len() > 1000);

    // A document of a schema the workspace does not read is listed invalid, its id shown.
    let unknown = dir.join("unknown.json");
    std::fs::write(
        &unknown,
        r#"{"schema_version": "mantra.not-a-thing/v1alpha1"}"#,
    )
    .unwrap();
    let opened = App::open(vec![unknown], theme());
    match &opened.opened[0] {
        Opened::Invalid { reason, .. } => {
            assert!(reason.contains("mantra.not-a-thing/v1alpha1"), "{reason}")
        }
        other => panic!("{}", other.kind_word()),
    }
    let _ = std::fs::remove_dir_all(dir);
}
