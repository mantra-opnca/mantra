//! Every result by its own law: a fit under a prior or a penalty by the name its record
//! gives it, a result that names no objective never given one, a pipeline's stages with the
//! authoritative one named, and a stage that is not a marginal fit never worded as one.
//!
//! The results are written by the `mantra` executable of this build (`target/debug/mantra`).

use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) {
    let exe = root().join(format!(
        "target/debug/mantra{}",
        std::env::consts::EXE_SUFFIX
    ));
    assert!(
        exe.is_file(),
        "{} is not built: `cargo build -p mantra-cli` (just check builds it with the workspace)",
        exe.display()
    );
    let output = Command::new(exe)
        .current_dir(root())
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A fit under a declared prior (`--output`) and a two-stage pipeline's bundle, written once.
fn results() -> &'static (PathBuf, PathBuf) {
    static RESULTS: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();
    RESULTS.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("mantra-tui-fit-kinds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let map = dir.join("map.json");
        mantra(&[
            "fit",
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            "--population-prior",
            "fixtures/population_prior/one_compartment_oral.prior.json",
            "--output",
            map.to_str().unwrap(),
        ]);
        let pipeline = dir.join("pipeline");
        mantra(&[
            "fit-pipeline",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "crates/mantra-cli/tests/fixtures/first_order_then_laplace.pipeline.json",
            "--bundle",
            pipeline.to_str().unwrap(),
        ]);
        (map, pipeline)
    })
}

fn plain() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

/// The whole screen on a terminal tall enough that no page is cut.
fn screen(app: &mut App) -> String {
    let mut terminal = Terminal::new(TestBackend::new(170, 220)).unwrap();
    app.handle(mantra_tui::action::Action::Resize(170, 220));
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

#[test]
fn a_fit_under_a_prior_is_named_by_its_record_and_reads_its_own_uncertainty() {
    let (map, _) = results();
    let mut app = App::open(vec![map.clone()], plain());
    let text = screen(&mut app);
    // The value shown is the penalized one, so the name is too; the likelihood's part is
    // said beside it and never alone as the objective.
    assert!(
        text.contains("objective      map(LaplaceContinuous)"),
        "{text}"
    );
    assert!(
        !text.contains("objective      LaplaceContinuous"),
        "the bare likelihood's name is not the objective's: {text}"
    );
    assert!(text.contains("its parts"), "{text}");
    assert!(text.contains("POPULATION PRIOR"), "{text}");
    assert!(text.contains("normal(CL, natural)"), "{text}");
    // The result's own uncertainty report: a relative standard error per parameter.
    let row = text
        .lines()
        .filter_map(|line| line.split('│').rev().nth(1))
        .find(|cell| cell.trim_start().starts_with("CL ") && cell.contains("L/h"))
        .unwrap_or_else(|| panic!("no CL row: {text}"));
    let rse = row.split_whitespace().nth(2).unwrap();
    assert!(rse.parse::<f64>().is_ok(), "an RSE, not a dash: {row}");
    // The agent's record carries the same name.
    let reported = mantra_tui::diagnostic::reported(&app);
    assert_eq!(
        reported[0].fit.as_ref().unwrap().objective,
        "map(LaplaceContinuous)"
    );
}

#[test]
fn a_result_that_names_no_objective_is_never_given_one() {
    let (map, _) = results();
    let mut value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(map).unwrap()).unwrap();
    let object = value.as_object_mut().unwrap();
    // A result stripped of every record that names what was minimized.
    for key in [
        "population_evaluation",
        "population_prior",
        "marginal_approximation",
        "objective_decomposition",
    ] {
        object.remove(key);
    }
    let path = map.with_file_name("nameless.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let mut app = App::open(vec![path], plain());
    let text = screen(&mut app);
    assert!(
        text.contains("objective      objective not named by this"),
        "{text}"
    );
    assert!(
        text.contains("OBJECTIVE NOT NAMED BY THIS RESULT"),
        "the title of the trace as well: {text}"
    );
    assert!(
        !text.contains("LaplaceContinuous"),
        "no objective is assumed: {text}"
    );
}

#[test]
fn a_pipeline_lists_every_stage_and_names_the_authoritative_one() {
    let (_, pipeline) = results();
    let mut app = App::open(vec![pipeline.clone()], plain());
    assert_eq!(app.view, MainView::Result);
    let text = screen(&mut app);
    assert!(
        text.contains("2 planned: 2 ran, 0 failed, 0 not run"),
        "{text}"
    );
    assert!(
        text.contains("1 fo FirstOrderGaussianContinuous: converged"),
        "{text}"
    );
    assert!(
        text.contains(">2 laplace LaplaceContinuous: converged"),
        "{text}"
    );
    assert!(text.contains("from fo"), "the hand-over is shown: {text}");
    // The fit views read the authoritative stage and say so.
    assert!(app.view_available(MainView::FitTrace).is_ok());
    assert!(
        text.contains("the fit above is the pipeline's authoritative"),
        "{text}"
    );
    // Another stage's page is its own law's, in its own words.
    assert!(app.dispatch("stage", "fo", "palette"), "{}", app.status);
    let text = screen(&mut app);
    assert!(
        text.contains(">1 fo FirstOrderGaussianContinuous"),
        "{text}"
    );
    assert!(text.contains("never of a marginal objective"), "{text}");
    assert!(app.dispatch("stage", "next", "palette"));
    assert!(app.status.contains("stage laplace"), "{}", app.status);
    // A stage the pipeline does not have is refused with the ones it has.
    assert!(!app.dispatch("stage", "saem", "palette"));
    assert!(app.status.contains("fo, laplace"), "{}", app.status);
    // An artifact that is not a pipeline refuses the command by what it is.
    let mut other = App::open(vec![results().0.clone()], plain());
    assert!(!other.dispatch("stage", "fo", "palette"));
    assert!(other.status.contains("not a pipeline"), "{}", other.status);
}

#[test]
fn a_posterior_sample_is_qualified_or_not_and_never_converged() {
    let sample = root().join("fixtures/postre/export_sample/stage-result.json");
    let mut app = App::open(vec![sample], plain());
    assert_eq!(app.view, MainView::Result);
    let text = screen(&mut app);
    assert!(text.contains("BayesianJointContinuous"), "{text}");
    assert!(text.contains("posterior sample"), "{text}");
    assert!(text.contains("sample not qualified"), "{text}");
    assert!(text.contains("R-hat"), "{text}");
    assert!(text.contains("a sample, never an estimate"), "{text}");
    assert!(
        !text.to_lowercase().contains("converged"),
        "a sample has no convergence to report: {text}"
    );
    // No fit view reads it: the refusal names what the artifact lacks.
    assert!(app.view_available(MainView::FitTrace).is_err());
    assert!(app.selected_entry().unwrap().fit().is_none());
}
