//! Display labels in the workspace (issue #87): `labels` writes ids as their symbols on the
//! inspector's parameter and shrinkage tables, ASCII where the terminal has no glyphs, and turns
//! them off again.

use mantra_api::project::fixtures::GOLDEN_BUNDLE;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use std::path::Path;

fn shown(glyphs: bool) -> (String, String) {
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(GOLDEN_BUNDLE);
    let mut app = App::open(
        vec![bundle],
        Theme {
            depth: ColorDepth::None,
            glyphs,
        },
    );
    let mut terminal = Terminal::new(TestBackend::new(200, 150)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let before = screen_lines(terminal.backend().buffer()).join("\n");
    let status = app.run_command("labels", "").unwrap();
    assert!(status.contains("on"), "{status}");
    terminal.draw(|frame| app.render(frame)).unwrap();
    let after = screen_lines(terminal.backend().buffer()).join("\n");
    let status = app.run_command("labels", "").unwrap();
    assert!(status.contains("off"), "{status}");
    assert_eq!(
        app.shown("omega_variance[ETA_CL]"),
        "omega_variance[ETA_CL]"
    );
    (before, after)
}

#[test]
fn labels_write_the_parameter_ids_as_their_symbols_and_spell_them_without_glyphs() {
    let (before, after) = shown(true);
    assert!(
        before.contains("SIGMA_ADD") && before.contains("ETA_CL "),
        "{before}"
    );
    assert!(
        after.contains("σ_add") && after.contains("η_CL "),
        "{after}"
    );
    assert!(
        !after.contains("SIGMA_ADD") && !after.contains("ETA_CL "),
        "{after}"
    );
    let (_, ascii) = shown(false);
    assert!(
        ascii.contains("sigma_add") && ascii.contains("eta_CL "),
        "{ascii}"
    );
}

#[test]
fn a_cursor_reads_its_record_from_the_figure_never_from_its_labels_words() {
    use mantra_api::engine::SimulationReport;
    use mantra_api::plot;
    let bytes = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../validation/simulation/reports/oral_simulation_replicates.json"),
    )
    .unwrap();
    let report: SimulationReport = serde_json::from_slice(&bytes).unwrap();
    let figure = plot::simulation::simulated_observations(
        &report,
        None,
        Some(1),
        plot::simulation::SampledValue::Observations,
        plot::GroupLayout::Panels,
    )
    .unwrap();
    let spec = plot::flat(&figure);
    let point = mantra_tui::views::plot::cursor_point(&spec, None, 0).unwrap();
    // The label is `<subject> replicate 1 row N`; the subject is the record's own.
    assert!(point.label.as_deref().unwrap().contains("replicate 1"));
    let first = report
        .records
        .iter()
        .find(|r| r.replicate == 1 && Some(r.source_row as u64) == point.source_row)
        .unwrap();
    assert_eq!(point.subject.as_deref(), Some(first.subject.0.as_str()));
}
