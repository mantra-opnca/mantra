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
