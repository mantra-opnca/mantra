//! Project figures in the workspace (issue #87, slice 4): a plotset drawn from the workspace,
//! its figures shown in turn with the cursor on their values, one opened by the short id its
//! footer prints, and its export written with the figure's id in it.

use mantra_api::bundle::BundleEnvironment;
use mantra_api::project::fixtures::GOLDEN_BUNDLE;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, MainView};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::json;
use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct Capture {
    stdout: RefCell<Vec<String>>,
}

impl mantra_cli::Frontend for Capture {
    fn stdout(&self, text: &str) {
        self.stdout.borrow_mut().push(text.to_string());
    }
    fn warning(&self, _: &str) {}
    fn environment(&self) -> BundleEnvironment {
        BundleEnvironment::capture(vec!["test".into()])
    }
}

fn cli(args: &[&str]) {
    let capture = Capture {
        stdout: RefCell::new(Vec::new()),
    };
    let mut argv = vec!["mantra"];
    argv.extend(args);
    mantra_cli::run_args(argv, &capture).unwrap_or_else(|e| panic!("{args:?}: {e:#}"));
}

#[test]
fn a_plotset_is_drawn_stepped_through_inspected_and_exported_from_the_workspace() {
    let dir = std::env::temp_dir().join(format!("mantra-tui-figures-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let project = dir.join("project");
    let p = project.display().to_string();
    cli(&["project", "init", &p, "--name", "figures"]);
    let golden = root().join(GOLDEN_BUNDLE).display().to_string();
    cli(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--bundle",
        &golden,
        "--name",
        "fit",
    ]);
    let plotset = dir.join("plotset.json");
    fs::write(
        &plotset,
        json!({
            "schema_version": "mantra.plotset/v1alpha1",
            "name": "review",
            "sources": {"fit": {"kind": "ref", "name": "fit"}},
            "formats": ["svg"],
            "plots": [
                {"name": "residuals", "builder": "residuals", "arguments": [{"source": "fit"}]},
                {"name": "trace", "builder": "trace", "arguments": [{"source": "fit"}]}
            ]
        })
        .to_string(),
    )
    .unwrap();
    cli(&[
        "project",
        "add-plotset",
        "--project",
        &p,
        &plotset.display().to_string(),
        "--name",
        "review",
    ]);

    let mut app = App::open(
        vec![],
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    );
    app.project = Some(project.clone());
    let mut terminal = Terminal::new(TestBackend::new(160, 50)).unwrap();

    // Before it is drawn, a plot has no figure and says so.
    let status = app.run_command("plotset", "review").unwrap();
    assert!(status.contains("has no figure yet"), "{status}");
    assert_ne!(app.view, MainView::Figure);

    let status = app.run_command("plotset", "review render").unwrap();
    assert!(
        status.contains("2 written, 0 unchanged, 0 failed"),
        "{status}"
    );
    assert!(status.contains("residuals (1/2)"), "{status}");
    assert_eq!(app.view, MainView::Figure);
    terminal.draw(|frame| app.render(frame)).unwrap();
    let shown = screen_lines(terminal.backend().buffer()).join("\n");
    assert!(shown.contains("CWRES"), "{shown}");
    // The cursor walks the figure's own records.
    let spec = app.plot_spec().unwrap();
    assert!(app.plot_cursor_for(&spec).is_some());

    let status = app.run_command("figure", "next").unwrap();
    assert!(
        status.contains("trace (2/2)") && status.contains("draft"),
        "{status}"
    );
    let (_, manifest) = app.figures.as_ref().unwrap().figure.clone().unwrap();
    // A second rendering changes nothing, and the short id the footer prints opens the figure.
    let again = app.run_command("plotset", "review render").unwrap();
    assert!(again.contains("0 written, 2 unchanged"), "{again}");
    let short = manifest.short_id();
    let status = app.run_command("figure", &short).unwrap();
    assert!(status.contains(&short), "{status}");

    let svg = dir.join("trace.svg");
    let status = app
        .run_command("export", &svg.display().to_string())
        .unwrap();
    assert!(status.contains("exported"), "{status}");
    let bytes = fs::read(&svg).unwrap();
    assert_eq!(
        mantra_api::plot_render::embedded_figure_id(&bytes).as_deref(),
        Some(manifest.figure_id.as_str())
    );
    let refused = app.run_command("export", "trace.pdf").unwrap_err();
    assert!(refused.contains(".svg, .png or .html"), "{refused}");
    let _ = fs::remove_dir_all(&dir);
}
