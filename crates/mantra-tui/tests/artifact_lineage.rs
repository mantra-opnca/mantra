//! Artifact lineage at the TUI (issue #339): a bundle opened in `mantra ui` names the objective
//! its fit optimized, keeps its subjects' failures and holds a stage result apart from a fit.
//! The CLI half of the lineage is `crates/mantra-cli/tests/artifact_lineage_cli.rs`.
//!
//! The bundles are written by the `mantra` executable of this build (`target/debug/mantra`, which
//! `just check` builds with the workspace).

use mantra_tui::open::open_paths;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{App, Opened};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-tui-lineage-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn bundle(path: &Path) -> mantra_tui::open::BundleEntry {
    match open_paths(&[path.to_path_buf()])
        .into_iter()
        .next()
        .unwrap()
    {
        Opened::Bundle(entry) => *entry,
        other => panic!(
            "{} did not open as a bundle: {}",
            path.display(),
            other.name()
        ),
    }
}

#[test]
fn a_bundle_opened_in_the_tui_names_its_objective_failures_and_stage() {
    let dir = scratch("open");
    let events = dir.join("events.json");
    mantra(&[
        "bind-data",
        "crates/mantra-cli/tests/fixtures/lineage/oral.csv",
        "--binding",
        "crates/mantra-cli/tests/fixtures/lineage/oral.binding.json",
        "--output",
        &s(&events),
        "--report-output",
        &s(&dir.join("binding-report.json")),
    ]);
    let agq = dir.join("agq");
    mantra(&[
        "fit",
        "fixtures/one_compartment_oral.model.json",
        &s(&events),
        "--agq-nodes",
        "3",
        "--max-iterations",
        "2",
        "--bundle",
        &s(&agq),
    ]);
    let failing = dir.join("failing");
    mantra(&[
        "fit",
        "validation/error-handling/fixtures/oral_1eta_lognormal.model.json",
        "validation/error-handling/fixtures/mixed_population.events.json",
        "--max-iterations",
        "2",
        "--capture-failures",
        "--bundle",
        &s(&failing),
    ]);
    let saem = dir.join("saem");
    mantra(&[
        "fit",
        "validation/first_order_gaussian/fixtures/oral_combined.model.json",
        "validation/first_order_gaussian/fixtures/oral.events.json",
        "--optimizer",
        "saem",
        "--population-objective",
        "stochastic-approximation-em",
        "--saem-request",
        "crates/mantra-cli/tests/fixtures/saem_short.json",
        "--bundle",
        &s(&saem),
    ]);

    let opened = bundle(&agq);
    let fit = opened.fit.expect("the AGQ fit's estimates");
    // The declared name every surface states (#343), the comparison's and the CLI's included.
    assert_eq!(
        fit.objective_name(),
        "AdaptiveGaussHermiteContinuous (3 nodes per dimension)"
    );

    let opened = bundle(&failing);
    let fit = opened.fit.expect("the failing fit's estimates");
    assert_eq!(fit.objective_name(), "LaplaceContinuous");
    let evaluation = fit.population_evaluation.as_ref().unwrap();
    assert_eq!(evaluation.failed_subjects, 1);
    assert_eq!(evaluation.total_subjects, 3);
    assert_eq!(opened.manifest.failures_count, 1);

    // A stage result that is no marginal fit is read through the one fit-or-stage reader (#344):
    // a stage note under its own objective's name, never a fit with an objective it lacks.
    let opened = bundle(&saem);
    assert!(opened.fit.is_none());
    let stage = opened.stage.expect("the SAEM stage's note");
    assert_eq!(stage.objective_name, "StochasticApproximationEm");
    assert_eq!(stage.kind, mantra_api::fit::stage::StageKind::Saem);
    assert!(
        stage
            .reading
            .contains("is a StochasticApproximationEm stage result: a reference stage's point"),
        "{}",
        stage.reading
    );

    let _ = fs::remove_dir_all(&dir);
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).unwrap();
        }
    }
}

fn inspector_text(bundle: &Path) -> String {
    let app = App::open(
        vec![bundle.to_path_buf()],
        Theme {
            depth: ColorDepth::None,
            glyphs: false,
        },
    );
    mantra_tui::views::details::lines(&app)
        .iter()
        .map(|line| line.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn a_stage_bundle_shows_its_stage_a_marginal_stage_its_fit_and_a_pipeline_is_named_ambiguous() {
    let dir = scratch("stages");
    let model = "validation/first_order_gaussian/fixtures/oral_combined.model.json";
    let events = "validation/first_order_gaussian/fixtures/oral.events.json";
    let saem = dir.join("saem");
    mantra(&[
        "fit",
        model,
        events,
        "--optimizer",
        "saem",
        "--population-objective",
        "stochastic-approximation-em",
        "--saem-request",
        "crates/mantra-cli/tests/fixtures/saem_short.json",
        "--bundle",
        &s(&saem),
    ]);
    // The inspector states the stage under its own objective's name and why it is no fit.
    let text = inspector_text(&saem);
    for expected in [
        "StochasticApproximationEm",
        "saem",
        "is a StochasticApproximationEm stage result",
    ] {
        assert!(text.contains(expected), "missing `{expected}` in\n{text}");
    }
    assert!(!text.contains("LaplaceContinuous"), "{text}");

    // A stage result whose bytes are not a fit document is a problem the bundle names, never a fit.
    let broken = dir.join("broken");
    copy_dir(&saem, &broken);
    fs::write(broken.join("stage-result.json"), b"{\"not\": \"a stage\"}").unwrap();
    let opened = bundle(&broken);
    assert!(opened.fit.is_none() && opened.stage.is_none());
    assert!(
        opened
            .problems
            .iter()
            .any(|p| p.starts_with("stage-result.json: ")),
        "{:?}",
        opened.problems
    );

    // A pipeline's one marginal stage is a fit, read through the same reader.
    let one_stage = dir.join("one-stage.pipeline.json");
    fs::write(
        &one_stage,
        r#"{"schema_version": "mantra.fit-pipeline-request/v1alpha1",
 "stages": [{"id": "laplace", "optimizer": "rtr", "config": {"max_iterations": 3}}]}"#,
    )
    .unwrap();
    let marginal = dir.join("marginal");
    mantra(&[
        "fit-pipeline",
        model,
        events,
        &s(&one_stage),
        "--bundle",
        &s(&marginal),
    ]);
    let opened = bundle(&marginal);
    let fit = opened.fit.expect("the marginal stage's fit");
    assert_eq!(fit.objective_name(), "LaplaceContinuous");
    assert!(opened.stage.is_none());

    // Two stage results under a pipeline's result: the fit shown is the authoritative
    // stage's and no other's, and every stage stays on the pipeline's page.
    let pipeline = dir.join("pipeline");
    mantra(&[
        "fit-pipeline",
        model,
        events,
        "crates/mantra-cli/tests/fixtures/first_order_then_laplace.pipeline.json",
        "--bundle",
        &s(&pipeline),
    ]);
    let opened = bundle(&pipeline);
    let result = opened.pipeline.as_deref().expect("the pipeline's result");
    assert_eq!(result.authoritative_stage.as_deref(), Some("laplace"));
    assert_eq!(result.stages.len(), 2);
    assert_eq!(
        opened.fit.as_ref().map(|fit| fit.objective_name()),
        Some("LaplaceContinuous".to_string())
    );
    assert!(opened.stage.is_none());
    assert!(opened.problems.is_empty(), "{:?}", opened.problems);
    // Without the pipeline's result the two stages are no one fit: the bundle says so and
    // shows neither.
    let orphaned = dir.join("orphaned");
    copy_dir(&pipeline, &orphaned);
    fs::write(orphaned.join("pipeline-result.json"), b"{}").unwrap();
    let opened = bundle(&orphaned);
    assert!(opened.fit.is_none() && opened.stage.is_none());
    assert!(
        opened
            .problems
            .iter()
            .any(|p| p.starts_with("the bundle holds ")),
        "{:?}",
        opened.problems
    );
    let _ = fs::remove_dir_all(&dir);
}
