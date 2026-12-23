//! The views' less-travelled branches (issue #189), each held by what the screen says: a
//! comparison whose runs were held, audited for saddles, stopped at the noise floor or compared
//! by group; the strip's spectra at the null cutoff and its empty states; the selected estimate
//! in six significant figures; the inspector over a bundle with notices, failures and a git
//! commit, a model alone, a simulation that failed, a binding under unit definitions; the
//! diagnostic record's identities; an ended job's fit and its site; the plot's windows and
//! heights; and the palette's editing edges.

use mantra_api::project::comparison::Comparison;
use mantra_api::project::fixtures::STORE_FIXTURE;
use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::{screen_lines, App, CompareView, Focus, MainView};
use ratatui::backend::TestBackend;
use ratatui::layout::Rect;
use ratatui::Terminal;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The golden bundle's own id, read from its manifest: `just validation` rewrites the bundle, and its
/// id with it, whenever its study moves.
fn golden_bundle_id() -> String {
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/run-bundle/golden_bundle/manifest.json")).unwrap(),
    )
    .unwrap();
    manifest["bundle_id"].as_str().unwrap().to_string()
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-tui-coverage-views-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn ascii() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn draw(app: &mut App, width: u16, height: u16) -> String {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

/// One view drawn alone into an area of `width` x `height`.
fn draw_area(width: u16, height: u16, paint: impl FnOnce(&mut ratatui::Frame, Rect)) -> String {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal
        .draw(|frame| paint(frame, Rect::new(0, 0, width, height)))
        .unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

fn inspector_text(app: &App) -> String {
    mantra_tui::views::details::lines(app)
        .iter()
        .map(|line| line.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn run(app: &mut App, command: &str, argument: &str) -> String {
    app.run_command(command, argument)
        .unwrap_or_else(|e| panic!("{command} {argument}: {e}"))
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

/// Selects the opened artifact named `name` from the run list.
fn select(app: &mut App, name: &str) {
    let index = app
        .opened
        .iter()
        .position(|e| e.name() == name)
        .unwrap_or_else(|| panic!("{name} is not opened"));
    app.focus = Focus::Runs;
    app.handle(Action::Home);
    for _ in 0..index {
        app.handle(Action::Down);
    }
    assert_eq!(app.selected, index);
}

/// The committed project copied to scratch, its first two fits compared (A and B) with the
/// fourth as a further candidate, and any other paths opened beside it.
fn compared(dir: &Path, also: Vec<PathBuf>) -> App {
    let project = dir.join("project");
    copy_dir(&root().join(STORE_FIXTURE), &project);
    let mut paths = vec![project];
    paths.extend(also);
    let mut app = App::open(paths, ascii());
    for attempt in [
        "import-20261017-120000-0001",
        "import-20261017-120000-0002",
        "import-20261017-120000-0004",
    ] {
        select(&mut app, attempt);
        run(&mut app, "mark", "");
    }
    run(&mut app, "compare", "");
    assert!(app.comparison.is_some());
    app
}

/// Rewrites the shown comparison through its JSON, as a record with those fields would read.
fn edit_comparison(app: &mut App, edit: impl FnOnce(&mut Value)) {
    let state = app.comparison.as_mut().unwrap();
    let mut value = serde_json::to_value(&state.comparison).unwrap();
    edit(&mut value);
    state.comparison = serde_json::from_value::<Comparison>(value).unwrap();
}

#[test]
fn a_comparison_names_held_parameters_a_saddle_audit_a_noise_floor_and_group_differences() {
    let dir = scratch("assumptions");
    let mut app = compared(&dir, Vec::new());
    edit_comparison(&mut app, |c| {
        let a = &mut c["results"][0];
        a["stopped_at_noise_floor"] = json!(true);
        a["settings"]["held"] = json!(true);
        a["settings"]["saddle_audit"] =
            json!({"policy": "escape", "metric": {"kind": "information"}});
        let b = &mut c["results"][1];
        b["settings"]["saddle_audit"] = json!({"policy": "audit"});
        // A group-level objective: differences by group, none by subject.
        c["subject_differences"] = Value::Null;
        c["group_differences"] = json!({
            "objective_name": "LaplaceContinuous",
            "partition": "groups by SITE",
            "rows": [],
            "totals": {"units": 3, "compared": 2, "failed_in_any": 1, "without_observations": 0}
        });
    });
    let text = inspector_text(&app);
    for expected in [
        "convergence    + converged at the noise floor",
        "A numerics     strict mode; latent centered; metric auto; held parameters",
        "B numerics     strict mode; latent centered; metric auto\n",
        "A saddle audit escape (information metric)",
        "B saddle audit audit\n",
        "GROUPS",
        "units          groups by SITE",
        "compared       2",
        "failed         1 retained of 3",
        "term           LaplaceContinuous group term, B − A",
        "A subjects     8, 0 failed",
        "a group-level objective, so differences by group above",
    ] {
        assert!(text.contains(expected), "missing `{expected}` in\n{text}");
    }
    // The group units come before the subjects, and no subject total is claimed.
    assert!(text.find("GROUPS").unwrap() < text.find("SUBJECTS").unwrap());
    assert!(!text.contains("total          8 subjects"), "{text}");
    assert!(!text.contains("no common ranking"), "{text}");

    // With no failed unit the count is not a failure, and the subjects' rows return.
    edit_comparison(&mut app, |c| {
        c["group_differences"]["totals"]["failed_in_any"] = json!(0);
    });
    let text = inspector_text(&app);
    assert!(text.contains("failed         0 retained of 3"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_selected_estimate_is_printed_to_six_significant_figures_with_its_kind_in_a_word() {
    let dir = scratch("estimate");
    let mut app = compared(&dir, Vec::new());
    edit_comparison(&mut app, |c| {
        let a = &mut c["results"][0]["parameters"];
        a[0]["estimate"] = json!(0.0);
        a[2]["estimate"] = json!(2.5e7);
        a[2]["kind"] = json!("covariate_coefficient");
        a[2]["standard_deviation"] = Value::Null;
        a[2]["rse_percent"] = Value::Null;
    });
    assert_eq!(app.view, MainView::Compare(CompareView::Estimates));
    let detail = |app: &mut App, row: usize| {
        app.events_cursor = row;
        mantra_tui::views::compare::estimate_detail(app).unwrap()
    };
    // Zero is printed as zero, never in an exponent; the difference in A's sds still reads.
    let cl = detail(&mut app, 0);
    assert!(
        cl.starts_with("CL (fixed): A 0 sd 0.1679 (4.1695%) - B 4.02650 sd 0.1674"),
        "{cl}"
    );
    assert!(cl.ends_with(", +23.98 A sd"), "{cl}");
    // Above ten, one decimal fewer per power of ten: six significant figures.
    let v = detail(&mut app, 1);
    assert!(v.starts_with("V (fixed): A 17.9310 sd 0.9795"), "{v}");
    // Out of range in an exponent; a kind the table has no word for is cut to eight letters;
    // a reference without a standard deviation gives no difference in its units.
    let ka = detail(&mut app, 2);
    assert!(
        ka.starts_with("Ka (covariat): A 2.50000e7 - B 1.05"),
        "{ka}"
    );
    assert!(!ka.contains("A sd"), "{ka}");
    // Off the estimates there is no selected estimate.
    run(&mut app, "compare", "spectrum");
    assert!(mantra_tui::views::compare::estimate_detail(&app).is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_strip_marks_eigenvalues_at_the_null_cutoff_and_says_why_it_has_no_rows() {
    let dir = scratch("strip");
    let mut app = compared(&dir, Vec::new());
    let strip = |app: &App, height: u16| {
        draw_area(120, height, |frame, area| {
            mantra_tui::views::compare::render(frame, area, app)
        })
    };
    // A's smallest eigenvalue at its null cutoff; B with one eigenvalue fewer than A.
    edit_comparison(&mut app, |c| {
        let tolerance = c["results"][0]["spectrum"]["rank_tolerance"]
            .as_f64()
            .unwrap();
        c["results"][0]["spectrum"]["eigenvalues"][0] = json!(tolerance / 2.0);
        let b = c["results"][1]["spectrum"]["eigenvalues"]
            .as_array_mut()
            .unwrap();
        b.pop();
    });
    run(&mut app, "compare", "spectrum");
    app.events_cursor = 10;
    let shown = strip(&app, 30);
    let last = shown
        .lines()
        .find(|l| l.trim_start_matches(['│', '>', ' ']).starts_with("10 "))
        .unwrap_or_else(|| panic!("{shown}"));
    assert!(last.contains("at or below"), "{shown}");
    assert!(last.contains('—'), "B has no eleventh eigenvalue: {last}");
    assert_eq!(
        shown.matches("at or below").count(),
        1,
        "only A's smallest:\n{shown}"
    );

    // A subject B has no observations for is a warning, not a failure and not compared.
    edit_comparison(&mut app, |c| {
        c["subject_differences"]["rows"][0]["candidates"]["import-20261017-120000-0002"]
            ["status"] = json!({"kind": "no_observations"});
    });
    run(&mut app, "compare", "subjects");
    app.events_cursor = 0;
    let shown = strip(&app, 20);
    assert!(shown.contains("B no observations"), "{shown}");
    assert_eq!(shown.matches("compared").count(), 7, "{shown}");

    // Focused, the selected row is drawn reversed; not focused, it is not.
    for (focus, reversed) in [(Focus::Events, true), (Focus::Plot, false)] {
        app.focus = focus;
        let mut terminal = Terminal::new(TestBackend::new(120, 20)).unwrap();
        terminal
            .draw(|frame| mantra_tui::views::compare::render(frame, Rect::new(0, 0, 120, 20), &app))
            .unwrap();
        let buffer = terminal.backend().buffer();
        let lines = screen_lines(buffer);
        let y = lines
            .iter()
            .position(|l| l.starts_with("│> "))
            .unwrap_or_else(|| panic!("{lines:?}")) as u16;
        let cell = &buffer[(5, y)];
        assert_eq!(
            cell.modifier.contains(ratatui::style::Modifier::REVERSED),
            reversed,
            "{focus:?}"
        );
    }

    // A strip too short for a row still draws its header, the selected row's place kept.
    run(&mut app, "compare", "estimates");
    let shown = strip(&app, 3);
    assert!(shown.contains("ESTIMATES SIDE BY SIDE"), "{shown}");
    assert!(shown.contains("parameter"), "{shown}");

    // No spectrum in either run: no rows, and it says so.
    edit_comparison(&mut app, |c| {
        for result in c["results"].as_array_mut().unwrap() {
            result["spectrum"] = Value::Null;
        }
    });
    run(&mut app, "compare", "spectrum");
    let shown = strip(&app, 10);
    assert!(shown.contains("no rows"), "{shown}");

    // Incompatible runs have no per-subject differences, said in those words.
    edit_comparison(&mut app, |c| {
        c["ranking"] = json!({"verdict": "incompatible", "reasons": ["data cut differs"]});
        c["subject_differences"] = Value::Null;
    });
    run(&mut app, "compare", "subjects");
    let shown = strip(&app, 10);
    assert!(
        shown.contains("no per-subject differences: the runs are incompatible"),
        "{shown}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_qualification_says_why_a_converged_fit_with_a_full_rank_metric_is_not_qualified() {
    let dir = scratch("qualification");
    let golden = root().join("validation/run-bundle/golden_bundle");
    let mut app = compared(&dir, vec![golden]);
    edit_comparison(&mut app, |c| {
        c["results"][1]["converged"] = json!(true);
    });
    let text = inspector_text(&app);
    assert!(
        text.contains("B report       ! not qualified (metric positive definite; the run's uncertainty report names why)"),
        "{text}"
    );
    // A metric that is not full rank is named as the reason.
    edit_comparison(&mut app, |c| {
        c["results"][1]["spectrum"]["outcome"] = json!("rank_deficient");
    });
    let text = inspector_text(&app);
    assert!(
        text.contains("B report       ! not qualified: metric rank deficient"),
        "{text}"
    );
    // A run that is not a project run is said to be one, beside the pair it does not change.
    let golden_id = golden_bundle_id();
    select(&mut app, &golden_id);
    let text = inspector_text(&app);
    assert!(
        text.contains(&format!("selected run   {golden_id}: not a project run")),
        "{text}"
    );
    assert!(
        text.contains("reference A    import-20261017-120000-0001"),
        "{text}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// The golden bundle copied with a git commit, a compilation notice, one warning and two
/// failures in its manifest, and an uncertainty report that states no qualification.
fn unusual_bundle(dir: &Path) -> PathBuf {
    use mantra_api::project::fixtures::{rewrite_bundle, BundleEdit};
    let bundle = dir.join("bundle");
    let unqualified = |report: &mut Value| {
        report["qualification"]
            .as_object_mut()
            .unwrap()
            .remove("qualified");
    };
    let edits: [BundleEdit<'_>; 1] = [("parameter-uncertainty.json", &unqualified)];
    rewrite_bundle(
        &root().join("validation/run-bundle/golden_bundle"),
        &bundle,
        "run-unusual",
        &edits,
    )
    .unwrap();
    let package = mantra_api::model::load_model_package(
        &fs::read(root().join("fixtures/mammillary_five_compartment.model.json")).unwrap(),
    )
    .unwrap()
    .package;
    let notices = serde_json::to_value(package.compile().unwrap().compilation_notices()).unwrap();
    let manifest_path = bundle.join("manifest.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    manifest["environment"]["git_commit"] = json!("0123456789abcdef0123456789abcdef01234567");
    manifest["model"]["compilation_notices"] = notices;
    manifest["warnings_count"] = json!(1);
    manifest["failures_count"] = json!(2);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    bundle
}

#[test]
fn a_bundle_shows_its_commit_notices_failures_and_an_uncertainty_report_without_a_verdict() {
    let dir = scratch("bundle");
    let bundle = unusual_bundle(&dir);
    let mut app = App::open(vec![bundle], ascii());
    assert_eq!(app.opened[0].name(), "run-unusual");
    let text = inspector_text(&app);
    for expected in [
        "git            0123456789ab",
        "  notice: 4 reversible peripheral compartments exceed the analytical kernel's limit of 3",
        "warnings       1",
        "failures       2",
        // A report that states no qualification is neither qualified nor not.
        "report         - n/a",
        // Notices the bundled model does not compile to are named by the verifier.
        "model compilation notices mismatch",
    ] {
        assert!(text.contains(expected), "missing `{expected}` in\n{text}");
    }
    assert!(!text.contains("report         + qualified"), "{text}");
    // The run list carries both counts on the run's line.
    let shown = draw(&mut app, 240, 45);
    assert!(shown.contains("1 warn 2 failed"), "{shown}");

    // A subject the fit and its diagnostics hold has its mode search and diagnostics; one they
    // do not hold is named as selected with neither.
    app.subject = Some("simple-01".into());
    let text = inspector_text(&app);
    assert!(text.contains("mode search    + converged"), "{text}");
    assert!(text.contains("SUBJECT DIAGNOSTICS"), "{text}");
    app.subject = Some("nobody".into());
    let text = inspector_text(&app);
    assert!(text.contains("selected       nobody"), "{text}");
    assert!(!text.contains("mode search"), "{text}");
    assert!(!text.contains("SUBJECT DIAGNOSTICS"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_model_alone_lists_its_compilation_notices() {
    let mut app = App::open(
        vec![root().join("fixtures/mammillary_five_compartment.model.json")],
        ascii(),
    );
    assert_eq!(app.opened[0].kind_word(), "model");
    let text = inspector_text(&app);
    assert!(text.contains("compiles       yes"), "{text}");
    assert!(
        text.contains("  notice: 4 reversible peripheral compartments exceed"),
        "{text}"
    );
    assert!(draw(&mut app, 160, 45).contains("mammillary_five_compartment"));
}

#[test]
fn a_simulation_without_variability_that_failed_says_so() {
    let dir = scratch("simulation");
    let path = dir.join("failed_simulation.json");
    let mut report: Value = serde_json::from_slice(
        &fs::read(root().join("validation/simulation/reports/oral_simulation_replicates.json"))
            .unwrap(),
    )
    .unwrap();
    report["provenance"]["with_random_effects"] = json!(false);
    report["provenance"]["with_residual_noise"] = json!(false);
    report["simulation_failure"] = json!("the solver stopped at t = 3");
    fs::write(&path, serde_json::to_vec(&report).unwrap()).unwrap();
    let mut app = App::open(vec![path], ascii());
    assert_eq!(app.opened[0].kind_word(), "simulation report");
    let text = inspector_text(&app);
    for expected in [
        "random effects held at zero",
        "residual noise none",
        "✕ simulation failed: the solver stopped at t = 3",
    ] {
        assert!(text.contains(expected), "missing `{expected}` in\n{text}");
    }
    // The failure is counted on the run's line.
    let shown = draw(&mut app, 240, 45);
    assert!(shown.contains("x failed  1 failed"), "{shown}");
    let _ = fs::remove_dir_all(&dir);
}

fn units_fixture(name: &str) -> PathBuf {
    root()
        .join("validation/units/fixtures/definitions")
        .join(name)
}

#[test]
fn a_binding_under_unit_definitions_names_them_and_its_declared_conversions() {
    let dir = scratch("binding");
    // The definitions the molar profile names, as the bound events embed them.
    let events: Value =
        serde_json::from_slice(&fs::read(units_fixture("mass_molar/molar.events.json")).unwrap())
            .unwrap();
    let definitions = dir.join("molar.unit-definitions.json");
    fs::write(
        &definitions,
        serde_json::to_vec_pretty(&events["unit_definitions"]).unwrap(),
    )
    .unwrap();
    let app = App::open(
        vec![
            units_fixture("mass_molar/population.csv"),
            units_fixture("mass_molar/molar.binding.json"),
            definitions.clone(),
        ],
        ascii(),
    );
    assert_eq!(app.opened.len(), 1);
    assert_eq!(app.opened[0].status_word(), "bound");
    let text = inspector_text(&app);
    for expected in [
        format!("unit defs      {}", definitions.display()),
        "time_and_duration h (as written), 72 values".to_string(),
        "amount         mg{morphine} -> nmol{morphine} x3504.6 (declared), 8 values".to_string(),
    ] {
        assert!(text.contains(&expected), "missing `{expected}` in\n{text}");
    }
    // Nothing but the rows' records: no covariate or series section.
    assert!(!text.contains("DECLARED COVARIATES AND SERIES"), "{text}");

    // A conversion the unit codes alone imply is not called declared.
    let mut profile: Value =
        serde_json::from_slice(&fs::read(units_fixture("mass_molar/molar.binding.json")).unwrap())
            .unwrap();
    profile.as_object_mut().unwrap().remove("unit_definitions");
    for (quantity, source, canonical) in [
        ("amount", "mg", "ug"),
        ("concentration", "mg/L", "ug/L"),
        ("rate", "mg/h", "ug/h"),
    ] {
        profile["units"][quantity] =
            json!({"source_unit": source, "canonical_unit": canonical, "factor": 1000.0});
    }
    let plain = dir.join("plain.binding.json");
    fs::write(&plain, serde_json::to_vec_pretty(&profile).unwrap()).unwrap();
    let app = App::open(
        vec![units_fixture("mass_molar/population.csv"), plain],
        ascii(),
    );
    assert_eq!(app.opened[0].status_word(), "bound");
    let text = inspector_text(&app);
    assert!(
        text.contains("amount         mg -> ug x1000.0, 8 values"),
        "{text}"
    );
    assert!(!text.contains("(declared)"), "{text}");
    assert!(!text.contains("unit defs"), "{text}");

    // Definitions other than the ones the profile names refuse the binding: no record is
    // selected in a preview that bound nothing.
    let app = App::open(
        vec![
            units_fixture("mass_molar/population.csv"),
            units_fixture("mass_molar/molar.binding.json"),
            units_fixture("parent_metabolite/morphine_m6g.unit-definitions.json"),
        ],
        ascii(),
    );
    assert_eq!(app.opened[0].status_word(), "failed");
    let text = inspector_text(&app);
    assert!(
        text.contains("events         x none: the binding failed"),
        "{text}"
    );
    assert!(
        text.contains("the profile names unit definitions"),
        "{text}"
    );
    assert!(!text.contains("SELECTED RECORD"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_diagnostic_record_identifies_each_kind_of_artifact_and_withholds_a_typed_subject() {
    let dir = scratch("diagnostic");
    let simulation = dir.join("simulation.json");
    fs::copy(
        root().join("validation/simulation/reports/oral_simulation_replicates.json"),
        &simulation,
    )
    .unwrap();
    let mut app = App::open(
        vec![
            units_fixture("mass_molar/population.csv"),
            units_fixture("mass_molar/molar.binding.json"),
            root().join("fixtures/mammillary_five_compartment.model.json"),
            dir.join("alone.csv"),
            simulation,
        ],
        ascii(),
    );
    select(&mut app, "simulation.json");
    assert!(app.dispatch("subject", "subject-1", "palette"));
    assert!(app.dispatch("subject", "next", "palette"));
    let record = mantra_tui::diagnostic::record(&app, false);
    let artifacts = record["artifacts"].as_array().unwrap();
    // A binding by its source and profile digests, refused or not.
    assert_eq!(artifacts[0]["kind"], "data binding");
    assert_eq!(artifacts[0]["status"], "failed");
    assert_eq!(
        artifacts[0]["identity"]["source_hash"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    assert!(artifacts[0]["identity"]["profile_hash"].is_string());
    assert!(artifacts[0]["identity"]
        .as_object()
        .unwrap()
        .contains_key("semantic_event_fingerprint"));
    // A model alone by its semantic hash and whether it compiles.
    assert_eq!(artifacts[1]["kind"], "model");
    assert_eq!(artifacts[1]["identity"]["compiles"], true);
    assert_eq!(
        artifacts[1]["identity"]["model_semantic_hash"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    // An invalid entry by its reason; a simulation report has no identity of its own here.
    assert_eq!(artifacts[2]["kind"], "invalid");
    assert!(artifacts[2]["identity"]["reason"]
        .as_str()
        .unwrap()
        .starts_with("a CSV is not canonical events"));
    assert_eq!(artifacts[3]["kind"], "simulation report");
    assert!(artifacts[3].get("identity").is_none(), "{}", artifacts[3]);
    assert!(artifacts.iter().all(|a| a.get("path").is_none()));
    // A typed subject id is withheld, a word that moves the selection is kept, and the
    // simulation's subject ids are withheld from the messages too.
    let commands = record["commands"].as_array().unwrap();
    assert_eq!(commands[0]["argument"], "<subject>");
    assert_eq!(commands[1]["argument"], "next");
    assert!(commands
        .iter()
        .all(|c| !c["message"].as_str().unwrap().contains("subject-")));
    assert_eq!(record["selection"]["subject"], "<subject>");
    // The full record carries what the default withholds.
    let full = mantra_tui::diagnostic::record(&app, true);
    assert_eq!(full["commands"][0]["argument"], "subject-1");
    assert_eq!(full["selection"]["subject"], "subject-2");
    assert!(full["artifacts"][3]["path"]
        .as_str()
        .unwrap()
        .ends_with("simulation.json"));
    let _ = fs::remove_dir_all(&dir);
}

/// A job directory that ended with a zero exit and a completed feed, its result `result`, and
/// optionally a record of its submission to another site.
fn ended_job(jobs: &Path, id: &str, result: Value, remote: Option<Value>) -> PathBuf {
    let job = jobs.join(id);
    fs::create_dir_all(&job).unwrap();
    let write = |name: &str, value: Value| {
        fs::write(job.join(name), serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    };
    write(
        "request.json",
        json!({
            "schema_version": "mantra.job-request/v1alpha1",
            "job_id": id,
            "created_at": "2026-11-16T12:00:00Z",
            "argv": ["mantra", "fit", "m.json", "e.json"],
            "cwd": "/",
            "result": result,
            "submitted_by": {"frontend": "test", "pid": 1, "hostname": "elsewhere"}
        }),
    );
    write(
        "supervisor.json",
        json!({
            "schema_version": "mantra.job-supervisor/v1alpha1",
            "supervisor_pid": 1,
            "child_pid": 2,
            "started_at": "2026-11-16T12:00:01Z",
            "hostname": "elsewhere",
            "mantra_version": "0.1.0"
        }),
    );
    write(
        "exit.json",
        json!({
            "schema_version": "mantra.job-exit/v1alpha1",
            "ended_at": "2026-11-16T12:01:00Z",
            "outcome": {"kind": "exited", "code": 0},
            "cancelled": false,
            "result_present": true,
            "last_progress": {"status": "completed", "sequence": 1, "event": "run_completed"}
        }),
    );
    fs::write(job.join("progress.jsonl"), "").unwrap();
    if let Some(remote) = remote {
        write("remote.json", remote);
    }
    job
}

fn remote_record(submission: &str, detail: Option<&str>, reconciled: Option<&str>) -> Value {
    let mut record = json!({
        "schema_version": "mantra.job-remote/v1alpha1",
        "profile": "cluster",
        "profile_path": "/profiles/cluster.json",
        "profile_sha256": "0".repeat(64),
        "adapter": "mantra-sites/0.1.0",
        "site": "ssh login.example",
        "remote_dir": "/scratch/job",
        "manager": "slurm",
        "submission": submission,
        "submitted_at": "2026-11-16T12:00:00Z"
    });
    if let Some(detail) = detail {
        record["detail"] = json!(detail);
    }
    if let Some(reconciled) = reconciled {
        record["reconciled"] = json!(reconciled);
    }
    record
}

fn monitor_inspector(app: &App) -> String {
    mantra_tui::views::monitor::inspector_lines(app)
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn an_ended_fit_reads_its_result_and_a_job_at_another_site_says_what_is_known_of_it() {
    let dir = scratch("monitor");
    let jobs = dir.join("jobs");
    let write_bundle = |name: &str, iterations: Value| {
        let bundle = dir.join(name);
        fs::create_dir_all(&bundle).unwrap();
        fs::write(
            bundle.join("estimates.json"),
            serde_json::to_vec(&json!({
                "converged": true, "objective": -32.9843, "iterations": iterations
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            bundle.join("configuration.json"),
            serde_json::to_vec(&json!({"max_iterations": 30})).unwrap(),
        )
        .unwrap();
        bundle.display().to_string()
    };
    let traced = write_bundle(
        "traced",
        json!([
            {"iteration": 0, "objective": -20.0, "gradient_norm": 3.0},
            {"iteration": 1, "objective": -31.0, "gradient_norm": 0.5},
            {"iteration": 2, "objective": -32.9843, "gradient_norm": 1e-7}
        ]),
    );
    let untraced = write_bundle("untraced", json!([]));
    ended_job(
        &jobs,
        "fit-20261116-120000-0001",
        json!({"kind": "bundle", "path": traced}),
        Some(remote_record(
            "uncertain",
            Some("the connection dropped after sbatch"),
            None,
        )),
    );
    ended_job(
        &jobs,
        "fit-20261116-120000-0002",
        json!({"kind": "bundle", "path": untraced}),
        Some(remote_record(
            "not_accepted",
            None,
            Some("not found: submitted none"),
        )),
    );
    ended_job(
        &jobs,
        "simulate-20261116-120000-0003",
        json!({"kind": "output", "path": dir.join("o.json").display().to_string()}),
        None,
    );
    let mut app = App::open(vec![jobs], ascii());
    let names: Vec<String> = app.opened.iter().map(|e| e.name()).collect();
    assert_eq!(names.len(), 3, "{names:?}");

    // A converged fit says so with its iterations of its budget, and the trace is the
    // result's, the feed having sampled none.
    select(&mut app, "fit-20261116-120000-0001");
    run(&mut app, "monitor", "");
    let text = monitor_inspector(&app);
    assert!(
        text.contains("fit          + converged after 3 iteration(s) of a budget of 30"),
        "{text}"
    );
    assert!(
        !text.contains("iteration budget, not at a minimum"),
        "{text}"
    );
    // At another site: an uncertain submission is a warning, the manager was never asked here,
    // and what the transport said is kept.
    for expected in [
        "AT ANOTHER SITE",
        "site         ssh login.example",
        "submission   ! uncertain",
        "site says    not asked yet",
        "detail       the connection dropped after sbatch",
    ] {
        assert!(text.contains(expected), "missing `{expected}` in\n{text}");
    }
    let shown = draw(&mut app, 160, 45);
    assert!(
        shown.contains("from the result: 3 iteration(s); the live feed sampled 0"),
        "{shown}"
    );

    // A result with no iteration the feed missed draws the feed's trace, and a reconciled
    // submission keeps how it was resolved.
    select(&mut app, "fit-20261116-120000-0002");
    let text = monitor_inspector(&app);
    assert!(
        text.contains("fit          + converged after 0 iteration(s) of a budget of 30"),
        "{text}"
    );
    assert!(text.contains("submission   ! not_accepted"), "{text}");
    assert!(
        text.contains("detail       not found: submitted none"),
        "{text}"
    );
    let shown = draw(&mut app, 160, 45);
    assert!(!shown.contains("from the result"), "{shown}");

    // A job whose result is a single file is not read as a fit.
    select(&mut app, "simulate-20261116-120000-0003");
    let text = monitor_inspector(&app);
    assert!(!text.contains("converged after"), "{text}");
    assert!(!text.contains("AT ANOTHER SITE"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_state_start_and_calendar_origin_rows_name_their_state_and_value() {
    let dir = scratch("events");
    let mut events: Value = serde_json::from_slice(
        &fs::read(root().join("validation/clocks/fixtures/prehistory.events.json")).unwrap(),
    )
    .unwrap();
    let records = events["records"].as_array_mut().unwrap();
    records.insert(
        1,
        json!({
            "time": -60.0, "order": -1, "kind": "calendar_origin",
            "instant": "2026-01-01T00:00:00Z", "time_zone": "Europe/Warsaw",
            "subject": "1", "source_row": 0
        }),
    );
    let path = dir.join("calendar.events.json");
    fs::write(&path, serde_json::to_vec_pretty(&events).unwrap()).unwrap();
    let app = App::open(
        vec![
            root().join("validation/clocks/fixtures/prehistory.model.json"),
            path,
        ],
        ascii(),
    );
    assert_eq!(app.opened[0].kind_word(), "model + events");
    // Each record's state in its own word, with the event role and no warning colour.
    let records = &app.opened[0].events().unwrap().records;
    let states: Vec<&str> = records[..3]
        .iter()
        .map(|r| mantra_tui::views::events::record_state(r).0)
        .collect();
    assert_eq!(states, ["state start", "calendar origin", "series"]);
    for record in &records[..2] {
        let (_, role, kind) = mantra_tui::views::events::record_state(record);
        assert_eq!(role, mantra_api::plot::SeriesRole::Event);
        assert_eq!(kind, mantra_tui::theme::StateKind::Neutral);
    }
    // The table: a state start has no value; a calendar origin is its instant and zone.
    let shown = draw_area(100, 12, |frame, area| {
        mantra_tui::views::events::render(frame, area, &app)
    });
    let row = |word: &str| {
        shown
            .lines()
            .find(|l| l.contains(word))
            .unwrap_or_else(|| panic!("no `{word}` row in\n{shown}"))
            .to_string()
    };
    let start = row(". state star");
    let after_state = start.split(". state star").nth(1).unwrap();
    assert!(after_state.trim_start().starts_with('0'), "{start}");
    assert!(
        row(". calendar o").contains("2026-01-01T00:00:00Z (E"),
        "{shown}"
    );
    let _ = fs::remove_dir_all(&dir);
}

fn plot(
    spec: &mantra_api::plot::v1alpha1::PlotSpec,
    height: u16,
    window: Option<(f64, f64)>,
) -> String {
    let theme = ascii();
    draw_area(90, height, |frame, area| {
        mantra_tui::views::plot::render(
            frame,
            area,
            spec,
            mantra_tui::views::plot::PlotOptions {
                log_y: false,
                cursor: None,
                normalize_per_series: false,
                focused: false,
                x_window: window,
            },
            &theme,
        );
    })
}

#[test]
fn the_plot_skips_points_it_cannot_place_counts_what_a_window_leaves_out_and_shrinks_its_legend() {
    let app = App::open(
        vec![root().join("validation/run-bundle/golden_bundle")],
        ascii(),
    );
    let spec = app.plot_spec().unwrap();
    let n = spec.series[0].points.len();
    // A point that is not finite is not drawn and moves nothing else on the canvas.
    let mut with_nan = spec.clone();
    with_nan.series[0]
        .points
        .push(mantra_api::plot::v1alpha1::Point {
            x: f64::NAN,
            y: 1.0,
        });
    let clean = plot(&spec, 24, None);
    let drawn = plot(&with_nan, 24, None);
    assert_eq!(
        drawn.replace(&format!("({})", n + 1), &format!("({n})")),
        clean
    );
    // A window past every point, and one between two sampling times, draw no marker and count
    // every one left out.
    for window in [(1000.0, 2000.0), (12.1, 12.9)] {
        let shown = plot(&spec, 24, Some(window));
        assert!(
            shown.contains(&format!("{n} markers outside the window")),
            "{window:?}\n{shown}"
        );
    }

    // The legend takes three rows where the plot is tall, two where it is not, one where it is
    // short; an entry is never split.
    let mut many = spec.clone();
    many.series = (0..6)
        .map(|i| {
            let mut series = spec.series[0].clone();
            series.name = format!("a long series name number {i}");
            series
        })
        .collect();
    let legend_rows = |height: u16| {
        plot(&many, height, None)
            .lines()
            .filter(|l| l.contains("a long series name number"))
            .count()
    };
    assert_eq!(legend_rows(16), 3);
    assert_eq!(legend_rows(10), 2);
    assert_eq!(legend_rows(7), 1);
}

#[test]
fn a_point_label_names_its_subject_and_source_row_where_it_has_them() {
    use mantra_tui::views::plot::{record_of, source_row_of};
    assert_eq!(
        record_of("simple-01 row 7"),
        Some((Some("simple-01".to_string()), 7))
    );
    // A subject id holding spaces is kept whole; a label with no subject names only the row.
    assert_eq!(
        record_of("site 4 subject 2 row 12 "),
        Some((Some("site 4 subject 2".to_string()), 12))
    );
    assert_eq!(record_of("row 3"), Some((None, 3)));
    assert_eq!(source_row_of("simple-02 row 41"), Some(41));
    for label in ["simple-01 row seven", "simple-01 col 7", "7"] {
        assert_eq!(record_of(label), None, "{label}");
    }
}

#[test]
fn the_record_strip_names_each_state_and_draws_its_selection() {
    use mantra_api::engine::PredictionRecordState;
    use mantra_tui::views::records;
    assert_eq!(
        records::state_of(PredictionRecordState::Aggregate),
        (
            "aggregate",
            mantra_api::plot::SeriesRole::Aggregate,
            mantra_tui::theme::StateKind::Neutral
        )
    );
    assert_eq!(
        records::state_of(PredictionRecordState::Excluded),
        (
            "excluded",
            mantra_api::plot::SeriesRole::Excluded,
            mantra_tui::theme::StateKind::Fail
        )
    );
    // Nothing opened, or an artifact with no records of its own: no rows, and it says so.
    let empty = App::open(Vec::new(), ascii());
    let (header, widths, rows) = records::rows(&empty);
    assert!(header.is_empty() && widths.is_empty() && rows.is_empty());
    let model = App::open(
        vec![root().join("fixtures/mammillary_five_compartment.model.json")],
        ascii(),
    );
    assert!(records::rows(&model).2.is_empty());
    let shown = draw_area(60, 6, |frame, area| records::render(frame, area, &model));
    assert!(
        shown.contains("RESIDUAL RECORDS")
            && shown.contains("0 records")
            && shown.contains("no records"),
        "{shown}"
    );

    // A simulation's records: focused, the selected row is drawn reversed.
    let mut app = App::open(
        vec![root().join("validation/simulation/reports/oral_simulation_replicates.json")],
        ascii(),
    );
    app.events_cursor = 2;
    for (focus, reversed) in [(Focus::Events, true), (Focus::Plot, false)] {
        app.focus = focus;
        let mut terminal = Terminal::new(TestBackend::new(100, 10)).unwrap();
        terminal
            .draw(|frame| records::render(frame, Rect::new(0, 0, 100, 10), &app))
            .unwrap();
        let buffer = terminal.backend().buffer();
        let lines = screen_lines(buffer);
        assert!(lines[0].contains("SIMULATED RECORDS"), "{lines:?}");
        // The third record: the header is on row 1, the first record on row 2.
        let cell = &buffer[(3, 4)];
        assert_eq!(
            cell.modifier.contains(ratatui::style::Modifier::REVERSED),
            reversed,
            "{focus:?}: {lines:?}"
        );
    }
    // A strip with no room for a row keeps its header and title.
    let shown = draw_area(100, 3, |frame, area| records::render(frame, area, &app));
    assert!(shown.contains("SIMULATED RECORDS"), "{shown}");
    assert!(shown.contains("subject"), "{shown}");
}

#[test]
fn a_long_line_wraps_at_its_room_dropping_the_space_it_broke_at() {
    use mantra_tui::views::wrap_at_separators;
    // No separator in the room: the line is cut at the room, the space after it is not carried
    // to the next line, and the continuation is indented by two.
    assert_eq!(
        wrap_at_separators("abcdefghij klmnopqrstuvwxyz", 10),
        ["abcdefghij", "  klmnopqr", "  stuvwxyz"]
    );
    assert_eq!(
        mantra_tui::views::empty_style(),
        ratatui::style::Style::default()
    );
}

#[test]
fn the_palette_edits_from_its_start_and_runs_what_was_typed_over_another_suggestion() {
    use mantra_tui::command::{Availability, Palette};
    let mut palette = Palette::default();
    assert!(palette.input.is_empty() && palette.suggestions.is_empty());
    // Backspace at the start of the line changes nothing.
    palette.set("mark");
    palette.cursor = 0;
    palette.backspace();
    assert_eq!((palette.input.as_str(), palette.cursor), ("mark", 0));
    // An exact command word with another suggestion highlighted runs the typed command.
    palette.set("set --max-iterations 3");
    palette.refresh(&|_| Availability::Available);
    assert_eq!(palette.suggestions[0].spec.id, "set");
    assert!(
        palette.suggestions.len() > 1,
        "{}",
        palette.suggestions.len()
    );
    palette.select_next();
    assert_ne!(palette.suggestions[palette.selected].spec.id, "set");
    assert_eq!(
        palette.resolve(),
        Some(("set".to_string(), "--max-iterations 3".to_string()))
    );
}
