//! What a fit recorded beside its estimates, each under its own name in the inspector: a
//! penalty's groups, held parameters, a population search's stop, the saddle audit, the
//! gradient's backend, and why an uncertainty report is not applicable or unavailable.
//! Read from the record, never derived.
//!
//! The fits are written by the `mantra` executable of this build (`target/debug/mantra`); a
//! record no short fit writes (a group the penalty zeroed, a named uncertainty error) is the
//! same result with that one record edited, said where it is done.

use mantra_tui::theme::{ColorDepth, Theme};
use mantra_tui::views::fmt_num;
use mantra_tui::App;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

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

struct Fits {
    dir: PathBuf,
    /// A penalized fit (`--optimizer group-lasso`).
    lasso: PathBuf,
    /// A fit with a held parameter and a held random-effect group, audited for saddles.
    held: PathBuf,
    /// A multistart search.
    search: PathBuf,
}

fn fits() -> &'static Fits {
    static FITS: OnceLock<Fits> = OnceLock::new();
    FITS.get_or_init(|| {
        let dir =
            std::env::temp_dir().join(format!("mantra-tui-fit-records-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let s = |path: &Path| path.to_str().unwrap().to_string();
        let lasso = dir.join("lasso.json");
        mantra(&[
            "fit",
            "validation/covariates_bayesian/fixtures/wt_coefficients.model.json",
            "validation/basic/fixtures/simple_covariate.events.json",
            "--optimizer",
            "group-lasso",
            "--group-lasso-request",
            "validation/covariates_bayesian/fixtures/wt.group-lasso-request.json",
            "--no-uncertainty",
            "--output",
            &s(&lasso),
        ]);
        let held = dir.join("held.json");
        mantra(&[
            "fit",
            MODEL,
            EVENTS,
            "--held-request",
            "validation/basic/fixtures/simple_initial.held-request.json",
            "--saddle-policy",
            "audit",
            "--output",
            &s(&held),
        ]);
        let search = dir.join("search.json");
        mantra(&[
            "fit",
            MODEL,
            EVENTS,
            "--optimizer",
            "multistart",
            "--search-request",
            "crates/mantra-cli/tests/fixtures/probe_search_multistart.json",
            "--no-uncertainty",
            "--output",
            &s(&search),
        ]);
        Fits {
            dir,
            lasso,
            held,
            search,
        }
    })
}

fn plain() -> Theme {
    Theme {
        depth: ColorDepth::None,
        glyphs: false,
    }
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn edited(name: &str, value: &Value) -> PathBuf {
    let path = fits().dir.join(name);
    std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
    path
}

/// The inspector's lines for `path`, as they are before the pane wraps them.
fn inspector(path: &Path) -> Vec<String> {
    let app = App::open(vec![path.to_path_buf()], plain());
    assert_eq!(
        app.selected_entry().unwrap().kind_word(),
        "fit output",
        "{}",
        path.display()
    );
    mantra_tui::views::details::lines(&app)
        .iter()
        .map(|line| line.spans.iter().map(|s| s.content.as_ref()).collect())
        .collect()
}

/// A row of the inspector: the key in fourteen columns, then the value.
fn row(key: &str, value: impl AsRef<str>) -> String {
    format!("{key:<14} {}", value.as_ref())
}

#[track_caller]
fn at(lines: &[String], needle: &str) -> usize {
    lines
        .iter()
        .position(|line| line == needle)
        .unwrap_or_else(|| panic!("no line `{needle}` in:\n{}", lines.join("\n")))
}

fn number(value: &Value) -> String {
    fmt_num(value.as_f64().unwrap())
}

#[test]
fn a_penalized_fit_lists_its_penalty_its_proximal_residual_and_each_group_in_or_held_out() {
    let fit = read(&fits().lasso);
    let lasso = &fit["group_lasso"];
    assert_eq!(lasso["objective"], "lasso(LaplaceContinuous)");
    let lines = inspector(&fits().lasso);
    at(&lines, &row("objective", "lasso(LaplaceContinuous)"));
    // The two parts of the value: the likelihood under its own name, then the penalty.
    at(
        &lines,
        &row(
            "its parts",
            format!(
                "LaplaceContinuous {}, penalty {}",
                number(&lasso["components"]["likelihood"]),
                number(&lasso["components"]["penalty"])
            ),
        ),
    );
    at(
        &lines,
        "a penalized estimate at one declared penalty: not a maximum-likelihood fit, and no marginal-fit reader takes it",
    );
    let section = at(&lines, "-- GROUP LASSO ");
    assert_eq!(lines[section + 1], row("lambda", number(&lasso["lambda"])));
    assert_eq!(
        lines[section + 2],
        row(
            "proximal",
            format!(
                "residual {} against {}",
                number(&lasso["kkt_residual"]),
                number(&lasso["kkt_tolerance"])
            )
        )
    );
    // Each group by its id with its own norm: both are in at this penalty.
    let groups = lasso["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 2);
    for (offset, group) in groups.iter().enumerate() {
        assert_eq!(group["zeroed"], false);
        assert_eq!(
            lines[section + 3 + offset],
            format!(
                "{:<14} in: norm {}",
                group["id"].as_str().unwrap(),
                number(&group["norm"])
            )
        );
    }

    // The same record with the second group zeroed by the penalty, and with no residual
    // recorded: the group is said to be held out, never shown with a norm of its own.
    let mut other = fit.clone();
    let record = other["group_lasso"].as_object_mut().unwrap();
    record.remove("kkt_residual");
    record["groups"][1]["zeroed"] = json!(true);
    record["groups"][1]["norm"] = json!(0.0);
    let lines = inspector(&edited("lasso-zeroed.json", &other));
    let section = at(&lines, "-- GROUP LASSO ");
    assert_eq!(
        lines[section + 2],
        format!(
            "{:<14} in: norm {}",
            groups[0]["id"].as_str().unwrap(),
            number(&groups[0]["norm"])
        ),
        "no proximal row without a residual"
    );
    assert_eq!(
        lines[section + 3],
        format!(
            "{:<14} held out by the penalty (norm 0)",
            groups[1]["id"].as_str().unwrap()
        )
    );
}

#[test]
fn held_targets_the_saddle_audit_and_the_gradient_backend_are_the_fits_own_records() {
    let fit = read(&fits().held);
    let lines = inspector(&fits().held);
    // The backend is the record's word, its underscores as spaces.
    at(
        &lines,
        &row(
            "gradient",
            fit["laplace_gradient_backend"]
                .as_str()
                .unwrap()
                .replace('_', " "),
        ),
    );
    // A held parameter by its id; a held group by its block and its effects.
    let held = at(&lines, "-- HELD (2) ");
    assert_eq!(lines[held + 1], "parameter Ka");
    assert_eq!(lines[held + 2], "random effect group IIV: ETA_KA");
    let audit = &fit["saddle_audit"];
    let section = at(&lines, "-- SADDLE AUDIT ");
    assert_eq!(
        lines[section + 1],
        row(
            "outcome",
            audit["outcome"].as_str().unwrap().replace('_', " ")
        )
    );
    assert_eq!(
        lines[section + 2],
        row(
            "first stop",
            audit["first_stop"].as_str().unwrap().replace('_', " ")
        )
    );
    assert_eq!(
        lines[section + 3],
        row(
            "final stop",
            audit["final_stop"].as_str().unwrap().replace('_', " ")
        )
    );
    assert_eq!(
        (
            audit["resets_accepted"].as_u64(),
            audit["resets_attempted"].as_u64()
        ),
        (Some(0), Some(0))
    );
    assert_eq!(
        lines[section + 4],
        row("resets", "0 accepted of 0 attempted")
    );

    // Edited records: resets taken, an outcome left out, a stopping policy and a joint pass
    // written as named variants, and a held target with neither an id nor a block.
    let mut other = fit.clone();
    let object = other.as_object_mut().unwrap();
    let audit = object["saddle_audit"].as_object_mut().unwrap();
    audit.insert("resets_attempted".into(), json!(3));
    audit.insert("resets_accepted".into(), json!(2));
    audit.insert("outcome".into(), Value::Null);
    object.insert(
        "stopping_policy".into(),
        json!({"kind": "relative_objective", "tolerance": 1e-6}),
    );
    object.insert("gradient_realization".into(), json!("tape_reverse"));
    object.insert(
        "diagnostics_unavailable".into(),
        json!("the diagnostics step was refused"),
    );
    object["held"]["held"]
        .as_array_mut()
        .unwrap()
        .push(json!({"target": "omega_cell", "row": 1}));
    let lines = inspector(&edited("held-edited.json", &other));
    at(&lines, &row("stopping", "relative objective"));
    at(&lines, &row("joint pass", "tape reverse"));
    at(
        &lines,
        &row(
            "diagnostics",
            "unavailable: the diagnostics step was refused",
        ),
    );
    let held = at(&lines, "-- HELD (3) ");
    assert_eq!(
        lines[held + 3],
        r#"omega cell {"row":1,"target":"omega_cell"}"#,
        "a target the view has no words for is shown as written"
    );
    let section = at(&lines, "-- SADDLE AUDIT ");
    assert!(
        lines[section + 1].starts_with("first stop"),
        "a null outcome has no row: {}",
        lines[section + 1]
    );
    at(&lines, &row("resets", "2 accepted of 3 attempted"));

    // No held target, no section.
    let mut none = fit.clone();
    none["held"]["held"] = json!([]);
    let lines = inspector(&edited("held-none.json", &none));
    assert!(
        !lines.iter().any(|line| line.starts_with("-- HELD")),
        "{lines:?}"
    );
}

#[test]
fn a_population_search_shows_its_algorithm_and_stop_and_says_it_tests_no_gradient() {
    let fit = read(&fits().search);
    let search = &fit["global_search"];
    let lines = inspector(&fits().search);
    let section = at(&lines, "-- POPULATION SEARCH ");
    assert_eq!(lines[section + 1], row("algorithm", "multistart"));
    assert_eq!(
        lines[section + 2],
        row("stop", search["stop"].as_str().unwrap().replace('_', " "))
    );
    assert_eq!(
        lines[section + 3],
        row(
            "convergence",
            search["convergence"].as_str().unwrap().replace('_', " ")
        )
    );
    assert_eq!(
        lines[section + 4],
        "a search tests no gradient: it is converged only on its declared stop test"
    );
    // A stop the record leaves null has no row.
    let mut other = fit.clone();
    other["global_search"]["stop"] = Value::Null;
    let lines = inspector(&edited("search-no-stop.json", &other));
    let section = at(&lines, "-- POPULATION SEARCH ");
    assert!(
        lines[section + 2].starts_with("convergence"),
        "{}",
        lines[section + 2]
    );
}

#[test]
fn an_uncertainty_step_that_is_not_applicable_or_ended_in_an_error_is_said_with_its_reason() {
    let fit = read(&fits().search);
    assert!(fit.get("uncertainty").is_none_or(Value::is_null));
    // Not applicable, in the fitter's words.
    let mut other = fit.clone();
    other["uncertainty_not_applicable"] = json!("a penalized estimate has no sampling law here");
    let lines = inspector(&edited("uncertainty-not-applicable.json", &other));
    let section = at(&lines, "-- UNCERTAINTY ");
    assert_eq!(lines[section + 1], row("report", "not applicable"));
    assert_eq!(
        lines[section + 2],
        row("why", "a penalized estimate has no sampling law here")
    );
    // The step ended in a named error: the fit is kept and the error shown (#323).
    let mut other = fit.clone();
    other["uncertainty_unavailable"] = json!("the metric has no Cholesky factor");
    let lines = inspector(&edited("uncertainty-unavailable.json", &other));
    let section = at(&lines, "-- UNCERTAINTY ");
    assert!(
        lines[section + 1].starts_with(&row("report", ""))
            && lines[section + 1].ends_with(" unavailable"),
        "{}",
        lines[section + 1]
    );
    assert_eq!(
        lines[section + 2],
        row("error", "the metric has no Cholesky factor")
    );
    // Neither record: no section at all.
    let lines = inspector(&fits().search);
    assert!(!lines.contains(&"-- UNCERTAINTY ".to_string()), "{lines:?}");

    // Captured failures stay listed by subject, and a prior with a flat factor is said to
    // be improper, each factor with its own `-log pi`.
    let mut other = fit.clone();
    other["population_evaluation"]["failures"] = json!([
        {"subject": "simple-03", "message": "the mode search stopped short"},
        {"subject": "simple-05", "error": "no Cholesky factor at the mode"},
        {"stage": "laplace"}
    ]);
    other["population_prior"] = json!({
        "improper": true,
        "factors": [
            {"label": "flat(V)", "value": 0.0, "normalized": false},
            {"value": 9.0},
            {"label": "normal(CL, natural)", "value": 1.25, "normalized": true}
        ]
    });
    let lines = inspector(&edited("failures.json", &other));
    let section = at(&lines, "-- FAILURES (3) ");
    assert_eq!(
        &lines[section + 1..section + 4],
        [
            "✕ simple-03: the mode search stopped short",
            "✕ simple-05: no Cholesky factor at the mode",
            "✕ ?: captured failure",
        ]
    );
    let prior = at(&lines, "-- POPULATION PRIOR ");
    assert_eq!(
        lines[prior + 1],
        "improper: a factor is flat, so the posterior may have no normalizing constant"
    );
    assert_eq!(
        lines[prior + 2],
        format!("flat(V)  -log pi {} (not normalized)", fmt_num(0.0))
    );
    // The factor with no label is passed over; the next one follows directly.
    assert_eq!(
        lines[prior + 3],
        format!("normal(CL, natural)  -log pi {}", fmt_num(1.25))
    );
}

/// A diagnostics report says which subjects it could not evaluate, each with its reason, and what
/// the model does not define, with the command that supplies it where one does (issue #512).
#[test]
fn a_diagnostics_report_shows_its_failed_subjects_and_what_the_model_does_not_define() {
    let shown = |name: &str, report: &Value| -> Vec<String> {
        let app = App::open(vec![edited(name, report)], plain());
        assert_eq!(
            app.selected_entry().unwrap().kind_word(),
            "diagnostics report"
        );
        mantra_tui::views::details::lines(&app)
            .iter()
            .map(|line| line.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect()
    };
    let whole = read(&root().join("validation/diagnostics/reports/oral_diagnostics.json"));
    let lines = shown("diagnostics-whole.json", &whole);
    assert!(
        !lines
            .iter()
            .any(|l| l.contains("FAILED SUBJECTS") || l.contains("NOT DEFINED")),
        "{lines:?}"
    );
    let mut partial = whole.clone();
    partial["evaluation_failures"] = json!({
        "total_subjects": 9, "evaluated_subjects": 7, "failed_subjects": 2,
        "subjects": [
            {"subject": "s-03", "reason": "no Cholesky factor at the mode"},
            {"subject": "s-08", "reason": "the solve did not finish"}
        ]
    });
    partial["unavailable_sections"] = json!([
        {"section": "npde", "reason": "the records are scored together",
         "supported_command": "mantra vpc"},
        {"section": "geometric_leverage", "reason": "no record has a weight of its own"}
    ]);
    let lines = shown("diagnostics-partial.json", &partial);
    let failed = at(&lines, "-- FAILED SUBJECTS (2 OF 9) ");
    assert!(lines[failed + 1].ends_with("s-03: no Cholesky factor at the mode"));
    assert!(lines[failed + 2].ends_with("s-08: the solve did not finish"));
    let undefined = at(&lines, "-- NOT DEFINED FOR THIS MODEL ");
    assert_eq!(
        lines[undefined + 1],
        "npde: the records are scored together (mantra vpc)"
    );
    assert_eq!(
        lines[undefined + 2],
        "geometric_leverage: no record has a weight of its own"
    );
}
