//! A stage result's page, one per law: the recovery stage, the SAEM reference stage, the
//! importance evaluation and its EM, the variational bound, the support distribution, and a
//! pipeline's result opened as a file. Every row asserted here is read from the result the
//! page was drawn from, so a page that words one law as another, or drops a count, fails.
//!
//! The results are written by the `mantra` executable of this build (`target/debug/mantra`);
//! a branch no short run reaches (a failed subject update, a closing draw that failed) is the
//! same result with that one record edited, said where it is done.

use mantra_tui::action::Action;
use mantra_tui::theme::{ColorDepth, StateKind, Theme};
use mantra_tui::views::fmt_num;
use mantra_tui::{screen_lines, App, MainView, Opened};
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const ORAL_MODEL: &str = "validation/first_order_gaussian/fixtures/oral_combined.model.json";
const ORAL_EVENTS: &str = "validation/first_order_gaussian/fixtures/oral.events.json";
const PRIOR: &str = "crates/mantra-cli/tests/fixtures/probe_population_prior.json";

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

/// The results every test reads, written once.
struct Results {
    dir: PathBuf,
    /// An iterative two-stage stage under a declared prior (`--output`).
    its: PathBuf,
    /// The first-order law under the same prior.
    first_order: PathBuf,
    /// A pipeline's bundle: SAEM with its stationarity test, then an importance evaluation.
    saem: PathBuf,
    /// A pipeline's bundle: iterative two-stage, then Laplace.
    recovery: PathBuf,
    importance_em: PathBuf,
    variational: PathBuf,
}

fn results() -> &'static Results {
    static RESULTS: OnceLock<Results> = OnceLock::new();
    RESULTS.get_or_init(|| {
        let dir =
            std::env::temp_dir().join(format!("mantra-tui-stage-pages-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let at = |name: &str| dir.join(name);
        let s = |path: &Path| path.to_str().unwrap().to_string();
        let its = at("its.json");
        mantra(&[
            "fit",
            MODEL,
            EVENTS,
            "--optimizer",
            "iterative-two-stage",
            "--population-objective",
            "iterative-two-stage-gaussian",
            "--population-prior",
            PRIOR,
            "--output",
            &s(&its),
        ]);
        let first_order = at("first-order.json");
        mantra(&[
            "fit",
            MODEL,
            EVENTS,
            "--optimizer",
            "full-fisher-rao-trust-region",
            "--population-objective",
            "first-order-gaussian-continuous",
            "--population-prior",
            PRIOR,
            "--output",
            &s(&first_order),
        ]);
        // The CLI's own pipeline fixture, with the stationarity test it leaves off asked for.
        let request = std::fs::read_to_string(
            root().join("crates/mantra-cli/tests/fixtures/saem_then_importance.pipeline.json"),
        )
        .unwrap();
        let tested = request.replace(
            "\"stationarity_test\": false",
            "\"stationarity_test\": true",
        );
        assert_ne!(
            tested, request,
            "the fixture no longer declares the test off"
        );
        let saem_request = at("saem.pipeline.json");
        std::fs::write(&saem_request, tested).unwrap();
        let saem = at("saem");
        mantra(&[
            "fit-pipeline",
            ORAL_MODEL,
            ORAL_EVENTS,
            &s(&saem_request),
            "--bundle",
            &s(&saem),
        ]);
        let recovery = at("recovery");
        mantra(&[
            "fit-pipeline",
            MODEL,
            EVENTS,
            "crates/mantra-cli/tests/fixtures/iterative_two_stage_then_laplace.pipeline.json",
            "--bundle",
            &s(&recovery),
        ]);
        let importance_em = at("importance-em.json");
        mantra(&[
            "fit",
            MODEL,
            EVENTS,
            "--optimizer",
            "importance-em",
            "--population-objective",
            "importance-sampling-em",
            "--importance-em-request",
            "crates/mantra-cli/tests/fixtures/probe_importance_em.json",
            "--output",
            &s(&importance_em),
        ]);
        let variational = at("variational.json");
        mantra(&[
            "fit",
            MODEL,
            EVENTS,
            "--optimizer",
            "variational",
            "--population-objective",
            "gaussian-variational-bound",
            "--variational-request",
            "crates/mantra-cli/tests/fixtures/probe_variational.json",
            "--output",
            &s(&variational),
        ]);
        Results {
            dir,
            its,
            first_order,
            saem,
            recovery,
            importance_em,
            variational,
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

/// `value` written beside the generated results under `name`.
fn edited(name: &str, value: &Value) -> PathBuf {
    let path = results().dir.join(name);
    std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
    path
}

fn open(path: &Path) -> App {
    App::open(vec![path.to_path_buf()], plain())
}

/// The screen's three columns, each as its own text: wide enough that no row of a page wraps
/// and tall enough that none is cut.
fn columns(app: &mut App) -> [String; 3] {
    let mut terminal = Terminal::new(TestBackend::new(400, 200)).unwrap();
    app.handle(Action::Resize(400, 200));
    terminal.draw(|frame| app.render(frame)).unwrap();
    let mut out = [String::new(), String::new(), String::new()];
    for line in screen_lines(terminal.backend().buffer()) {
        let cells: Vec<&str> = line.split('│').collect();
        // `│runs││main││details│`: the three panels are the odd cells.
        if cells.len() == 7 {
            for (column, cell) in [cells[1], cells[3], cells[5]].into_iter().enumerate() {
                out[column].push_str(cell.trim_end());
                out[column].push('\n');
            }
        }
    }
    out
}

/// The whole screen at the same size: the panels' titles and corners are on their borders.
fn screen(app: &mut App) -> String {
    let mut terminal = Terminal::new(TestBackend::new(400, 200)).unwrap();
    app.handle(Action::Resize(400, 200));
    terminal.draw(|frame| app.render(frame)).unwrap();
    screen_lines(terminal.backend().buffer()).join("\n")
}

/// The result page: the main column.
fn page(app: &mut App) -> String {
    let [_, main, _] = columns(app);
    main
}

/// The inspector's lines as they are before the pane wraps them.
fn inspector(app: &App) -> String {
    mantra_tui::views::details::lines(app)
        .iter()
        .map(|line| {
            line.spans
                .iter()
                .map(|span| span.content.as_ref())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A row of the page as the stage view writes it: the key in fifteen columns, then the value.
fn row(key: &str, value: impl AsRef<str>) -> String {
    format!("{key:<15} {}", value.as_ref())
}

fn warned(text: &str) -> String {
    format!("{} {text}", plain().state_glyph(StateKind::Warn))
}

fn passed(text: &str) -> String {
    format!("{} {text}", plain().state_glyph(StateKind::Ok))
}

#[track_caller]
fn has(page: &str, needle: &str) {
    assert!(page.contains(needle), "no `{needle}` in:\n{page}");
}

#[track_caller]
fn lacks(page: &str, needle: &str) {
    assert!(!page.contains(needle), "`{needle}` in:\n{page}");
}

fn number(value: &Value) -> String {
    fmt_num(value.as_f64().unwrap())
}

#[test]
fn a_recovery_stage_names_its_evaluator_surrogate_seed_and_the_parts_of_what_it_minimized() {
    let path = &results().its;
    let stage = read(path);
    let (header, result) = (&stage["header"], &stage["payload"]["result"]);
    let mut app = open(path);
    let entry = app.selected_entry().unwrap();
    assert_eq!(entry.kind_word(), "stage result");
    assert_eq!(entry.status_word(), "completed");
    // The command is the optimizer the stage's own header names.
    assert_eq!(entry.command(), "iterative-two-stage");
    assert_eq!(app.view, MainView::Result);
    let text = page(&mut app);
    has(&text, "RESULT");
    has(
        &text,
        &row("objective", header["objective_name"].as_str().unwrap()),
    );
    has(&text, &row("kind", "iterative two-stage recovery"));
    has(
        &text,
        &row("stopped", header["terminal_reason"].as_str().unwrap()),
    );
    has(&text, &row("optimizer", "iterative-two-stage"));
    has(&text, &row("subjects", "8 of 8 evaluated, 0 failed"));
    has(
        &text,
        "a recovery stage: its point starts a later stage and is never a final estimate",
    );
    has(&text, &row("value", number(&result["objective"])));
    has(&text, &row("evaluator", "LaplaceContinuous"));
    has(
        &text,
        &row("surrogate", "ConditionalGaussianMomentSurrogate"),
    );
    has(
        &text,
        &row(
            "iterations",
            result["iterations"].as_array().unwrap().len().to_string(),
        ),
    );
    has(
        &text,
        &row(
            "latent seed",
            "carried: it starts a following stage's searches",
        ),
    );
    // The prior's record: the name of what was minimized and its two parts, each the record's.
    let prior = &result["population_prior"];
    assert_eq!(prior["objective"], "map(LaplaceContinuous)");
    has(&text, &row("minimized", "map(LaplaceContinuous)"));
    has(
        &text,
        &row(
            "its parts",
            format!(
                "likelihood {}, prior {}",
                number(&prior["components"]["likelihood"]),
                number(&prior["components"]["population_prior"])
            ),
        ),
    );
    let converged = header["converged"].as_bool().unwrap();
    has(
        &text,
        &row(
            "state",
            if converged {
                passed("converged")
            } else {
                warned("not converged")
            },
        ),
    );
    // The inspector's summary says the same kind and state, and where the page is.
    let details = inspector(&app);
    has(&details, &row("kind", "iterative two-stage recovery"));
    has(&details, "`plot result` shows its page");

    // The same result with its seed left out, three subjects failed, a parameter held and the
    // other convergence flag: each row follows its own record.
    let mut other = stage.clone();
    other["payload"]["result"]
        .as_object_mut()
        .unwrap()
        .remove("latent_seed")
        .expect("the stage carried a seed");
    other["header"]["converged"] = json!(!converged);
    other["header"]["standing"]["failed_subjects"] = json!(3);
    other["header"]["held"] = json!(["Ka", "V"]);
    let mut app = open(&edited("its-edited.json", &other));
    let text = page(&mut app);
    has(&text, &row("latent seed", "none"));
    has(&text, &row("subjects", "5 of 8 evaluated, 3 failed"));
    has(&text, &row("held", "Ka, V"));
    has(
        &text,
        &row(
            "state",
            if converged {
                warned("not converged")
            } else {
                passed("converged")
            },
        ),
    );
}

#[test]
fn a_first_order_stage_says_whether_its_own_uncertainty_is_in_the_result() {
    let path = &results().first_order;
    let stage = read(path);
    let result = &stage["payload"]["result"];
    assert!(!result["uncertainty"].is_null(), "the fit wrote its report");
    let mut app = open(path);
    let text = page(&mut app);
    has(&text, &row("kind", "first-order Gaussian fit"));
    has(
        &text,
        "an estimate of this first-order law, never of a marginal objective",
    );
    has(&text, &row("value", number(&result["objective"])));
    has(
        &text,
        &row(
            "uncertainty",
            "of this law's Fisher information, in the result",
        ),
    );
    has(
        &text,
        &row("minimized", "map(FirstOrderGaussianContinuous)"),
    );
    // With the report left out of the record the page says there is none, and with the prior's
    // record left out it names no second objective.
    let mut bare = stage.clone();
    let object = bare["payload"]["result"].as_object_mut().unwrap();
    object.remove("uncertainty").unwrap();
    object.remove("population_prior").unwrap();
    let mut app = open(&edited("first-order-bare.json", &bare));
    let text = page(&mut app);
    has(&text, &row("uncertainty", "none in the result"));
    lacks(&text, "minimized");
    lacks(&text, "its parts");
}

#[test]
fn a_saem_stage_is_stationary_or_not_and_its_value_is_one_evaluation() {
    let bundle = &results().saem;
    let mut app = open(bundle);
    assert_eq!(app.view, MainView::Result);
    let text = page(&mut app);
    has(&text, "2 planned: 2 ran, 0 failed, 0 not run");
    // Neither stage is a marginal fit: the pipeline has no authoritative stage and says so.
    has(
        &text,
        &row(
            "authoritative",
            warned("none: no final marginal-integral stage met its convergence rule"),
        ),
    );
    has(
        &text,
        "1 saem StochasticApproximationEm: not stationary (schedule_complete)",
    );
    // With no authoritative stage the last stage that ran is the one shown.
    has(
        &text,
        ">2 importance ImportanceSamplingContinuous: evaluation qualified",
    );
    // The hand-over into the evaluation, as the pipeline recorded it.
    has(
        &text,
        "   from saem (continued from an unconverged point); latent seed seeded",
    );

    assert!(app.dispatch("stage", "saem", "palette"), "{}", app.status);
    let stage = read(&bundle.join("stage-saem.json"));
    let result = &stage["payload"]["result"];
    let test = &result["stationarity"];
    assert_eq!(
        test["passed"], false,
        "the short schedule is not stationary"
    );
    let text = page(&mut app);
    has(&text, ">1 saem StochasticApproximationEm");
    has(&text, &row("kind", "SAEM reference stage"));
    has(
        &text,
        "a reference stage, never the production estimator: a completed schedule is not convergence",
    );
    has(
        &text,
        &row(
            "value",
            format!(
                "{} (LaplaceContinuous, once, at the last iterate)",
                number(&result["objective"])
            ),
        ),
    );
    has(
        &text,
        &row(
            "stationarity",
            format!(
                "not passed: Newton decrement {} against {}",
                test.get("newton_decrement")
                    .and_then(Value::as_f64)
                    .map(fmt_num)
                    .unwrap_or_else(|| "n/a".into()),
                number(&test["tolerance"])
            ),
        ),
    );
    has(
        &text,
        &row("undecided", test["undecided"].as_str().unwrap()),
    );
    has(
        &text,
        &row("state", warned("not stationary (schedule_complete)")),
    );
    lacks(&text, "subject update(s) failed");

    // The stage's file on its own, edited: a passed test with its decrement, no evaluation
    // asked for, and one subject whose update failed.
    let mut other = stage.clone();
    other["header"]["converged"] = json!(true);
    let object = other["payload"]["result"].as_object_mut().unwrap();
    object.remove("objective");
    object.insert(
        "failures".into(),
        json!([{"subject": "subject-1", "stage": "laplace_log_determinant", "message": "no factor"}]),
    );
    let test = object["stationarity"].as_object_mut().unwrap();
    test.insert("passed".into(), json!(true));
    test.insert("newton_decrement".into(), json!(0.004));
    test.remove("undecided");
    let mut app = open(&edited("saem-edited.json", &other));
    assert_eq!(app.selected_entry().unwrap().command(), "saem");
    let text = page(&mut app);
    has(&text, &row("state", passed("stationary")));
    has(
        &text,
        &row("value", "not evaluated (marginal_evaluation: false)"),
    );
    has(
        &text,
        &row(
            "stationarity",
            format!(
                "passed: Newton decrement {} against {}",
                fmt_num(0.004),
                fmt_num(0.01)
            ),
        ),
    );
    lacks(&text, "undecided");
    has(&text, &warned("1 subject update(s) failed of 8 subjects"));
    lacks(&text.to_lowercase(), " converged");

    // And with no test in the record at all.
    other["payload"]["result"]
        .as_object_mut()
        .unwrap()
        .remove("stationarity");
    let mut app = open(&edited("saem-untested.json", &other));
    has(&page(&mut app), &row("stationarity", "not tested"));
}

#[test]
fn an_importance_evaluation_counts_every_draw_and_is_qualified_or_not() {
    let bundle = &results().saem;
    let stage = read(&bundle.join("stage-importance.json"));
    let result = &stage["payload"]["result"];
    let mut app = open(bundle);
    assert!(
        app.dispatch("stage", "importance", "palette"),
        "{}",
        app.status
    );
    let text = page(&mut app);
    has(&text, &row("kind", "importance-sampling evaluation"));
    has(
        &text,
        "an evaluation at the point given: it moved no parameter and is no fit",
    );
    has(&text, &row("state", passed("evaluation qualified")));
    has(
        &text,
        &row(
            "value",
            format!(
                "{} (standard error {}, expected bias of its log {})",
                number(&result["objective"]),
                number(&result["standard_error"]),
                number(&result["expected_bias"])
            ),
        ),
    );
    has(
        &text,
        &row(
            "draws",
            "200 per subject; 0 failed and 0 of zero weight, all in the denominator",
        ),
    );
    has(
        &text,
        &row(
            "smallest ESS",
            number(&result["smallest_effective_sample_size"]),
        ),
    );
    has(&text, &row("evaluation", passed("qualified")));

    // The same evaluation with failed and zero-weight draws and a reason it is unqualified.
    let mut other = stage.clone();
    let object = other["payload"]["result"].as_object_mut().unwrap();
    object.insert("qualified".into(), json!(false));
    object.insert("failed_draws".into(), json!(7));
    object.insert("zero_weight_draws".into(), json!(11));
    object.insert(
        "unqualified".into(),
        json!(["subject-3: effective sample size 4.2 is below 20"]),
    );
    let mut app = open(&edited("importance-unqualified.json", &other));
    assert_eq!(
        app.selected_entry().unwrap().command(),
        "importance-sampling"
    );
    let text = page(&mut app);
    has(&text, &row("state", warned("evaluation not qualified")));
    has(&text, &row("evaluation", warned("not qualified")));
    has(
        &text,
        &row(
            "draws",
            "200 per subject; 7 failed and 11 of zero weight, all in the denominator",
        ),
    );
    has(
        &text,
        &warned("subject-3: effective sample size 4.2 is below 20"),
    );
    lacks(&text.to_lowercase(), "converged");
}

#[test]
fn importance_em_shows_its_value_with_its_error_and_its_final_evaluation() {
    let path = &results().importance_em;
    let stage = read(path);
    let (header, result) = (&stage["header"], &stage["payload"]["result"]);
    let mut app = open(path);
    assert_eq!(app.selected_entry().unwrap().command(), "importance-em");
    let text = page(&mut app);
    has(&text, &row("objective", "ImportanceSamplingEm"));
    has(&text, &row("kind", "importance-sampling EM"));
    has(
        &text,
        "Monte Carlo EM: its objective is one evaluation at its last iterate",
    );
    assert_eq!(header["converged"], false);
    has(
        &text,
        &row(
            "state",
            warned(&format!(
                "not stationary ({})",
                header["terminal_reason"].as_str().unwrap()
            )),
        ),
    );
    has(
        &text,
        &row(
            "value",
            format!(
                "{} (standard error {})",
                number(&result["objective"]),
                number(&result["objective_standard_error"])
            ),
        ),
    );
    has(
        &text,
        &row(
            "draws",
            format!("{} evaluated", result["draws_evaluated"].as_u64().unwrap()),
        ),
    );
    // The final evaluation is its own section, with its own value and draws.
    let (_, evaluation) = text
        .split_once("-- FINAL EVALUATION")
        .unwrap_or_else(|| panic!("no final evaluation in:\n{text}"));
    let last = &result["final_evaluation"];
    has(
        evaluation,
        &row(
            "value",
            format!(
                "{} (standard error {}, expected bias of its log {})",
                number(&last["objective"]),
                number(&last["standard_error"]),
                number(&last["expected_bias"])
            ),
        ),
    );
    has(
        evaluation,
        &format!(
            "{} per subject;",
            last["draws_per_subject"].as_u64().unwrap()
        ),
    );
    lacks(&text, "subject update(s) failed");

    let mut other = stage.clone();
    other["header"]["converged"] = json!(true);
    other["payload"]["result"]["failures"] = json!([
        {"subject": "simple-01", "stage": "importance_weights", "message": "no finite weight"},
        {"subject": "simple-02", "stage": "importance_weights", "message": "no finite weight"}
    ]);
    let mut app = open(&edited("importance-em-edited.json", &other));
    let text = page(&mut app);
    has(&text, &row("state", passed("stationary")));
    has(&text, &warned("2 subject update(s) failed of 8 subjects"));
}

#[test]
fn a_variational_stage_is_a_bound_with_its_divergence_and_one_posterior_per_subject() {
    let path = &results().variational;
    let stage = read(path);
    let (header, result) = (&stage["header"], &stage["payload"]["result"]);
    let mut app = open(path);
    assert_eq!(app.selected_entry().unwrap().command(), "variational");
    let text = page(&mut app);
    has(&text, &row("objective", "GaussianVariationalBound"));
    has(&text, &row("kind", "variational bound"));
    has(
        &text,
        "a bound, never a marginal likelihood, and never ranked against one",
    );
    // The value is under the word `bound`: the page has no `value` row for it.
    has(
        &text,
        &row(
            "bound",
            format!(
                "{} (standard error {})",
                number(&result["objective"]),
                number(&result["objective_standard_error"])
            ),
        ),
    );
    lacks(&text, &format!("{:<15} ", "value"));
    has(&text, &row("divergence", number(&result["divergence"])));
    has(
        &text,
        &row(
            "iterations",
            result["iterations"].as_array().unwrap().len().to_string(),
        ),
    );
    has(
        &text,
        &row("posteriors", "one Gaussian per subject: 8 of 8"),
    );
    assert_eq!(header["converged"], false);
    has(
        &text,
        &row(
            "state",
            warned(&format!(
                "not stationary ({})",
                header["terminal_reason"].as_str().unwrap()
            )),
        ),
    );
    lacks(&text, "started at the prior");

    // No bound where a closing draw failed, said with the count; two posteriors fewer, and
    // three subjects started at the prior.
    let failure =
        |subject: &str| json!({"subject": subject, "stage": "closing_draws", "message": "x"});
    let mut other = stage.clone();
    other["header"]["converged"] = json!(true);
    let object = other["payload"]["result"].as_object_mut().unwrap();
    object.remove("objective");
    object.remove("objective_standard_error");
    object.insert(
        "closing_failures".into(),
        json!([failure("simple-01"), failure("simple-02")]),
    );
    object.insert(
        "prior_started_subjects".into(),
        json!([
            failure("simple-03"),
            failure("simple-04"),
            failure("simple-05")
        ]),
    );
    object["posteriors"].as_array_mut().unwrap().truncate(6);
    let mut app = open(&edited("variational-edited.json", &other));
    let text = page(&mut app);
    has(
        &text,
        &row("bound", "none: a closing draw failed for 2 subject(s)"),
    );
    has(
        &text,
        &row("posteriors", "one Gaussian per subject: 6 of 8"),
    );
    has(&text, &warned("3 subject(s) started at the prior"));
    has(&text, &row("state", passed("stationary")));
}

#[test]
fn a_support_distribution_lists_its_points_by_weight_with_the_grid_and_its_certificate() {
    let path = root().join("validation/segmented_iov/fixtures/imm.support-stage.json");
    let stage = read(&path);
    let (header, result) = (&stage["header"], &stage["payload"]["result"]);
    let mut app = open(&path);
    assert_eq!(app.selected_entry().unwrap().command(), "npag");
    let text = page(&mut app);
    has(&text, &row("objective", "DiscreteMixingContinuous"));
    has(&text, &row("kind", "support distribution (NPAG)"));
    has(
        &text,
        "a discrete mixing distribution on its support: no Gaussian Omega is estimated",
    );
    // The state is the header's own flag, worded for a grid.
    assert_eq!(header["converged"], false);
    has(
        &text,
        &row(
            "state",
            warned(&format!(
                "grid not converged ({})",
                header["terminal_reason"].as_str().unwrap()
            )),
        ),
    );
    has(
        &text,
        &row("log-likelihood", number(&result["log_likelihood"])),
    );
    let support = result["support"].as_array().unwrap();
    assert_eq!(support.len(), 11);
    has(&text, &row("support", "11 points over ETA_CL, ETA_V"));
    has(
        &text,
        &row(
            "grid",
            format!(
                "{} cycle(s); 0 of {} evaluated points failed",
                result["cycles"].as_array().unwrap().len(),
                result["evaluated_points"].as_u64().unwrap()
            ),
        ),
    );
    has(
        &text,
        &row(
            "certificate",
            format!(
                "on the grid: duality gap {}, largest directional derivative {}",
                number(&result["certificate"]["duality_gap"]),
                number(&result["certificate"]["largest_directional_derivative"])
            ),
        ),
    );
    // The points are listed heaviest first, whatever the file's order.
    let point = |p: &Value| {
        format!(
            "{:>7.4}  {}",
            p["weight"].as_f64().unwrap(),
            p["eta"]
                .as_array()
                .unwrap()
                .iter()
                .map(number)
                .collect::<Vec<_>>()
                .join("  ")
        )
    };
    let mut by_weight: Vec<&Value> = support.iter().collect();
    by_weight.sort_by(|a, b| {
        b["weight"]
            .as_f64()
            .unwrap()
            .total_cmp(&a["weight"].as_f64().unwrap())
    });
    assert_ne!(
        by_weight[0]["id"], support[0]["id"],
        "the file's first point is not its heaviest, so the order shown is the page's"
    );
    let (_, listed) = text.split_once("-- SUPPORT POINTS (BY WEIGHT)").unwrap();
    let rows: Vec<&str> = listed.lines().skip(1).take(11).map(str::trim_end).collect();
    let expected: Vec<String> = by_weight.iter().map(|p| point(p)).collect();
    assert_eq!(rows, expected);
    lacks(&text, "more points in the result");

    // Fourteen points: twelve are listed and the rest counted. A converged grid says so.
    let mut other = stage.clone();
    other["header"]["converged"] = json!(true);
    let points = other["payload"]["result"]["support"]
        .as_array_mut()
        .unwrap();
    for id in 0..3 {
        let mut extra = points[id].clone();
        extra["weight"] = json!(1e-9 * (id as f64 + 1.0));
        points.push(extra);
    }
    let mut app = open(&edited("support-edited.json", &other));
    let text = page(&mut app);
    has(&text, &row("state", passed("grid converged")));
    has(&text, &row("support", "14 points over ETA_CL, ETA_V"));
    has(&text, "2 more points in the result");
    let (_, listed) = text.split_once("-- SUPPORT POINTS (BY WEIGHT)").unwrap();
    let last = listed.lines().nth(12).unwrap();
    assert!(
        last.trim_start().starts_with("0.0000"),
        "the twelfth row is the heaviest of the three added: {last}"
    );
}

#[test]
fn a_pipeline_result_file_opens_as_a_pipeline_and_keeps_failed_and_unrun_stages() {
    let path = results().recovery.join("pipeline-result.json");
    let pipeline = read(&path);
    let mut app = open(&path);
    let entry = app.selected_entry().unwrap();
    assert_eq!(entry.kind_word(), "pipeline result");
    assert_eq!(entry.command(), "fit-pipeline");
    assert_eq!(entry.status_word(), "completed");
    assert_eq!(entry.pipeline().unwrap().planned, 2);
    assert_eq!(app.view, MainView::Result);
    let (text, details) = (page(&mut app), inspector(&app));
    has(&screen(&mut app), "pipeline, 2 stages");
    has(&text, "2 planned: 2 ran, 0 failed, 0 not run");
    has(&text, &row("authoritative", passed("laplace")));
    has(&text, "1 its IterativeTwoStageGaussian: ");
    has(&text, ">2 laplace LaplaceContinuous: ");
    // The recovery stage stopped short of its rule, and the hand-over says the next stage
    // went on from that point.
    assert_eq!(
        pipeline["stages"][1]["transfer_in"]["continued_from_unconverged"],
        true
    );
    has(
        &text,
        "   from its (continued from an unconverged point); latent seed seeded",
    );
    has(&details, &row("stages", "2 ran, 0 failed, 0 not run of 2"));
    has(&details, &row("authoritative", "laplace"));

    // The hand-over recorded as from a converged point, and the second stage not run: one
    // planned stage ran, the pipeline is partial and names no authoritative stage.
    let mut other = pipeline.clone();
    let cost = other["stages"][0]["outcome"]["result"]["header"]["cost"].clone();
    other["stages"][1]["transfer_in"]["continued_from_unconverged"] = json!(false);
    let unrun = other.clone();
    other["stages"][1]["outcome"] =
        json!({"kind": "not_run", "reason": "its source stage gave no finite point"});
    other["ran"] = json!(1);
    other["not_run"] = json!(1);
    other.as_object_mut().unwrap().remove("authoritative_stage");
    let mut app = open(&edited("pipeline-partial.json", &other));
    assert_eq!(app.selected_entry().unwrap().status_word(), "partial");
    let (text, details) = (page(&mut app), inspector(&app));
    has(&text, "2 planned: 1 ran, 0 failed, 1 not run");
    has(
        &text,
        &row(
            "authoritative",
            warned("none: no final marginal-integral stage met its convergence rule"),
        ),
    );
    has(
        &text,
        " 2 laplace not run: its source stage gave no finite point",
    );
    has(&text, "   from its; latent seed seeded");
    lacks(&text, "(continued from an unconverged point)");
    // The stage shown is the last that ran, with its own page under the list.
    has(&text, ">1 its IterativeTwoStageGaussian: ");
    has(&text, &row("kind", "iterative two-stage recovery"));
    has(&details, &row("authoritative", "none"));

    // A stage that failed keeps its message and its place in the list.
    let mut failed = unrun;
    failed["stages"][0]["outcome"] =
        json!({"kind": "failed", "message": "the fit refused its start", "cost": cost});
    failed["stages"][1]["outcome"] = json!({"kind": "not_run", "reason": "stage its failed"});
    failed["ran"] = json!(0);
    failed["failed"] = json!(1);
    failed["not_run"] = json!(1);
    failed
        .as_object_mut()
        .unwrap()
        .remove("authoritative_stage");
    let mut app = open(&edited("pipeline-failed.json", &failed));
    assert_eq!(app.selected_entry().unwrap().status_word(), "partial");
    let text = page(&mut app);
    has(&text, "2 planned: 0 ran, 1 failed, 1 not run");
    has(&text, " 1 its failed: the fit refused its start");
    has(&text, " 2 laplace not run: stage its failed");
    // No stage ran, so no stage's page follows the list.
    lacks(&text, "-- STAGE RESULT");
    assert!(!app.dispatch("stage", "its", "palette"));
}

#[test]
fn a_stage_or_pipeline_file_that_is_not_one_is_listed_invalid_with_the_readers_reason() {
    let stage = edited(
        "broken-stage.json",
        &json!({"schema_version": "mantra.stage-result/v1alpha1", "header": {}}),
    );
    let pipeline = edited(
        "broken-pipeline.json",
        &json!({"schema_version": "mantra.fit-pipeline-result/v1alpha1", "stages": "none"}),
    );
    let app = App::open(vec![stage, pipeline], plain());
    let reasons: Vec<&str> = app
        .opened
        .iter()
        .map(|entry| match entry {
            Opened::Invalid { reason, .. } => reason.as_str(),
            other => panic!("{} opened as {}", other.name(), other.kind_word()),
        })
        .collect();
    assert!(reasons[0].starts_with("stage result: "), "{}", reasons[0]);
    assert!(
        reasons[1].starts_with("pipeline result: "),
        "{}",
        reasons[1]
    );
    assert_eq!(app.opened[0].status_word(), "invalid");
}

#[test]
fn a_stage_that_gave_no_result_is_refused_by_what_became_of_it() {
    let pipeline = read(&results().recovery.join("pipeline-result.json"));
    let mut app = open(&results().recovery.join("pipeline-result.json"));
    assert!(app
        .run_command("stage", "its")
        .unwrap()
        .contains("stage its: IterativeTwoStageGaussian"));
    assert!(app
        .run_command("stage", "prev")
        .unwrap()
        .contains("stage laplace"));
    assert_eq!(
        app.run_command("stage", "saem").unwrap_err(),
        "stage: no stage `saem`; the pipeline's stages that ran: its, laplace"
    );
    let cost = pipeline["stages"][0]["outcome"]["result"]["header"]["cost"].clone();
    for (name, outcome, expected) in [
        (
            "stage-not-run.json",
            json!({"kind": "not_run", "reason": "stage its failed"}),
            "stage: `laplace` has no result: it was not run (stage its failed)",
        ),
        (
            "stage-failed.json",
            json!({"kind": "failed", "message": "the fit refused its start", "cost": cost}),
            "stage: `laplace` has no result: it failed (the fit refused its start)",
        ),
    ] {
        let mut other = pipeline.clone();
        other["stages"][1]["outcome"] = outcome;
        other.as_object_mut().unwrap().remove("authoritative_stage");
        let mut app = open(&edited(name, &other));
        assert_eq!(app.run_command("stage", "laplace").unwrap_err(), expected);
    }
}

#[test]
fn an_artifact_with_no_stage_says_so_on_the_result_page() {
    let mut app = open(&root().join(MODEL));
    app.view = MainView::Result;
    has(
        &page(&mut app),
        "no stage or pipeline result in the selected artifact",
    );
}

/// A job whose command was a stage ends with that stage's own objective and state word, never
/// a fit's.
#[test]
fn an_ended_job_names_the_stage_it_ran() {
    let id = "fit-20261116-120000-0007";
    let dir = results().dir.join("jobs").join(id);
    let bundle = results().dir.join("job-bundle");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::create_dir_all(&bundle).unwrap();
    std::fs::copy(&results().its, bundle.join("stage-result.json")).unwrap();
    for (name, value) in [
        (
            "request.json",
            json!({
                "schema_version": "mantra.job-request/v1alpha1", "job_id": id,
                "created_at": "2026-11-16T12:00:00Z", "argv": ["mantra", "fit", "m.json", "e.json"],
                "cwd": "/", "result": {"kind": "bundle", "path": bundle.display().to_string()},
                "submitted_by": {"frontend": "test", "pid": 1, "hostname": "elsewhere"}
            }),
        ),
        (
            "exit.json",
            json!({
                "schema_version": "mantra.job-exit/v1alpha1", "ended_at": "2026-11-16T12:01:00Z",
                "outcome": {"kind": "exited", "code": 0}, "cancelled": false, "result_present": true
            }),
        ),
    ] {
        std::fs::write(dir.join(name), serde_json::to_vec(&value).unwrap()).unwrap();
    }
    std::fs::write(dir.join("progress.jsonl"), "").unwrap();
    let app = open(&dir);
    let text = mantra_tui::views::monitor::inspector_lines(&app)
        .iter()
        .map(|line| line.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    has(&text, "IterativeTwoStageGaussian");
    has(&text, "iterative two-stage recovery");
    has(&text, "`result` opens it");
}
